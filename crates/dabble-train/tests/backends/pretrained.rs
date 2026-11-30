use std::{collections::HashMap, error::Error, fs::File, io::Read, path::PathBuf};

use candle_core::{DType, Device, Tensor};
use candle_nn::{Optimizer, SGD};
use dabble_core::Reward;
use dabble_train::backends::candle::{
    LlamaModel, TokenBatch, clipped_surrogate, validate_gradients,
};
use dabble_train::{AdvantageEstimator, ClipRange, estimate_advantages};
use serde::Deserialize;
use sha2::{Digest, Sha256};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

#[derive(Deserialize)]
struct Reference {
    version: u32,
    model_id: String,
    revision: String,
    weights_sha256: String,
    config_sha256: String,
    parameters: usize,
    parameter_tensors: usize,
    sequences: Vec<Vec<u32>>,
    response_starts: Vec<usize>,
    rewards: Vec<f64>,
    advantages: Vec<f32>,
    temperature: f64,
    clip_epsilon: f64,
    learning_rate: f64,
    loss: f64,
    updated_loss: f64,
}

fn checksum(path: PathBuf) -> TestResult<String> {
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn compare(
    name: &str,
    actual: &Tensor,
    expected: &Tensor,
    absolute: f64,
    relative: f64,
) -> TestResult<f32> {
    assert_eq!(actual.dims(), expected.dims(), "{name}: shape");
    let difference = (actual - expected)?.abs()?;
    let maximum = difference.max_all()?.to_scalar::<f32>()?;
    let scale = ((expected.abs()? * relative)? + absolute)?;
    let scaled_error = (&difference / scale)?.max_all()?.to_scalar::<f32>()?;
    if scaled_error > 1.0 {
        let expected_norm = expected.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
        let difference_norm = difference.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
        eprintln!(
            "{name}: relative L2 error={}, max reference magnitude={}",
            difference_norm / expected_norm,
            expected.abs()?.max_all()?.to_scalar::<f32>()?
        );
    }
    assert!(
        maximum.is_finite() && scaled_error <= 1.0,
        "{name}: max abs error {maximum}, tolerance ratio {scaled_error}"
    );
    Ok(maximum)
}

fn tensor<'a>(values: &'a HashMap<String, Tensor>, name: &str) -> TestResult<&'a Tensor> {
    values
        .get(name)
        .ok_or_else(|| format!("missing reference tensor: {name}").into())
}

fn relative_l2(actual: &Tensor, expected: &Tensor) -> TestResult<f64> {
    let squared_error = f64::from((actual - expected)?.sqr()?.sum_all()?.to_scalar::<f32>()?);
    let squared_norm = f64::from(expected.sqr()?.sum_all()?.to_scalar::<f32>()?);
    assert!(squared_norm.is_finite() && squared_norm > 0.0);
    Ok((squared_error / squared_norm).sqrt())
}

// Deep F32 reductions can cancel individual entries to nearly zero. Bound both
// RMS error and the largest component error; updated weights are compared
// element by element. These explicit tolerances do not claim bitwise agreement.
fn compare_gradient(name: &str, actual: &Tensor, expected: &Tensor) -> TestResult<(f32, f64, f64)> {
    assert_eq!(actual.dims(), expected.dims(), "{name}: gradient shape");
    let difference = (actual - expected)?.abs()?;
    let maximum = difference.max_all()?.to_scalar::<f32>()?;
    let peak = expected.abs()?.max_all()?.to_scalar::<f32>()?;
    let squared_error = f64::from(difference.sqr()?.sum_all()?.to_scalar::<f32>()?);
    let squared_norm = f64::from(expected.sqr()?.sum_all()?.to_scalar::<f32>()?);
    let count = actual.elem_count() as f64;
    let rms_error = (squared_error / count).sqrt();
    let rms_reference = (squared_norm / count).sqrt();
    assert!(
        maximum.is_finite() && maximum <= 1e-5 + 1e-3 * peak,
        "{name}: peak gradient error {maximum}, reference peak {peak}"
    );
    assert!(
        rms_error.is_finite() && rms_error <= 1e-7 + 1e-3 * rms_reference,
        "{name}: gradient RMS error {rms_error}, reference RMS {rms_reference}"
    );
    Ok((maximum, squared_error, squared_norm))
}

#[test]
#[ignore = "requires the pinned official checkpoint and independently prepared Transformers reference"]
fn official_smollm2_logits_gradients_and_rl_update_match_transformers() -> TestResult {
    let directory = PathBuf::from(std::env::var("DABBLE_MODEL_DIR")?);
    let reference_directory = PathBuf::from(std::env::var("DABBLE_REFERENCE_DIR")?);
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(reference_directory.join("reference.json"))?)?;
    assert_eq!(reference.version, 1);
    assert_eq!(reference.model_id, "HuggingFaceTB/SmolLM2-135M");
    assert_eq!(
        reference.revision,
        "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
    );
    assert_eq!(
        reference.weights_sha256,
        "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
    );
    assert_eq!(
        reference.config_sha256,
        "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843"
    );
    assert_eq!(
        checksum(directory.join("model.safetensors"))?,
        reference.weights_sha256
    );
    assert_eq!(
        checksum(directory.join("config.json"))?,
        reference.config_sha256
    );
    let model = LlamaModel::load(&directory, 32, &Device::Cpu)?;
    let count: usize = model
        .variables()
        .values()
        .map(|variable| variable.elem_count())
        .sum();
    assert_eq!(count, reference.parameters);
    assert_eq!(model.variables().len(), reference.parameter_tensors);
    println!(
        "Loaded {count} official pretrained parameters in {} tensors",
        model.variables().len()
    );
    let batch = TokenBatch::new(
        &reference.sequences,
        &reference.response_starts,
        model.config().vocab_size,
        &Device::Cpu,
    )?;
    let outputs = candle_core::safetensors::load(
        reference_directory.join("outputs.safetensors"),
        &Device::Cpu,
    )?;
    compare(
        "response mask",
        &batch.response_mask().to_dtype(DType::F32)?,
        tensor(&outputs, "mask")?,
        1e-8,
        0.0,
    )?;
    let logits = model.forward(batch.input_ids())?;
    let maximum_logits = compare("logits", &logits, tensor(&outputs, "logits")?, 5e-4, 1e-4)?;
    let logits_relative_error = relative_l2(&logits, tensor(&outputs, "logits")?)?;
    assert!(
        logits_relative_error <= 3e-5,
        "logits relative L2 error {logits_relative_error}"
    );
    // Scoring the prompt alone must agree with the official full, right-padded batch.
    // Future response tokens and padding cannot affect predictions at earlier positions.
    let prompt_length = reference.response_starts[0];
    let prompt =
        Tensor::new(&reference.sequences[0][..prompt_length], &Device::Cpu)?.unsqueeze(0)?;
    compare(
        "prompt without future tokens or padding",
        &model.forward(&prompt)?,
        &tensor(&outputs, "logits")?
            .narrow(0, 0, 1)?
            .narrow(1, 0, prompt_length)?,
        5e-4,
        1e-4,
    )?;
    let current = batch.log_probabilities(&logits, reference.temperature)?;
    let behavior = tensor(&outputs, "behavior")?;
    let maximum_scores = compare("token log probabilities", &current, behavior, 5e-4, 1e-4)?;
    println!("Forward max errors: logits={maximum_logits:.3e}, token scores={maximum_scores:.3e}");
    let mut advantage_values = Vec::new();
    let (groups, remainder) = reference.rewards.as_chunks::<2>();
    assert!(
        remainder.is_empty(),
        "reference contains an incomplete reward group"
    );
    for group in groups {
        let rewards = group
            .iter()
            .map(|&reward| Reward::new(reward))
            .collect::<Result<Vec<_>, _>>()?;
        advantage_values.extend(
            estimate_advantages(&rewards, AdvantageEstimator::Grpo { epsilon: 1e-8 })?
                .into_iter()
                .map(|value| value as f32),
        );
    }
    assert_eq!(advantage_values, reference.advantages);
    let advantages = Tensor::new(advantage_values.as_slice(), &Device::Cpu)?
        .unsqueeze(1)?
        .broadcast_as(current.shape())?;
    let clipping = ClipRange::new(reference.clip_epsilon)?;
    let loss = batch.mean_response_loss(&clipped_surrogate(
        &current,
        behavior,
        &advantages,
        clipping,
    )?)?;
    assert!((f64::from(loss.to_scalar::<f32>()?) - reference.loss).abs() < 1e-4);
    let gradients = loss.backward()?;
    let variables = model.variables().values().cloned().collect::<Vec<_>>();
    validate_gradients(&variables, &gradients)?;
    let expected_gradients = candle_core::safetensors::load(
        reference_directory.join("gradients.safetensors"),
        &Device::Cpu,
    )?;
    assert_eq!(expected_gradients.len(), model.variables().len());
    let mut maximum_gradient = 0.0f32;
    let mut squared_gradient_error = 0.0;
    let mut squared_gradient_norm = 0.0;
    for (name, variable) in model.variables() {
        let gradient = gradients
            .get(variable)
            .ok_or("missing parameter gradient")?;
        let (maximum, squared_error, squared_norm) =
            compare_gradient(name, gradient, tensor(&expected_gradients, name)?)?;
        maximum_gradient = maximum_gradient.max(maximum);
        squared_gradient_error += squared_error;
        squared_gradient_norm += squared_norm;
    }
    drop(expected_gradients);
    println!(
        "Maximum errors: logits={maximum_logits:.3e}, log probabilities={maximum_scores:.3e}, gradients={maximum_gradient:.3e}"
    );
    println!(
        "Full-gradient relative L2 error={:.3e}",
        (squared_gradient_error / squared_gradient_norm).sqrt()
    );
    let mut optimizer = SGD::new(variables, reference.learning_rate)?;
    optimizer.step(&gradients)?;
    drop(gradients);
    let updated_parameters = candle_core::safetensors::load(
        reference_directory.join("updated-parameters.safetensors"),
        &Device::Cpu,
    )?;
    assert_eq!(updated_parameters.len(), model.variables().len());
    let mut maximum_update = 0.0f32;
    for (name, variable) in model.variables() {
        maximum_update = maximum_update.max(compare(
            name,
            variable,
            tensor(&updated_parameters, name)?,
            1e-6,
            1e-6,
        )?);
    }
    drop(updated_parameters);
    let updated_logits = model.forward(batch.input_ids())?;
    compare(
        "updated logits",
        &updated_logits,
        tensor(&outputs, "updated_logits")?,
        5e-4,
        1e-4,
    )?;
    let updated_relative_error = relative_l2(&updated_logits, tensor(&outputs, "updated_logits")?)?;
    assert!(
        updated_relative_error <= 3e-5,
        "updated logits relative L2 error {updated_relative_error}"
    );
    let updated = batch.log_probabilities(&updated_logits, reference.temperature)?;
    let updated_loss = batch
        .mean_response_loss(&clipped_surrogate(
            &updated,
            behavior,
            &advantages,
            clipping,
        )?)?
        .to_scalar::<f32>()?;
    assert!((f64::from(updated_loss) - reference.updated_loss).abs() < 1e-4);
    assert!(f64::from(updated_loss) < reference.loss - 1e-6);
    println!(
        "Maximum parameter-update error={maximum_update:.3e}; loss {} -> {updated_loss}",
        reference.loss
    );
    Ok(())
}
