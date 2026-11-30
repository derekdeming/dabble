//! A sampled CPU RLVR update using the official SmolLM2 weights and tokenizer.
use std::{error::Error, io, path::PathBuf, time::Instant};

use candle_core::{Device, IndexOp, Tensor};
use candle_nn::{Optimizer, SGD};
use clap::{Parser, ValueEnum};
use dabble_core::{Decision, EpisodeEnd, PolicyVersion, Reward, Trajectory};
use dabble_train::backends::candle::{
    LlamaModel, TokenBatch, TokenSampler, clipped_surrogate, validate_gradients,
};
use dabble_train::{AdvantageEstimator, ClipRange, advantages_for_group};
use rand::{SeedableRng, rngs::StdRng};
use tokenizers::Tokenizer;

#[derive(Parser)]
struct Arguments {
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long, default_value_t = 8)]
    samples_per_prompt: usize,
    #[arg(long, default_value_t = 7)]
    seed: u64,
    #[arg(long, default_value_t = 1.0)]
    temperature: f64,
    #[arg(long, default_value_t = 1e-4)]
    learning_rate: f64,
    #[arg(long, value_enum, default_value_t = Objective::Clipped)]
    objective: Objective,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Objective {
    Clipped,
    Reinforce,
}

fn train_step(
    arguments: &Arguments,
    objective: impl Fn(&Tensor, &Tensor, &Tensor) -> dabble_train::backends::candle::Result<Tensor>,
) -> Result<(), Box<dyn Error>> {
    if arguments.samples_per_prompt < 2
        || !arguments.learning_rate.is_finite()
        || arguments.learning_rate <= 0.0
    {
        return Err(
            "need at least two samples per prompt and a positive finite learning rate".into(),
        );
    }
    let device = Device::Cpu;
    let started = Instant::now();
    let model = LlamaModel::load(&arguments.model_dir, 32, &device)?;
    let tokenizer = Tokenizer::from_file(arguments.model_dir.join("tokenizer.json"))
        .map_err(|error| io::Error::other(error.to_string()))?;
    let parameter_count: usize = model
        .variables()
        .values()
        .map(|variable| variable.elem_count())
        .sum();
    println!(
        "Loaded {parameter_count} pretrained parameters on CPU in {:?}",
        started.elapsed()
    );
    let version = PolicyVersion(0);
    let mut rng = StdRng::seed_from_u64(arguments.seed);
    let mut sequences = Vec::new();
    let mut response_starts = Vec::new();
    let mut behavior_values = Vec::new();
    let mut advantage_values = Vec::new();
    let started = Instant::now();
    for (prompt, answer) in [
        ("The capital of France is", "Paris"),
        ("The capital of Germany is", "Berlin"),
    ] {
        let prompt_ids = tokenizer
            .encode(prompt, true)
            .map_err(|error| io::Error::other(error.to_string()))?
            .get_ids()
            .to_vec();
        let input = Tensor::new(prompt_ids.as_slice(), &device)?.unsqueeze(0)?;
        // All samples share the same prompt; compute its distribution once.
        let logits = model
            .forward(&input)?
            .i((0, prompt_ids.len() - 1))?
            .detach();
        let sampler = TokenSampler::new(&logits, arguments.temperature, version)?;
        let mut group = Vec::new();
        let mut correct = 0usize;
        for _ in 0..arguments.samples_per_prompt {
            let sample = sampler.sample(&mut rng)?;
            let text = tokenizer
                .decode(&[sample.action], false)
                .map_err(|error| io::Error::other(error.to_string()))?;
            let reward = Reward::new(f64::from(text.trim() == answer))?;
            correct += usize::from(reward.value() == 1.0);
            group.push(Trajectory::new(
                vec![Decision {
                    observation: prompt.to_owned(),
                    sample,
                    reward,
                }],
                EpisodeEnd::Completed,
            )?);
        }
        println!(
            "{prompt:?}: {correct}/{} one-token completions matched {answer:?}",
            group.len()
        );
        let advantages =
            advantages_for_group(&group, version, AdvantageEstimator::Grpo { epsilon: 1e-8 })?;
        for (trajectory, advantage) in group.iter().zip(advantages) {
            let sample = &trajectory.decisions()[0].sample;
            let mut sequence = prompt_ids.clone();
            response_starts.push(sequence.len());
            sequence.push(sample.action);
            sequences.push(sequence);
            behavior_values.push(sample.behavior_log_probability.value() as f32);
            advantage_values.push(advantage as f32);
        }
    }
    if advantage_values.iter().all(|&value| value == 0.0) {
        return Err(
            "sampled groups have no reward variation; no optimizer step was applied".into(),
        );
    }
    let generation_time = started.elapsed();
    let started = Instant::now();
    let batch = TokenBatch::new(
        &sequences,
        &response_starts,
        model.config().vocab_size,
        &device,
    )?;
    let current =
        batch.log_probabilities(&model.forward(batch.input_ids())?, arguments.temperature)?;
    let (rows, width) = current.dims2()?;
    let mut behavior_rows = vec![0.0f32; rows * width];
    let scored = current.to_vec2::<f32>()?;
    let mut max_probability_error = 0.0f32;
    for row in 0..rows {
        let column = response_starts[row] - 1;
        behavior_rows[row * width + column] = behavior_values[row];
        max_probability_error =
            max_probability_error.max((scored[row][column] - behavior_values[row]).abs());
    }
    if max_probability_error > 2e-4 {
        return Err("sampling/scoring probabilities disagree".into());
    }
    let behavior = Tensor::from_vec(behavior_rows, (rows, width), &device)?;
    let advantages = Tensor::new(advantage_values.as_slice(), &device)?
        .unsqueeze(1)?
        .broadcast_as(current.shape())?;
    let loss = batch.mean_response_loss(&objective(&current, &behavior, &advantages)?)?;
    let before = loss.to_scalar::<f32>()?;
    let gradients = loss.backward()?;
    let variables = model.variables().values().cloned().collect::<Vec<_>>();
    validate_gradients(&variables, &gradients)?;
    let next_version = version.next()?;
    let mut optimizer = SGD::new(variables, arguments.learning_rate)?;
    // Any optimizer error terminates the run; no partially updated policy is published or reused.
    optimizer.step(&gradients)?;
    drop(gradients);
    let updated =
        batch.log_probabilities(&model.forward(batch.input_ids())?, arguments.temperature)?;
    let after = batch
        .mean_response_loss(&objective(&updated, &behavior, &advantages)?)?
        .to_scalar::<f32>()?;
    if !after.is_finite() || after >= before - 1e-6 {
        return Err("one-step objective did not improve".into());
    }
    println!(
        "{:?} objective; policy {} -> {}",
        arguments.objective, version.0, next_version.0
    );
    println!("sampled/scored log-probability max difference: {max_probability_error:.3e}");
    println!("fixed-rollout loss: {before:.8} -> {after:.8}");
    println!(
        "generation: {generation_time:?}; scoring/backward/update/rescore: {:?}",
        started.elapsed()
    );
    println!(
        "This checks an RL update on pretrained weights; it is not a held-out capability benchmark."
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments = Arguments::parse();
    match arguments.objective {
        Objective::Clipped => {
            let clipping = ClipRange::new(0.2)?;
            train_step(&arguments, |current, behavior, advantages| {
                clipped_surrogate(current, behavior, advantages, clipping)
            })
        }
        // A custom loss is an ordinary function supplied by the caller; no backend registry changes.
        Objective::Reinforce => train_step(&arguments, |current, _behavior, advantages| {
            Ok((current * advantages.detach())?.neg()?)
        }),
    }
}
