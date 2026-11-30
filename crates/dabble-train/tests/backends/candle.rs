use candle_core::{DType, Device, IndexOp, Tensor, Var};
use dabble_core::{LogProbability, PolicyVersion};
use dabble_train::backends::candle::{
    TokenBatch, TokenSampler, clipped_surrogate, token_log_probabilities, validate_gradients,
};
use dabble_train::{ClipRange, clipped_policy_loss};
use rand::{SeedableRng, rngs::StdRng};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

#[test]
fn tensor_clipping_matches_scalar_reference_and_freezes_behavior_and_advantages() -> TestResult {
    // 0.5 and 1.5 are exact clipping boundaries when epsilon is 0.5.
    let ratios = [0.25f64, 0.5, 0.9, 1.0, 1.1, 1.5, 2.0];
    let current_values = ratios.map(|ratio| ratio.ln().min(0.0));
    let behavior_values = ratios.map(|ratio| -ratio.ln().max(0.0));
    for (dtype, tolerance) in [(DType::F64, 1e-12), (DType::F32, 2e-6)] {
        for epsilon in [0.2, 0.5] {
            for advantage in [-1.7, 0.0, 1.7] {
                let variable = |values: &[f64]| -> TestResult<Var> {
                    Ok(Var::from_tensor(
                        &Tensor::new(values, &Device::Cpu)?.to_dtype(dtype)?,
                    )?)
                };
                let current = variable(&current_values)?;
                let behavior = variable(&behavior_values)?;
                let advantages = variable(&[advantage; 7])?;
                let clipping = ClipRange::new(epsilon)?;
                let losses = clipped_surrogate(&current, &behavior, &advantages, clipping)?;
                let values = losses.to_dtype(DType::F64)?.to_vec1::<f64>()?;
                let gradients = losses.sum_all()?.backward()?;
                let actual = gradients
                    .get(&current)
                    .ok_or("missing gradient")?
                    .to_dtype(DType::F64)?
                    .to_vec1::<f64>()?;
                assert!(gradients.get(&behavior).is_none());
                assert!(gradients.get(&advantages).is_none());
                for index in 0..ratios.len() {
                    let reference = clipped_policy_loss(
                        LogProbability::new(current_values[index])?,
                        LogProbability::new(behavior_values[index])?,
                        advantage,
                        clipping,
                    )?;
                    assert!((values[index] - reference.value).abs() < tolerance);
                    assert!(
                        (actual[index] - reference.log_probability_gradient).abs() < tolerance,
                        "{dtype:?}: epsilon={epsilon}, advantage={advantage}, ratio={}, gradient={} expected={}",
                        ratios[index],
                        actual[index],
                        reference.log_probability_gradient
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn response_reduction_excludes_prompts_and_padding_and_normalizes_once() -> TestResult {
    let batch = TokenBatch::new(
        &[vec![1, 2, 3, 4], vec![3, 4, 5, 6, 7, 8]],
        &[2, 3],
        10,
        &Device::Cpu,
    )?;
    let losses = Var::from_tensor(&Tensor::new(
        &[[99.0f64, 1.0, 3.0, 55.0, 66.0], [88.0, 77.0, 2.0, 4.0, 6.0]],
        &Device::Cpu,
    )?)?;
    let loss = batch.mean_response_loss(&losses)?;
    assert!((loss.to_scalar::<f64>()? - 3.0).abs() < 1e-12);
    let gradients = loss.backward()?;
    let actual = gradients
        .get(&losses)
        .ok_or("missing gradient")?
        .to_vec2::<f64>()?;
    assert_eq!(actual[0], vec![0.0, 0.25, 0.25, 0.0, 0.0]);
    assert_eq!(actual[1], vec![0.0, 0.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0]);
    // A mean of finite values can be representable even when their unscaled sum is not.
    let large = Tensor::full(3e38f32, (2, 5), &Device::Cpu)?;
    let mean = batch.mean_response_loss(&large)?.to_scalar::<f32>()?;
    assert!(mean.is_finite() && (mean / 3e38 - 1.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn sampling_and_scoring_share_temperature_and_normalized_probabilities() -> TestResult {
    let values = [0.0f64, 1.0, -0.5];
    let logits = Var::from_tensor(&Tensor::new(&values, &Device::Cpu)?)?;
    let temperature = 0.7;
    let weights = values.map(|value| (value / temperature).exp());
    let total: f64 = weights.iter().sum();
    let probabilities = weights.map(|weight| weight / total);
    let expected = probabilities.map(f64::ln);
    let scores = token_log_probabilities(&logits, temperature)?;
    for (actual, expected) in scores.to_vec1::<f64>()?.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-12);
    }
    // The negative log probability of token 1 has derivative (p - one_hot(1)) / temperature.
    let gradients = scores.i(1)?.neg()?.backward()?;
    let gradient = gradients
        .get(&logits)
        .ok_or("missing score gradient")?
        .to_vec1::<f64>()?;
    for (index, actual) in gradient.iter().enumerate() {
        let expected = (probabilities[index] - f64::from(index == 1)) / temperature;
        assert!((actual - expected).abs() < 1e-12);
    }
    let sampler = TokenSampler::new(&logits, temperature, PolicyVersion(3))?;
    let mut rng = StdRng::seed_from_u64(8);
    for _ in 0..20 {
        let sample = sampler.sample(&mut rng)?;
        assert_eq!(sample.policy_version, PolicyVersion(3));
        assert!(
            (sample.behavior_log_probability.value() - expected[sample.action as usize]).abs()
                < 1e-12
        );
    }
    for temperature in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(TokenSampler::new(&logits, temperature, PolicyVersion(3)).is_err());
    }
    for (dtype, magnitude) in [(DType::F32, f64::from(f32::MAX)), (DType::F64, f64::MAX)] {
        let logits = Tensor::new(&[magnitude, magnitude], &Device::Cpu)?.to_dtype(dtype)?;
        let scores = token_log_probabilities(&logits, 1.0)?
            .to_dtype(DType::F64)?
            .to_vec1::<f64>()?;
        for score in scores {
            assert!((score + 2.0f64.ln()).abs() < 1e-6);
        }
    }
    Ok(())
}

#[test]
fn malformed_batches_nonfinite_updates_and_missing_gradients_are_errors() -> TestResult {
    assert!(TokenBatch::new(&[], &[], 10, &Device::Cpu).is_err());
    for starts in [&[0usize][..], &[3usize][..], &[][..]] {
        assert!(TokenBatch::new(&[vec![1, 2, 3]], starts, 10, &Device::Cpu).is_err());
    }
    assert!(TokenBatch::new(&[vec![1, 10]], &[1], 10, &Device::Cpu).is_err());
    let current = Tensor::new(&[0.0f64], &Device::Cpu)?;
    let old = Tensor::new(&[-1000.0f64], &Device::Cpu)?;
    let advantages = Tensor::new(&[1.0f64], &Device::Cpu)?;
    assert!(clipped_surrogate(&current, &old, &advantages, ClipRange::new(0.2)?).is_err());
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            clipped_surrogate(
                &current,
                &current,
                &Tensor::new(&[value], &Device::Cpu)?,
                ClipRange::new(0.2)?
            )
            .is_err()
        );
        for dtype in [DType::F32, DType::F64] {
            let logits = Tensor::new(&[0.0, value, 1.0], &Device::Cpu)?.to_dtype(dtype)?;
            assert!(token_log_probabilities(&logits, 1.0).is_err());
        }
        let variable = Var::from_tensor(&advantages)?;
        let gradients = (variable.as_tensor() * value)?.sum_all()?.backward()?;
        assert!(validate_gradients(&[variable], &gradients).is_err());
    }
    let unused = Var::from_tensor(&advantages)?;
    let gradients = current.sum_all()?.backward()?;
    assert!(validate_gradients(&[unused], &gradients).is_err());
    Ok(())
}
