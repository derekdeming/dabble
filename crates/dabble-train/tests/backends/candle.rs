use candle_core::{Device, Tensor, Var};
use dabble_core::{LogProbability, PolicyVersion};
use dabble_train::backends::candle::{
    TokenBatch, clipped_surrogate, sample_token, token_log_probabilities, validate_gradients,
};
use dabble_train::{ClipRange, clipped_policy_loss};
use rand::{SeedableRng, rngs::StdRng};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn tensor_clipping_matches_scalar_reference_and_freezes_behavior_and_advantages() -> TestResult {
    let ratios = [0.5f64, 0.9, 1.1, 1.5, 0.5, 0.9, 1.1, 1.5];
    let current_values = ratios.map(|ratio| -2.0 + ratio.ln());
    let current = Var::from_tensor(&Tensor::new(&current_values, &Device::Cpu)?)?;
    let behavior = Var::from_tensor(&Tensor::new(&[-2.0f64; 8], &Device::Cpu)?)?;
    let advantage_values = [1.7f64, 1.7, 1.7, 1.7, -1.7, -1.7, -1.7, -1.7];
    let advantages = Var::from_tensor(&Tensor::new(&advantage_values, &Device::Cpu)?)?;
    let clipping = ClipRange::new(0.2)?;
    let losses = clipped_surrogate(&current, &behavior, &advantages, clipping)?;
    let values = losses.to_vec1::<f64>()?;
    let gradients = losses.sum_all()?.backward()?;
    let actual = gradients
        .get(&current)
        .ok_or("missing gradient")?
        .to_vec1::<f64>()?;
    assert!(gradients.get(&behavior).is_none());
    assert!(gradients.get(&advantages).is_none());
    for index in 0..8 {
        let reference = clipped_policy_loss(
            LogProbability::new(current_values[index])?,
            LogProbability::new(-2.0)?,
            advantage_values[index],
            clipping,
        )?;
        assert!((values[index] - reference.value).abs() < 1e-12);
        assert!((actual[index] - reference.log_probability_gradient).abs() < 1e-12);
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
    Ok(())
}

#[test]
fn sampling_records_its_normalized_distribution_and_temperature() -> TestResult {
    let logits = Tensor::new(&[0.0f64, 1.0, -0.5], &Device::Cpu)?;
    let temperature = 0.7;
    let expected = token_log_probabilities(&logits, temperature)?.to_vec1::<f64>()?;
    let mut rng = StdRng::seed_from_u64(8);
    for _ in 0..20 {
        let sample = sample_token(&logits, temperature, PolicyVersion(3), &mut rng)?;
        assert_eq!(sample.policy_version, PolicyVersion(3));
        assert!(
            (sample.behavior_log_probability.value() - expected[sample.action as usize]).abs()
                < 1e-12
        );
    }
    for temperature in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(token_log_probabilities(&logits, temperature).is_err());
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
    assert!(
        clipped_surrogate(
            &current,
            &current,
            &Tensor::new(&[f64::NAN], &Device::Cpu)?,
            ClipRange::new(0.2)?
        )
        .is_err()
    );
    let unused = Var::from_tensor(&advantages)?;
    let gradients = current.sum_all()?.backward()?;
    assert!(validate_gradients(&[unused], &gradients).is_err());
    Ok(())
}
