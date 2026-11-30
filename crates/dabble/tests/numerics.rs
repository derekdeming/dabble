use dabble::train::{AdvantageEstimator, ClipRange, clipped_policy_loss, estimate_advantages};
use dabble_types::{LogProbability, Reward};

#[test]
fn baseline_definitions_and_zero_variance_are_explicit() -> Result<(), Box<dyn std::error::Error>> {
    let rewards = [Reward::new(0.0)?, Reward::new(1.0)?];
    assert_eq!(
        estimate_advantages(&rewards, AdvantageEstimator::Reinforce)?,
        vec![0.0, 1.0]
    );
    assert_eq!(
        estimate_advantages(&rewards, AdvantageEstimator::GroupCentered)?,
        vec![-0.5, 0.5]
    );
    assert_eq!(
        estimate_advantages(&rewards, AdvantageEstimator::LeaveOneOut)?,
        vec![-1.0, 1.0]
    );
    let standardized = estimate_advantages(&rewards, AdvantageEstimator::Grpo { epsilon: 1e-8 })?;
    assert!((standardized[0] + 1.0 / (1.0 + 2e-8)).abs() < 1e-12);
    for estimator in [
        AdvantageEstimator::GroupCentered,
        AdvantageEstimator::LeaveOneOut,
        AdvantageEstimator::Grpo { epsilon: 1e-8 },
    ] {
        for (value, count) in [(7.0, 4), (1.0, 7), (0.1, 7)] {
            let constant = vec![Reward::new(value)?; count];
            assert_eq!(estimate_advantages(&constant, estimator)?, vec![0.0; count]);
        }
        assert!(estimate_advantages(&rewards[..1], estimator).is_err());
    }
    Ok(())
}

#[test]
fn clipped_gradient_matches_finite_differences_for_both_advantage_signs()
-> Result<(), Box<dyn std::error::Error>> {
    let behavior = LogProbability::new(-2.0)?;
    for advantage in [-1.7, 1.7] {
        for ratio in [0.5_f64, 0.9, 1.1, 1.5] {
            let current = -2.0 + ratio.ln();
            let loss = clipped_policy_loss(
                LogProbability::new(current)?,
                behavior,
                advantage,
                ClipRange::new(0.2)?,
            )?;
            let evaluate = |offset| -> Result<f64, Box<dyn std::error::Error>> {
                Ok(clipped_policy_loss(
                    LogProbability::new(current + offset)?,
                    behavior,
                    advantage,
                    ClipRange::new(0.2)?,
                )?
                .value)
            };
            let numerical = (evaluate(1e-6)? - evaluate(-1e-6)?) / 2e-6;
            assert!((loss.log_probability_gradient - numerical).abs() < 1e-8);
            assert_eq!(
                loss.clipped,
                (advantage > 0.0 && ratio > 1.2) || (advantage < 0.0 && ratio < 0.8)
            );
        }
    }
    Ok(())
}

#[test]
fn invalid_numbers_are_errors_without_numerical_substitution()
-> Result<(), Box<dyn std::error::Error>> {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(Reward::new(value).is_err());
        assert!(LogProbability::new(value).is_err());
    }
    assert!(LogProbability::new(0.01).is_err());
    let current = LogProbability::new(-1.0)?;
    assert!(
        clipped_policy_loss(
            current,
            LogProbability::new(-1000.0)?,
            1.0,
            ClipRange::new(0.2)?
        )
        .is_err()
    );
    for epsilon in [0.0, -0.1, 1.0, f64::NAN] {
        assert!(ClipRange::new(epsilon).is_err());
    }
    let extreme = [Reward::new(f64::MAX)?, Reward::new(-f64::MAX)?];
    assert!(estimate_advantages(&extreme, AdvantageEstimator::Grpo { epsilon: 1e-8 }).is_err());
    for epsilon in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            estimate_advantages(
                &[Reward::new(1.0)?; 7],
                AdvantageEstimator::Grpo { epsilon }
            )
            .is_err()
        );
    }
    Ok(())
}
