use dabble::train::{AdvantageEstimator, ClipRange, clipped_policy_loss, estimate_advantages};
use dabble_types::{LogProbability, Reward};

use crate::{LabError, policy::categorical_gradient};

#[derive(Debug)]
pub struct EstimatorComparison {
    pub true_gradient: [f64; 3],
    pub expected_gradient: [f64; 3],
    /// Trace of the estimator covariance, exactly enumerated rather than Monte Carlo estimated.
    pub variance: f64,
    pub bias_norm: f64,
}

/// Enumerates all 27 independent groups of three samples from a three-action policy.
/// All estimators use the same unclipped, on-policy gradient at this evaluation point.
pub fn compare_estimator(estimator: AdvantageEstimator) -> Result<EstimatorComparison, LabError> {
    let probabilities = [0.15, 0.35, 0.50];
    let rewards = [0.0, 0.25, 1.0];
    let mean_reward: f64 = probabilities.iter().zip(rewards).map(|(p, r)| p * r).sum();
    let true_gradient =
        std::array::from_fn(|index| probabilities[index] * (rewards[index] - mean_reward));
    let mut expected_gradient = [0.0; 3];
    let mut second_moment = 0.0;
    for first in 0..3 {
        for second in 0..3 {
            for third in 0..3 {
                let actions = [first, second, third];
                let group_probability: f64 = actions
                    .iter()
                    .map(|&action| probabilities[action])
                    .product();
                let outcome_rewards = actions
                    .map(|action| Reward::new(rewards[action]))
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()?;
                let advantages = estimate_advantages(&outcome_rewards, estimator)?;
                let mut gradient = [0.0; 3];
                for (action, advantage) in actions.into_iter().zip(advantages) {
                    let log_probability = LogProbability::new(probabilities[action].ln())?;
                    let loss = clipped_policy_loss(
                        log_probability,
                        log_probability,
                        advantage,
                        ClipRange::new(0.2)?,
                    )?;
                    // Compare gradients of expected reward (ascent), not gradients of loss (descent).
                    let action_gradient = categorical_gradient(
                        &probabilities,
                        action,
                        -loss.log_probability_gradient / 3.0,
                    );
                    for (target, value) in gradient.iter_mut().zip(action_gradient) {
                        *target += value;
                    }
                }
                for (target, value) in expected_gradient.iter_mut().zip(gradient) {
                    *target += group_probability * value;
                }
                second_moment +=
                    group_probability * gradient.iter().map(|value| value * value).sum::<f64>();
            }
        }
    }
    let variance = second_moment
        - expected_gradient
            .iter()
            .map(|value| value * value)
            .sum::<f64>();
    let bias_norm = expected_gradient
        .iter()
        .zip(true_gradient)
        .map(|(actual, exact)| (actual - exact).powi(2))
        .sum::<f64>()
        .sqrt();
    Ok(EstimatorComparison {
        true_gradient,
        expected_gradient,
        variance,
        bias_norm,
    })
}
