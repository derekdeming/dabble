use dabble_core::LogProbability;

use crate::TrainingError;

#[derive(Clone, Copy, Debug)]
pub struct PolicyLoss {
    pub value: f64,
    /// Derivative with respect to the current action log probability; behavior is held fixed.
    pub log_probability_gradient: f64,
    pub clipped: bool,
}

/// One action's negative PPO clipped surrogate. No KL penalty or off-policy correction is added.
pub fn clipped_policy_loss(
    current: LogProbability,
    behavior: LogProbability,
    advantage: f64,
    clip_epsilon: f64,
) -> Result<PolicyLoss, TrainingError> {
    if !clip_epsilon.is_finite() || clip_epsilon <= 0.0 || clip_epsilon >= 1.0 {
        return Err(TrainingError::InvalidParameter {
            field: "clip epsilon",
        });
    }
    if !advantage.is_finite() {
        return Err(TrainingError::InvalidParameter { field: "advantage" });
    }
    let ratio = (current.value() - behavior.value()).exp();
    let surrogate = ratio * advantage;
    let bounded = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantage;
    if !ratio.is_finite() || !surrogate.is_finite() || !bounded.is_finite() {
        return Err(TrainingError::NonFinite {
            operation: "policy loss",
        });
    }
    let clipped = surrogate > bounded;
    Ok(PolicyLoss {
        value: -surrogate.min(bounded),
        log_probability_gradient: if clipped { 0.0 } else { -surrogate },
        clipped,
    })
}
