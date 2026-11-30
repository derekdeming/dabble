use dabble_types::LogProbability;

use super::TrainingError;

/// A validated symmetric clipping interval shared by scalar and tensor implementations.
#[derive(Clone, Copy, Debug)]
pub struct ClipRange {
    lower: f64,
    upper: f64,
}

impl ClipRange {
    pub fn new(epsilon: f64) -> Result<Self, TrainingError> {
        if !epsilon.is_finite() || epsilon <= 0.0 || epsilon >= 1.0 {
            return Err(TrainingError::InvalidParameter {
                field: "clip epsilon",
            });
        }
        Ok(Self {
            lower: 1.0 - epsilon,
            upper: 1.0 + epsilon,
        })
    }

    pub fn lower(self) -> f64 {
        self.lower
    }
    pub fn upper(self) -> f64 {
        self.upper
    }
}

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
    clipping: ClipRange,
) -> Result<PolicyLoss, TrainingError> {
    if !advantage.is_finite() {
        return Err(TrainingError::InvalidParameter { field: "advantage" });
    }
    let ratio = (current.value() - behavior.value()).exp();
    let surrogate = ratio * advantage;
    let bounded = ratio.clamp(clipping.lower(), clipping.upper()) * advantage;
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
