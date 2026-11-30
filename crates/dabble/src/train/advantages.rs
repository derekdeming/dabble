use dabble_types::{EpisodeEnd, PolicyVersion, Reward, Trajectory};

use super::TrainingError;

#[derive(Clone, Copy, Debug)]
pub enum AdvantageEstimator {
    Reinforce,
    GroupCentered,
    LeaveOneOut,
    /// Uses population standard deviation, with epsilon added after the square root.
    Grpo {
        epsilon: f64,
    },
}

/// Estimates one outcome advantage per trajectory, with no gradient through rewards/baselines.
pub fn estimate_advantages(
    rewards: &[Reward],
    estimator: AdvantageEstimator,
) -> Result<Vec<f64>, TrainingError> {
    let minimum = if matches!(estimator, AdvantageEstimator::Reinforce) {
        1
    } else {
        2
    };
    if rewards.len() < minimum {
        return Err(TrainingError::IncompleteGroup { minimum });
    }
    if matches!(estimator, AdvantageEstimator::Reinforce) {
        return Ok(rewards.iter().map(|r| r.value()).collect());
    }
    if let AdvantageEstimator::Grpo { epsilon } = estimator
        && (!epsilon.is_finite() || epsilon <= 0.0)
    {
        return Err(TrainingError::InvalidParameter {
            field: "GRPO epsilon",
        });
    }
    // Equal rewards carry no relative signal. Avoid introducing one through rounded means.
    if rewards
        .iter()
        .all(|reward| reward.value() == rewards[0].value())
    {
        return Ok(vec![0.0; rewards.len()]);
    }
    let count = rewards.len() as f64;
    let mean: f64 = rewards.iter().map(|r| r.value() / count).sum();
    let centered: Vec<f64> = rewards.iter().map(|r| r.value() - mean).collect();
    let scale = match estimator {
        AdvantageEstimator::LeaveOneOut => count / (count - 1.0),
        AdvantageEstimator::Grpo { epsilon } => {
            let variance: f64 = centered.iter().map(|value| value * value / count).sum();
            if !variance.is_finite() {
                return Err(TrainingError::NonFinite {
                    operation: "reward variance",
                });
            }
            1.0 / (variance.sqrt() + epsilon)
        }
        AdvantageEstimator::GroupCentered | AdvantageEstimator::Reinforce => 1.0,
    };
    let advantages: Vec<f64> = centered.iter().map(|value| value * scale).collect();
    if advantages.iter().any(|value| !value.is_finite()) {
        return Err(TrainingError::NonFinite {
            operation: "advantage estimation",
        });
    }
    Ok(advantages)
}

/// Validates complete, same-task, same-policy groups before computing their advantages.
pub fn advantages_for_group<Observation: PartialEq, Action>(
    trajectories: &[Trajectory<Observation, Action>],
    expected_version: PolicyVersion,
    estimator: AdvantageEstimator,
) -> Result<Vec<f64>, TrainingError> {
    let first = trajectories
        .first()
        .ok_or(TrainingError::IncompleteGroup { minimum: 1 })?;
    for trajectory in trajectories {
        if trajectory.initial_observation() != first.initial_observation() {
            return Err(TrainingError::MixedTasks);
        }
        if trajectory.end() != EpisodeEnd::Completed {
            return Err(TrainingError::TruncatedTrajectory);
        }
        for decision in trajectory.decisions() {
            if decision.sample.policy_version != expected_version {
                return Err(TrainingError::PolicyMismatch {
                    expected: expected_version,
                    actual: decision.sample.policy_version,
                });
            }
        }
    }
    let rewards: Vec<Reward> = trajectories.iter().map(Trajectory::total_reward).collect();
    estimate_advantages(&rewards, estimator)
}
