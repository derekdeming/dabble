use std::num::NonZeroUsize;

use dabble::train::{AdvantageEstimator, ClipRange};
use dabble_agent::{RolloutError, rollout};
use dabble_gym::addition::{AdditionEnvironment, AdditionError, AdditionTask, TASKS};
use thiserror::Error;

use crate::{LabError, policy::TabularPolicy};

#[derive(Clone, Copy, Debug)]
pub struct ExperimentConfig {
    pub seed: u64,
    pub updates: NonZeroUsize,
    pub group_size: NonZeroUsize,
    pub learning_rate: f64,
    pub estimator: AdvantageEstimator,
}

#[derive(Debug)]
pub struct ExperimentResult {
    pub initial_expected_reward: f64,
    pub final_expected_reward: f64,
    pub sampled_actions: usize,
    pub policy_updates: u64,
}

#[derive(Debug, Error)]
pub enum ExperimentError {
    #[error(transparent)]
    Lab(#[from] LabError),
    #[error(transparent)]
    Rollout(#[from] RolloutError<AdditionError, LabError>),
}

pub fn train_addition(config: ExperimentConfig) -> Result<ExperimentResult, ExperimentError> {
    if config.group_size.get() < 2
        || !config.learning_rate.is_finite()
        || config.learning_rate <= 0.0
    {
        return Err(LabError::InvalidConfiguration(
            "need at least two samples per group and positive finite learning rate",
        )
        .into());
    }
    let sampled_actions = config
        .updates
        .get()
        .checked_mul(TASKS)
        .and_then(|count| count.checked_mul(config.group_size.get()))
        .ok_or(LabError::InvalidConfiguration(
            "requested experiment size overflows usize",
        ))?;
    let mut policy = TabularPolicy::new(config.seed);
    let initial_expected_reward = policy.expected_reward();
    for _ in 0..config.updates.get() {
        let mut groups = Vec::with_capacity(TASKS);
        for task in AdditionTask::all() {
            let mut environment = AdditionEnvironment::new(task);
            let mut group = Vec::new();
            for _ in 0..config.group_size.get() {
                group.push(rollout(&mut environment, &mut policy, NonZeroUsize::MIN)?);
            }
            groups.push(group);
        }
        policy.update(
            &groups,
            config.estimator,
            config.learning_rate,
            ClipRange::new(0.2).map_err(LabError::from)?,
        )?;
    }
    Ok(ExperimentResult {
        initial_expected_reward,
        final_expected_reward: policy.expected_reward(),
        sampled_actions,
        policy_updates: policy.version().0,
    })
}
