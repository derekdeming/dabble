//! Bounded local rollout generation, separate from policy updates and environment rules.

use std::num::NonZeroUsize;

use dabble_gym::{Environment, Transition};
use dabble_types::{ContractError, Decision, EpisodeEnd, Policy, Trajectory};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RolloutError<EnvironmentError: std::error::Error, PolicyError: std::error::Error> {
    #[error("environment failed: {0}")]
    Environment(EnvironmentError),
    #[error("policy sampling failed: {0}")]
    Policy(PolicyError),
    #[error(transparent)]
    Contract(#[from] ContractError),
}

/// Runs at most `max_steps` policy decisions. A terminal final step is completed, not truncated.
/// Calls are synchronous local computations; this function does not enforce remote deadlines.
#[allow(clippy::type_complexity)]
pub fn rollout<E, P>(
    environment: &mut E,
    policy: &mut P,
    max_steps: NonZeroUsize,
) -> Result<Trajectory<E::Observation, E::Action>, RolloutError<E::Error, P::Error>>
where
    E: Environment,
    P: Policy<E::Observation, E::Action>,
{
    let mut observation = environment.reset().map_err(RolloutError::Environment)?;
    let mut decisions = Vec::new();
    for _ in 0..max_steps.get() {
        let sample = policy.sample(&observation).map_err(RolloutError::Policy)?;
        match environment
            .step(&sample.action)
            .map_err(RolloutError::Environment)?
        {
            Transition::Complete { reward } => {
                decisions.push(Decision {
                    observation,
                    sample,
                    reward,
                });
                return Ok(Trajectory::new(decisions, EpisodeEnd::Completed)?);
            }
            Transition::Continue {
                observation: next,
                reward,
            } => {
                decisions.push(Decision {
                    observation,
                    sample,
                    reward,
                });
                observation = next;
            }
        }
    }
    Ok(Trajectory::new(decisions, EpisodeEnd::StepLimit)?)
}
