use crate::{ContractError, LogProbability, PolicyVersion, Reward};

#[derive(Clone, Debug)]
pub struct Sample<Action> {
    pub action: Action,
    pub behavior_log_probability: LogProbability,
    pub policy_version: PolicyVersion,
}

/// Synchronous local policy capability. Network/GPU workers need a separate async adapter.
pub trait Policy<Observation, Action> {
    type Error: std::error::Error;

    fn sample(&mut self, observation: &Observation) -> Result<Sample<Action>, Self::Error>;
}

#[derive(Clone, Debug)]
pub struct Decision<Observation, Action> {
    pub observation: Observation,
    pub sample: Sample<Action>,
    pub reward: Reward,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EpisodeEnd {
    Completed,
    StepLimit,
}

#[derive(Clone, Debug)]
pub struct Trajectory<Observation, Action> {
    decisions: Vec<Decision<Observation, Action>>,
    end: EpisodeEnd,
    total_reward: Reward,
}

impl<Observation, Action> Trajectory<Observation, Action> {
    pub fn new(
        decisions: Vec<Decision<Observation, Action>>,
        end: EpisodeEnd,
    ) -> Result<Self, ContractError> {
        if decisions.is_empty() {
            return Err(ContractError::EmptyTrajectory);
        }
        let total_reward = Reward::new(decisions.iter().map(|step| step.reward.value()).sum())?;
        Ok(Self {
            decisions,
            end,
            total_reward,
        })
    }

    pub fn decisions(&self) -> &[Decision<Observation, Action>] {
        &self.decisions
    }

    pub fn end(&self) -> EpisodeEnd {
        self.end
    }

    pub fn total_reward(&self) -> Reward {
        self.total_reward
    }

    pub fn initial_observation(&self) -> &Observation {
        // Construction guarantees a nonempty decision sequence; it is never mutably exposed.
        &self.decisions[0].observation
    }
}
