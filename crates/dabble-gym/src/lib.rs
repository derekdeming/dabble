//! Environment contracts. Environment observations are not policy actions or loss targets.

pub mod addition;

use dabble_types::Reward;

pub enum Transition<Observation> {
    Continue {
        observation: Observation,
        reward: Reward,
    },
    Complete {
        reward: Reward,
    },
}

/// An owned, synchronous local environment. No remote tool execution is implemented yet.
pub trait Environment {
    type Observation;
    type Action;
    type Error: std::error::Error;

    fn reset(&mut self) -> Result<Self::Observation, Self::Error>;
    fn step(&mut self, action: &Self::Action)
    -> Result<Transition<Self::Observation>, Self::Error>;
}
