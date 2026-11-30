//! Shared values, trajectories, and policy contracts for post-training.
//!
//! Agents, environments, and model backends use these types without depending on
//! training algorithms, tensor engines, or transport implementations.

mod trajectory;
mod values;

pub use trajectory::{Decision, EpisodeEnd, Policy, Sample, Trajectory};
pub use values::{ContractError, LogProbability, PolicyVersion, Reward};
