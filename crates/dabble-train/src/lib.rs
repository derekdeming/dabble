//! Training algorithms and explicitly selected model-execution backends.
//!
//! Core advantage and scalar-objective operations do not require a tensor engine.
//! Enable `candle` for the trainable pretrained-model backend; the caller owns its training loop.

mod advantages;
pub mod backends;
mod objective;

pub use advantages::{AdvantageEstimator, advantages_for_group, estimate_advantages};
pub use objective::{ClipRange, PolicyLoss, clipped_policy_loss};

use dabble_core::{ContractError, PolicyVersion};
use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
pub enum TrainingError {
    #[error("the group needs at least {minimum} trajectories")]
    IncompleteGroup { minimum: usize },
    #[error("all trajectories in a group must start from the same observation")]
    MixedTasks,
    #[error("the synchronous reference trainer does not train on truncated trajectories")]
    TruncatedTrajectory,
    #[error("expected policy {expected:?}, received sample from {actual:?}")]
    PolicyMismatch {
        expected: PolicyVersion,
        actual: PolicyVersion,
    },
    #[error("{field} is outside its valid range")]
    InvalidParameter { field: &'static str },
    #[error("{operation} produced a nonfinite result")]
    NonFinite { operation: &'static str },
    #[error(transparent)]
    Contract(#[from] ContractError),
}
