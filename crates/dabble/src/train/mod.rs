//! Tensor-independent learning rules, group validation, and policy objectives.
//!
//! The caller composes these primitives with a model backend and owns the training loop.

mod advantages;
mod objective;

pub use advantages::{AdvantageEstimator, advantages_for_group, estimate_advantages};
pub use objective::{ClipRange, PolicyLoss, clipped_policy_loss};

use dabble_types::{ContractError, PolicyVersion};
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
