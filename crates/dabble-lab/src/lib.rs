//! Finite CPU experiments. Results do not establish language-model quality or GPU performance.

pub mod comparison;
pub mod policy;
pub mod training;

use dabble::train::TrainingError;
use dabble_types::ContractError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum LabError {
    #[error(transparent)]
    Contract(#[from] ContractError),
    #[error(transparent)]
    Training(#[from] TrainingError),
    #[error("invalid categorical sampling weights: {0}")]
    Sampling(#[from] rand::distr::weighted::Error),
    #[error("{0}")]
    InvalidConfiguration(&'static str),
    #[error("update produced nonfinite parameters; no parameters were changed")]
    NonFiniteUpdate,
}
