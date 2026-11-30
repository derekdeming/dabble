//! Trainable pretrained language models and composable tensor operations.
//!
//! The caller owns the training loop, model variables, optimizer, and policy version.
//! Models load published weights. CUDA is an explicit build feature, not an automatic device choice.

mod batch;
mod loss;
mod models;
mod sampling;

pub use batch::TokenBatch;
pub use loss::{clipped_surrogate, validate_gradients};
pub use models::llama::{LlamaConfig, LlamaModel};
pub use sampling::{TokenSampler, token_log_probabilities};

use candle_core::{DType, Tensor};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum BackendError {
    #[error("{0}")]
    InvalidInput(&'static str),
    #[error("{name} contains nonfinite values")]
    NonFinite { name: &'static str },
    #[error("no gradient for trainable variable {0:?}")]
    MissingGradient(candle_core::TensorId),
    #[error(transparent)]
    Tensor(#[from] candle_core::Error),
    #[error(transparent)]
    Contract(#[from] dabble_types::ContractError),
    #[error(transparent)]
    Training(#[from] crate::train::TrainingError),
    #[error(transparent)]
    Sampling(#[from] rand::distr::weighted::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Config(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, BackendError>;

fn validate_float(tensor: &Tensor) -> Result<()> {
    if !matches!(tensor.dtype(), DType::F32 | DType::F64) {
        return Err(BackendError::InvalidInput("expected F32 or F64 tensor"));
    }
    Ok(())
}

/// Reduces on the tensor's device and transfers one scalar, not the complete payload.
fn validate_finite(tensor: &Tensor, name: &'static str) -> Result<()> {
    validate_float(tensor)?;
    // Comparing elements rejects NaN and both infinities without overflowing a sum.
    let finite = tensor.detach().abs()?.lt(f64::INFINITY)?;
    if finite.min_all()?.to_scalar::<u8>()? == 0 {
        return Err(BackendError::NonFinite { name });
    }
    Ok(())
}
