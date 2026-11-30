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
pub use sampling::{sample_token, token_log_probabilities};

use candle_core::{DType, Tensor};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum BackendError {
    #[error("{0}")]
    InvalidInput(&'static str),
    #[error("{name} contains nonfinite values or its validation sum overflowed")]
    NonFinite { name: &'static str },
    #[error("no gradient for trainable variable {0:?}")]
    MissingGradient(candle_core::TensorId),
    #[error(transparent)]
    Tensor(#[from] candle_core::Error),
    #[error(transparent)]
    Contract(#[from] dabble_core::ContractError),
    #[error(transparent)]
    Training(#[from] crate::TrainingError),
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
    let sum = tensor.detach().abs()?.sum_all()?;
    let finite = match sum.dtype() {
        DType::F32 => sum.to_scalar::<f32>()?.is_finite(),
        DType::F64 => sum.to_scalar::<f64>()?.is_finite(),
        _ => return Err(BackendError::InvalidInput("expected F32 or F64 tensor")),
    };
    if !finite {
        return Err(BackendError::NonFinite { name });
    }
    Ok(())
}
