use crate::train::ClipRange;
use candle_core::{Tensor, Var, backprop::GradStore};

use super::{BackendError, Result, validate_finite};

/// Negative clipped surrogate per token. Rewards/behavior probabilities are fixed data.
/// Pass [batch, time] tensors; expand sequence advantages explicitly before this call.
pub fn clipped_surrogate(
    current: &Tensor,
    behavior: &Tensor,
    advantages: &Tensor,
    clipping: ClipRange,
) -> Result<Tensor> {
    if current.dims() != behavior.dims()
        || current.dims() != advantages.dims()
        || current.dtype() != behavior.dtype()
        || current.dtype() != advantages.dtype()
    {
        return Err(BackendError::InvalidInput(
            "loss inputs must have identical shapes and dtypes",
        ));
    }
    for (tensor, name) in [
        (current, "current log probabilities"),
        (behavior, "behavior log probabilities"),
        (advantages, "advantages"),
    ] {
        validate_finite(tensor, name)?;
    }
    let ratio = (current - behavior.detach())?.exp()?;
    validate_finite(&ratio, "probability ratios")?;
    let advantages = advantages.detach();
    let surrogate = (&ratio * &advantages)?;
    let bounded = (ratio.clamp(clipping.lower(), clipping.upper())? * advantages)?;
    // At a tie, retain the unclipped derivative, matching the scalar contract.
    // Candle's nested minimum/clamp averages derivatives at exact boundaries.
    let loss = surrogate
        .le(&bounded)?
        .where_cond(&surrogate, &bounded)?
        .neg()?;
    validate_finite(&loss, "clipped surrogate")?;
    Ok(loss)
}

/// Check every intended trainable parameter before invoking an optimizer. No missing-gradient skip.
pub fn validate_gradients(variables: &[Var], gradients: &GradStore) -> Result<()> {
    if variables.is_empty() {
        return Err(BackendError::InvalidInput("no trainable variables"));
    }
    for variable in variables {
        let gradient = gradients
            .get(variable)
            .ok_or(BackendError::MissingGradient(variable.id()))?;
        if gradient.dims() != variable.dims()
            || gradient.dtype() != variable.dtype()
            || !gradient.device().same_device(variable.device())
        {
            return Err(BackendError::InvalidInput(
                "gradient shape, dtype, or device does not match its parameter",
            ));
        }
        validate_finite(gradient, "parameter gradient")?;
    }
    Ok(())
}
