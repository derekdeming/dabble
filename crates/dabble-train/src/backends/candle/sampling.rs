use candle_core::{D, Tensor};
use dabble_core::{LogProbability, PolicyVersion, Sample};
use rand::{
    Rng,
    distr::{Distribution, weighted::WeightedIndex},
};

use super::{BackendError, Result, validate_finite};

/// Same temperature transform for sampling and differentiable scoring; no support filtering.
pub fn token_log_probabilities(logits: &Tensor, temperature: f64) -> Result<Tensor> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(BackendError::InvalidInput(
            "temperature must be finite and positive",
        ));
    }
    if logits.rank() == 0 || logits.dims().contains(&0) {
        return Err(BackendError::InvalidInput(
            "logits must have nonempty token dimensions",
        ));
    }
    validate_finite(logits, "logits")?;
    let result = candle_nn::ops::log_softmax(&(logits / temperature)?, D::Minus1)?;
    validate_finite(&result, "token log probabilities")?;
    Ok(result)
}

/// Sample one vocabulary row on the host and record the actual normalized distribution.
/// This correctness sampler transfers one vocabulary row; it is not a GPU decoding engine.
pub fn sample_token(
    logits: &Tensor,
    temperature: f64,
    version: PolicyVersion,
    rng: &mut impl Rng,
) -> Result<Sample<u32>> {
    let vocabulary = logits.dims1()?;
    if vocabulary > u32::MAX as usize {
        return Err(BackendError::InvalidInput(
            "vocabulary exceeds U32 token IDs",
        ));
    }
    let weights = token_log_probabilities(&logits.detach(), temperature)?
        .exp()?
        .to_dtype(candle_core::DType::F64)?
        .to_vec1::<f64>()?;
    let total: f64 = weights.iter().sum();
    let action = WeightedIndex::new(&weights)?.sample(rng);
    Ok(Sample {
        action: action as u32,
        behavior_log_probability: LogProbability::new((weights[action] / total).ln())?,
        policy_version: version,
    })
}
