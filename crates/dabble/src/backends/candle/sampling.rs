use candle_core::{D, Tensor};
use dabble_types::{LogProbability, PolicyVersion, Sample};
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

/// An immutable sampling distribution for one context and policy version.
/// Normalize and transfer the vocabulary row once, then reuse it for independent draws.
/// Rebuild when context, temperature, or weights change; this is a host sampler, not a GPU decoder.
pub struct TokenSampler {
    weights: Vec<f64>,
    distribution: WeightedIndex<f64>,
    log_total: f64,
    version: PolicyVersion,
}

impl TokenSampler {
    pub fn new(logits: &Tensor, temperature: f64, version: PolicyVersion) -> Result<Self> {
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
        let distribution = WeightedIndex::new(&weights)?;
        let log_total = distribution.total_weight().ln();
        Ok(Self {
            weights,
            distribution,
            log_total,
            version,
        })
    }

    /// Record the normalized probability used to draw this token, with its fixed policy version.
    pub fn sample(&self, rng: &mut impl Rng) -> Result<Sample<u32>> {
        let action = self.distribution.sample(rng);
        Ok(Sample {
            action: action as u32,
            behavior_log_probability: LogProbability::new(
                self.weights[action].ln() - self.log_total,
            )?,
            policy_version: self.version,
        })
    }
}
