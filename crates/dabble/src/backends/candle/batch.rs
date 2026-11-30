use candle_core::{Device, Tensor};

use super::{BackendError, Result, token_log_probabilities, validate_finite};

/// Right-padded sequences and an explicit next-token response mask. No text is re-tokenized.
pub struct TokenBatch {
    input_ids: Tensor,
    target_ids: Tensor,
    response_mask: Tensor,
    response_lengths: Tensor,
}

impl TokenBatch {
    /// Each sequence contains prompt then response. `response_starts` indexes its first response token.
    pub fn new(
        sequences: &[Vec<u32>],
        response_starts: &[usize],
        vocabulary_size: usize,
        device: &Device,
    ) -> Result<Self> {
        if sequences.is_empty() || sequences.len() != response_starts.len() || vocabulary_size < 2 {
            return Err(BackendError::InvalidInput(
                "need aligned, nonempty sequences and response starts",
            ));
        }
        let length = sequences
            .iter()
            .map(Vec::len)
            .max()
            .ok_or(BackendError::InvalidInput("empty batch"))?;
        sequences
            .len()
            .checked_mul(length)
            .ok_or(BackendError::InvalidInput(
                "batch dimensions overflow usize",
            ))?;
        if length < 2 || length > u32::MAX as usize {
            return Err(BackendError::InvalidInput(
                "a sequence needs context and at least one target token",
            ));
        }
        let mut ids = vec![0u32; sequences.len() * length];
        let mut mask = vec![0u8; sequences.len() * (length - 1)];
        let mut response_lengths = Vec::with_capacity(sequences.len());
        for (row, (sequence, &start)) in sequences.iter().zip(response_starts).enumerate() {
            if start == 0
                || start >= sequence.len()
                || sequence
                    .iter()
                    .any(|&token| token as usize >= vocabulary_size)
            {
                return Err(BackendError::InvalidInput(
                    "invalid token ID or empty prompt/response",
                ));
            }
            ids[row * length..row * length + sequence.len()].copy_from_slice(sequence);
            mask[row * (length - 1) + start - 1..row * (length - 1) + sequence.len() - 1].fill(1);
            response_lengths.push((sequence.len() - start) as u32);
        }
        let input_ids = Tensor::from_vec(ids, (sequences.len(), length), device)?;
        let target_ids = input_ids.narrow(1, 1, length - 1)?.contiguous()?;
        Ok(Self {
            input_ids,
            target_ids,
            response_mask: Tensor::from_vec(mask, (sequences.len(), length - 1), device)?,
            response_lengths: Tensor::new(response_lengths.as_slice(), device)?,
        })
    }

    pub fn input_ids(&self) -> &Tensor {
        &self.input_ids
    }
    pub fn response_mask(&self) -> &Tensor {
        &self.response_mask
    }

    /// Scores token t+1 from logits at t. Returns [batch, time-1], including masked positions.
    pub fn log_probabilities(&self, logits: &Tensor, temperature: f64) -> Result<Tensor> {
        let (batch, time, _) = logits.dims3()?;
        if (batch, time) != self.input_ids.dims2()? {
            return Err(BackendError::InvalidInput(
                "logits do not align with the token batch",
            ));
        }
        let log_probabilities =
            token_log_probabilities(&logits.narrow(1, 0, time - 1)?, temperature)?;
        Ok(log_probabilities
            .gather(&self.target_ids.unsqueeze(2)?, 2)?
            .squeeze(2)?)
    }

    /// Mean within each response, then mean across responses. This is the only normalization.
    pub fn mean_response_loss(&self, per_token_loss: &Tensor) -> Result<Tensor> {
        if per_token_loss.dims() != self.response_mask.dims() {
            return Err(BackendError::InvalidInput(
                "loss and response mask shapes differ",
            ));
        }
        validate_finite(per_token_loss, "per-token loss")?;
        let mask = self.response_mask.to_dtype(per_token_loss.dtype())?;
        let lengths = self.response_lengths.to_dtype(per_token_loss.dtype())?;
        // Avoid summing large, unscaled losses before dividing by response and batch sizes.
        let denominators = (lengths * self.input_ids.dim(0)? as f64)?.unsqueeze(1)?;
        let weights = mask.broadcast_div(&denominators)?;
        let loss = (per_token_loss * weights)?.sum_all()?;
        validate_finite(&loss, "mean response loss")?;
        Ok(loss)
    }
}
