use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

use candle_core::{D, DType, Device, Module, Tensor, Var};
use candle_nn::{Embedding, Linear, RmsNorm, VarBuilder, embedding, linear_no_bias};
use serde::Deserialize;

use crate::backends::candle::{BackendError, Result, validate_finite};

/// The supported Hugging Face Llama configuration. Required fields are never synthesized.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LlamaConfig {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub hidden_act: String,
    pub attention_bias: bool,
    pub attention_dropout: f64,
    pub rope_interleaved: bool,
    // Serde unit accepts only null. Scaled rotary variants require their own implementation.
    pub rope_scaling: (),
    pub pretraining_tp: usize,
    pub eos_token_id: u32,
    pub bos_token_id: u32,
    pub initializer_range: f64,
    pub is_llama_config: bool,
    pub torch_dtype: String,
    pub transformers_version: String,
    pub use_cache: bool,
}

impl LlamaConfig {
    fn validate(&self, context: usize) -> Result<()> {
        if self.model_type != "llama"
            || self.architectures != ["LlamaForCausalLM"]
            || self.hidden_act != "silu"
            || self.attention_bias
            || self.attention_dropout != 0.0
            || self.rope_interleaved
            || self.pretraining_tp != 1
        {
            return Err(BackendError::InvalidInput(
                "unsupported Llama architecture or attention/rotary configuration",
            ));
        }
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self.hidden_size.is_multiple_of(self.num_attention_heads)
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
            || !(self.hidden_size / self.num_attention_heads).is_multiple_of(2)
            || self.vocab_size < 2
            || self.vocab_size > u32::MAX as usize
            || self.eos_token_id as usize >= self.vocab_size
            || context < 2
            || context > self.max_position_embeddings
            || context > u32::MAX as usize
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
        {
            return Err(BackendError::InvalidInput(
                "invalid Llama dimensions, context, or normalization parameters",
            ));
        }
        for (left, right) in [
            (context, context),
            (self.vocab_size, self.hidden_size),
            (self.hidden_size, self.hidden_size),
            (self.hidden_size, self.intermediate_size),
        ] {
            left.checked_mul(right)
                .and_then(|count| count.checked_mul(4))
                .ok_or(BackendError::InvalidInput(
                    "model dimensions overflow usize",
                ))?;
        }
        Ok(())
    }
}

struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn new(config: &LlamaConfig, vb: VarBuilder<'_>) -> Result<Self> {
        let head_dim = config.hidden_size / config.num_attention_heads;
        let kv_width = head_dim * config.num_key_value_heads;
        Ok(Self {
            query: linear_no_bias(config.hidden_size, config.hidden_size, vb.pp("q_proj"))?,
            key: linear_no_bias(config.hidden_size, kv_width, vb.pp("k_proj"))?,
            value: linear_no_bias(config.hidden_size, kv_width, vb.pp("v_proj"))?,
            output: linear_no_bias(config.hidden_size, config.hidden_size, vb.pp("o_proj"))?,
            heads: config.num_attention_heads,
            kv_heads: config.num_key_value_heads,
            head_dim,
        })
    }

    fn forward(
        &self,
        hidden: &Tensor,
        mask: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let (batch, length, width) = hidden.dims3()?;
        let query = self
            .query
            .forward(hidden)?
            .reshape((batch, length, self.heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let key = self
            .key
            .forward(hidden)?
            .reshape((batch, length, self.kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let value = self
            .value
            .forward(hidden)?
            .reshape((batch, length, self.kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        // Explicit differentiable RoPE. The inference-only fused helper has no backward.
        let query = candle_nn::rotary_emb::rope_slow(&query, cos, sin)?;
        let key = candle_nn::rotary_emb::rope_slow(&key, cos, sin)?;
        let expand = |tensor: Tensor| -> candle_core::Result<Tensor> {
            tensor
                .unsqueeze(2)?
                .broadcast_as((
                    batch,
                    self.kv_heads,
                    self.heads / self.kv_heads,
                    length,
                    self.head_dim,
                ))?
                .reshape((batch, self.heads, length, self.head_dim))?
                .contiguous()
        };
        let key = expand(key)?;
        let value = expand(value)?;
        let scores = (query.matmul(&key.transpose(2, 3)?)? / (self.head_dim as f64).sqrt())?
            .broadcast_add(mask)?;
        let attention = candle_nn::ops::softmax(&scores, D::Minus1)?;
        let attended = attention
            .matmul(&value)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, length, width))?;
        Ok(self.output.forward(&attended)?)
    }
}

struct DecoderLayer {
    attention_norm: RmsNorm,
    attention: Attention,
    feed_forward_norm: RmsNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl DecoderLayer {
    fn new(config: &LlamaConfig, vb: VarBuilder<'_>) -> Result<Self> {
        let norm = |name| -> Result<RmsNorm> {
            Ok(RmsNorm::new(
                vb.pp(name).get(config.hidden_size, "weight")?,
                config.rms_norm_eps,
            ))
        };
        Ok(Self {
            attention_norm: norm("input_layernorm")?,
            attention: Attention::new(config, vb.pp("self_attn"))?,
            feed_forward_norm: norm("post_attention_layernorm")?,
            gate: linear_no_bias(
                config.hidden_size,
                config.intermediate_size,
                vb.pp("mlp.gate_proj"),
            )?,
            up: linear_no_bias(
                config.hidden_size,
                config.intermediate_size,
                vb.pp("mlp.up_proj"),
            )?,
            down: linear_no_bias(
                config.intermediate_size,
                config.hidden_size,
                vb.pp("mlp.down_proj"),
            )?,
        })
    }

    fn forward(
        &self,
        hidden: &Tensor,
        mask: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let attention =
            self.attention
                .forward(&self.attention_norm.forward_diff(hidden)?, mask, cos, sin)?;
        let residual = (hidden + attention)?;
        let normalized = self.feed_forward_norm.forward_diff(&residual)?;
        let activated =
            (self.gate.forward(&normalized)?.silu()? * self.up.forward(&normalized)?)?;
        Ok((residual + self.down.forward(&activated)?)?)
    }
}

/// A trainable implementation of the published Llama architecture used by SmolLM2.
/// Loads actual safetensors parameters; there is no random initialization path.
pub struct LlamaModel {
    config: LlamaConfig,
    variables: BTreeMap<String, Var>,
    embeddings: Embedding,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    head: Linear,
    context: usize,
    cos: Tensor,
    sin: Tensor,
    mask: Tensor,
}

impl LlamaModel {
    /// Loads an unsharded Hugging Face checkpoint for F32 training on the explicitly chosen device.
    pub fn load(directory: &Path, context: usize, device: &Device) -> Result<Self> {
        let config: LlamaConfig =
            serde_json::from_slice(&std::fs::read(directory.join("config.json"))?)?;
        config.validate(context)?;
        let tensors = candle_core::safetensors::load(directory.join("model.safetensors"), device)?;
        let expected_count = config
            .num_hidden_layers
            .checked_mul(9)
            .and_then(|count| count.checked_add(if config.tie_word_embeddings { 2 } else { 3 }))
            .ok_or(BackendError::InvalidInput("parameter count overflow"))?;
        if tensors.len() != expected_count {
            return Err(BackendError::InvalidInput(
                "checkpoint tensor inventory does not match the model configuration",
            ));
        }
        let mut variables = BTreeMap::new();
        for (name, tensor) in tensors {
            if !matches!(tensor.dtype(), DType::BF16 | DType::F16 | DType::F32) {
                return Err(BackendError::InvalidInput(
                    "expected floating-point pretrained weights, not quantized tensors",
                ));
            }
            let tensor = tensor.to_dtype(DType::F32)?;
            validate_finite(&tensor, "checkpoint parameter")?;
            variables.insert(name, Var::from_tensor(&tensor)?);
        }
        let tensors: HashMap<String, Tensor> = variables
            .iter()
            .map(|(name, variable)| (name.clone(), variable.as_tensor().clone()))
            .collect();
        // This builder rejects missing names; initialization hints cannot create replacement weights.
        let vb = VarBuilder::from_tensors(tensors, DType::F32, device);
        let embeddings = embedding(
            config.vocab_size,
            config.hidden_size,
            vb.pp("model.embed_tokens"),
        )?;
        let layers = (0..config.num_hidden_layers)
            .map(|index| DecoderLayer::new(&config, vb.pp(format!("model.layers.{index}"))))
            .collect::<Result<_>>()?;
        let norm = RmsNorm::new(
            vb.pp("model.norm").get(config.hidden_size, "weight")?,
            config.rms_norm_eps,
        );
        let head = if config.tie_word_embeddings {
            Linear::new(embeddings.embeddings().clone(), None)
        } else {
            linear_no_bias(config.hidden_size, config.vocab_size, vb.pp("lm_head"))?
        };
        let head_dim = config.hidden_size / config.num_attention_heads;
        let frequencies: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|index| 1.0 / config.rope_theta.powf(index as f32 / head_dim as f32))
            .collect();
        let positions = Tensor::arange(0u32, context as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((context, 1))?;
        let angles = positions
            .matmul(&Tensor::new(frequencies.as_slice(), device)?.reshape((1, head_dim / 2))?)?;
        let mask: Vec<f32> = (0..context)
            .flat_map(|row| {
                (0..context).map(move |column| if column > row { f32::NEG_INFINITY } else { 0.0 })
            })
            .collect();
        Ok(Self {
            config,
            variables,
            embeddings,
            layers,
            norm,
            head,
            context,
            cos: angles.cos()?,
            sin: angles.sin()?,
            mask: Tensor::from_vec(mask, (1, 1, context, context), device)?,
        })
    }

    pub fn config(&self) -> &LlamaConfig {
        &self.config
    }
    pub fn variables(&self) -> &BTreeMap<String, Var> {
        &self.variables
    }

    /// Full-sequence logits, [batch, time, vocabulary]. Inputs must use right padding and valid IDs.
    /// No persistent KV cache is retained across sampling, scoring, or optimizer updates.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let (batch, length) = input_ids.dims2()?;
        if batch == 0 || length == 0 || length > self.context || input_ids.dtype() != DType::U32 {
            return Err(BackendError::InvalidInput(
                "expected nonempty U32 inputs within the configured context limit",
            ));
        }
        let mask = self.mask.narrow(2, 0, length)?.narrow(3, 0, length)?;
        let mut hidden = self.embeddings.forward(input_ids)?;
        for layer in &self.layers {
            hidden = layer.forward(&hidden, &mask, &self.cos, &self.sin)?;
        }
        Ok(self.head.forward(&self.norm.forward_diff(&hidden)?)?)
    }
}
