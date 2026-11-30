"""Load published weights without random-parameter substitution."""

from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM, PreTrainedModel

from dabble.data import TokenBatch
from dabble.errors import ContractError


def load_model(
    directory: Path, *, device: torch.device, dtype: torch.dtype = torch.float32
) -> PreTrainedModel:
    if dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ContractError("select float32, bfloat16, or float16 model weights")
    if device.type not in ("cpu", "cuda"):
        raise ContractError("this backend supports explicitly selected CPU or CUDA devices")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ContractError("the requested CUDA backend is unavailable")
    model, report = AutoModelForCausalLM.from_pretrained(
        directory,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=dtype,
        attn_implementation="eager",
        output_loading_info=True,
    )
    if any(
        report[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ContractError("checkpoint parameter inventory does not match the official model")
    if any(not torch.isfinite(parameter).all().item() for parameter in model.parameters()):
        raise ContractError("checkpoint contains nonfinite parameters")
    # Evaluation mode disables dropout but still permits autograd. Sampling and
    # scoring must represent the same policy distribution during RL updates.
    return model.to(device).eval()


def score_tokens(model: nn.Module, batch: TokenBatch, *, temperature: float) -> torch.Tensor:
    if model.training:
        raise ContractError("RL token scoring requires dropout disabled with model.eval()")
    logits = model(batch.input_ids, use_cache=False).logits
    return batch.log_probabilities(logits, temperature)
