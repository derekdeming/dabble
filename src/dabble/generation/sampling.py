"""Bounded local generation using the same model and probabilities as training."""

from dataclasses import dataclass

import torch
from torch import nn

from dabble.data import token_log_probabilities
from dabble.errors import ContractError


@dataclass(frozen=True)
class TokenSamples:
    tokens: torch.Tensor
    behavior_log_probabilities: torch.Tensor
    policy_version: int


@torch.no_grad()
def sample_next_tokens(
    model: nn.Module,
    prompt: torch.Tensor,
    *,
    count: int,
    temperature: float,
    policy_version: int,
    generator: torch.Generator,
) -> TokenSamples:
    """Sample a group of one-token actions after one prompt forward pass.

    This is an explicitly one-action task, not a truncated multi-token episode.
    No top-k/top-p filtering or hidden generation configuration changes support.
    """
    if (
        prompt.ndim != 1
        or prompt.dtype != torch.int64
        or prompt.numel() == 0
        or type(count) is not int
        or count <= 0
        or type(policy_version) is not int
        or policy_version < 0
        or model.training
        or (prompt < 0).any().item()
    ):
        raise ContractError("invalid prompt, group size, policy version, or model mode")
    logits = model(prompt.unsqueeze(0), use_cache=False).logits[0, -1]
    log_probabilities = token_log_probabilities(logits, temperature)
    actions = torch.multinomial(
        log_probabilities.exp(), count, replacement=True, generator=generator
    )
    return TokenSamples(actions, log_probabilities[actions], policy_version)
