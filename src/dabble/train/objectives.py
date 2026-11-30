"""Tensor objectives. Reduction and response masking have one owner: TokenBatch."""

import math
from dataclasses import dataclass

import torch

from dabble.errors import ContractError


@dataclass(frozen=True)
class ClipRange:
    epsilon: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.epsilon) or not 0 < self.epsilon < 1:
            raise ContractError("clip epsilon must be finite and between zero and one")


def clipped_surrogate(
    current: torch.Tensor, behavior: torch.Tensor, advantages: torch.Tensor, clipping: ClipRange
) -> torch.Tensor:
    """Negative PPO clipped surrogate per token; no KL or implicit normalization.

    At clipping ties the unclipped branch supplies the derivative. Behavior
    probabilities and advantages are treated as fixed data, even if attached.
    """
    if (
        current.shape != behavior.shape
        or current.shape != advantages.shape
        or current.dtype != behavior.dtype
        or current.dtype != advantages.dtype
        or current.device != behavior.device
        or current.device != advantages.device
        or current.dtype not in (torch.float32, torch.float64)
    ):
        raise ContractError(
            "objective inputs must have identical floating shapes, dtypes, and devices"
        )
    if any(not torch.isfinite(value).all().item() for value in (current, behavior, advantages)):
        raise ContractError("objective inputs must be finite")
    if (current > 0).any().item() or (behavior > 0).any().item():
        raise ContractError("log probabilities must be nonpositive")
    ratio = (current - behavior.detach()).exp()
    fixed = advantages.detach()
    surrogate = ratio * fixed
    bounded = ratio.clamp(1 - clipping.epsilon, 1 + clipping.epsilon) * fixed
    if any(not torch.isfinite(value).all().item() for value in (ratio, surrogate, bounded)):
        raise ContractError("probability ratio or surrogate overflowed")
    return -torch.where(surrogate <= bounded, surrogate, bounded)
