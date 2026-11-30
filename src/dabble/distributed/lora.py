"""Explicit low-rank weight folding, including batched expert matrices."""

import math

import torch

from dabble.errors import ContractError


@torch.no_grad()
def fold_weights(
    base: torch.Tensor, down: torch.Tensor, up: torch.Tensor, *, scale: float
) -> torch.Tensor:
    """Return W + scale * (B @ A), without mutating base or adapter weights.

    Shapes are [..., output, input], [..., rank, input], [..., output, rank].
    The caller passes the actual adapter scale (including alpha/rank exactly
    once). A failed fold leaves every original tensor unchanged.
    """
    if (
        base.ndim < 2
        or down.ndim != base.ndim
        or up.ndim != base.ndim
        or base.shape[:-2] != down.shape[:-2]
        or base.shape[:-2] != up.shape[:-2]
        or down.shape[-2] <= 0
        or up.shape[-1] != down.shape[-2]
        or base.shape[-1] != down.shape[-1]
        or base.shape[-2] != up.shape[-2]
        or not math.isfinite(scale)
        or any(not t.is_floating_point() for t in (base, down, up))
        or not base.device == down.device == up.device
    ):
        raise ContractError("invalid LoRA shapes, device, dtype, or scaling")
    if any(not torch.isfinite(t).all().item() for t in (base, down, up)):
        raise ContractError("nonfinite LoRA inputs")
    compute = (
        torch.float64 if torch.float64 in (base.dtype, down.dtype, up.dtype) else torch.float32
    )
    candidate = (base.to(compute) + scale * (up.to(compute) @ down.to(compute))).to(base.dtype)
    if not torch.isfinite(candidate).all().item():
        raise ContractError("LoRA folding overflowed the destination dtype")
    return candidate
