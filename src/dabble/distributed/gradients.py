"""Explicit loss weighting and bounded synchronization of replicated gradients."""

import math
from enum import Enum

import torch
import torch.distributed as dist
from torch import nn

from dabble.errors import ContractError

from .runtime import agree_on, require_everywhere


class Reduction(Enum):
    SUM = "sum"
    MEAN = "mean"


def token_mean(
    local_sum: torch.Tensor,
    local_tokens: int,
    group: dist.ProcessGroup,
    *,
    gradient_reduction: Reduction,
) -> torch.Tensor:
    """Weight by global valid tokens, including ranks with zero valid tokens.

    Pass SUM for explicit summed gradients and MEAN for FSDP/DDP averaging.
    Call once per complete accumulation window, or use the same window-wide
    denominator for every microbatch. Averaging local means is incorrect when
    workers have different padding or response lengths.
    """
    valid = (
        isinstance(gradient_reduction, Reduction)
        and local_sum.numel() == 1
        and type(local_tokens) is int
        and 0 <= local_tokens <= (2**63 - 1) // dist.get_world_size(group)
        and torch.isfinite(local_sum.detach()).all().item()
    )
    require_everywhere(valid, group, local_sum.device, "invalid loss numerator or token count")
    count = torch.tensor(local_tokens, dtype=torch.int64, device=local_sum.device)
    dist.all_reduce(count, group=group)
    if count.item() == 0:
        raise ContractError("the global batch contains no valid loss tokens")
    factor = dist.get_world_size(group) if gradient_reduction is Reduction.MEAN else 1
    return local_sum * (factor / count)


def reduce_gradients(
    parameters: tuple[tuple[str, nn.Parameter], ...],
    group: dist.ProcessGroup,
    *,
    reduction: Reduction,
    bucket_bytes: int,
    staging_bytes: int,
) -> None:
    """Stage, reduce, validate, then replace gradients as one local commit.

    All group members must own the same parameter shards. This function must
    not be applied to gradients already reduced by FSDP/DDP. Staging bounds
    total scratch memory; bucket_bytes bounds each communication buffer.
    """
    if not parameters:
        raise ContractError("gradient synchronization requires parameters")
    device = parameters[0][1].device
    valid = (
        isinstance(reduction, Reduction)
        and type(bucket_bytes) is int
        and type(staging_bytes) is int
        and bucket_bytes > 0
        and staging_bytes > 0
        and len({name for name, _ in parameters}) == len(parameters)
        and len({id(p) for _, p in parameters}) == len(parameters)
        and all(
            p.grad is not None
            and p.grad.device == device
            and not p.grad.is_sparse
            and p.grad.is_floating_point()
            for _, p in parameters
        )
    )
    require_everywhere(
        valid, group, device, "missing, duplicate, sparse, or incompatible gradients"
    )
    agree_on(
        (
            reduction.value,
            bucket_bytes,
            [(name, list(p.grad.shape), str(p.grad.dtype)) for name, p in parameters],
        ),
        group,
        device,
    )
    total = sum(p.grad.numel() * p.grad.element_size() for _, p in parameters)
    require_everywhere(
        total <= staging_bytes
        and all(bucket_bytes >= p.grad.element_size() for _, p in parameters),
        group,
        device,
        "gradient staging/bucket memory limit exceeded",
    )
    require_everywhere(
        all(torch.isfinite(p.grad).all().item() for _, p in parameters),
        group,
        device,
        "nonfinite gradient before reduction",
    )
    candidates = [
        p.grad.detach().clone(memory_format=torch.contiguous_format) for _, p in parameters
    ]
    for candidate in candidates:
        flat = candidate.view(-1)
        elements = bucket_bytes // candidate.element_size()
        for start in range(0, flat.numel(), elements):
            chunk = flat[start : start + elements]
            dist.all_reduce(chunk, group=group)
            if reduction is Reduction.MEAN:
                chunk.div_(dist.get_world_size(group))
    require_everywhere(
        all(torch.isfinite(value).all().item() for value in candidates),
        group,
        device,
        "gradient reduction overflowed; original gradients are unchanged",
    )
    for (_, parameter), candidate in zip(parameters, candidates, strict=True):
        parameter.grad = candidate


@torch.no_grad()
def clip_gradients(
    parameters: tuple[nn.Parameter, ...],
    group: dist.ProcessGroup,
    *,
    max_norm: float,
    copies_per_parameter: int,
) -> float:
    """Global L2 norm for disjoint shards or a uniformly replicated group.

    copies_per_parameter explicitly removes duplicate parameter ownership.
    Mixed replication layouts must be reduced in separate ownership groups.
    """
    if (
        not parameters
        or not math.isfinite(max_norm)
        or max_norm <= 0
        or type(copies_per_parameter) is not int
        or copies_per_parameter <= 0
        or dist.get_world_size(group) % copies_per_parameter
    ):
        raise ContractError("invalid global gradient clipping contract")
    device = parameters[0].device
    require_everywhere(
        all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in parameters),
        group,
        device,
        "missing or nonfinite gradients before clipping",
    )
    squares = sum(
        (p.grad.detach().double().square().sum() for p in parameters),
        torch.zeros((), dtype=torch.float64, device=device),
    )
    dist.all_reduce(squares, group=group)
    norm = (squares / copies_per_parameter).sqrt()
    if not torch.isfinite(norm).item():
        raise ContractError("gradient norm overflowed")
    scale = (max_norm / norm.clamp_min(torch.finfo(norm.dtype).tiny)).clamp_max(1.0)
    for parameter in parameters:
        parameter.grad.mul_(scale.to(parameter.grad.dtype))
    return norm.item()
