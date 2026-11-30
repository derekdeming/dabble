"""FSDP2 policies; optimizer creation must follow sharding."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
    OffloadPolicy,
    fully_shard,
)

from dabble.errors import ContractError


@dataclass(frozen=True)
class Precision:
    compute: torch.dtype
    reduction: torch.dtype
    output: torch.dtype


def shard_model(
    model: nn.Module,
    blocks: tuple[nn.Module, ...],
    mesh: DeviceMesh,
    *,
    precision: Precision,
    reshard_after_forward: bool,
    offload_to_cpu: bool,
) -> nn.Module:
    """Shard leaf blocks then the root, using only the public FSDP2 API.

    A 2D mesh is [replica, state_shard], with context folded into state_shard.
    CPU offload includes parameters, gradients, and optimizer state.
    """
    if mesh.device_type != "cuda" or mesh.ndim not in (1, 2):
        raise ContractError("FSDP2 requires a one- or two-dimensional CUDA mesh")
    members = set(model.modules())
    if (
        not blocks
        or len(set(blocks)) != len(blocks)
        or any(block not in members or block is model for block in blocks)
    ):
        raise ContractError("FSDP blocks must be distinct children of the model")
    if any(
        other in set(block.modules()) for block in blocks for other in blocks if other is not block
    ):
        raise ContractError("FSDP block ownership must not overlap")
    allowed = (torch.float32, torch.bfloat16, torch.float16)
    if any(
        dtype not in allowed for dtype in (precision.compute, precision.reduction, precision.output)
    ):
        raise ContractError("unsupported FSDP precision")
    policy = MixedPrecisionPolicy(
        param_dtype=precision.compute,
        reduce_dtype=precision.reduction,
        output_dtype=precision.output,
    )
    offload = CPUOffloadPolicy() if offload_to_cpu else OffloadPolicy()
    for block in (*blocks, model):
        fully_shard(
            block,
            mesh=mesh,
            mp_policy=policy,
            offload_policy=offload,
            reshard_after_forward=reshard_after_forward,
        )
    return model
