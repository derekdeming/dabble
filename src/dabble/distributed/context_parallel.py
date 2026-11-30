"""Sequence/head exchange using differentiable public collectives and SDPA."""

import math

import torch
import torch.distributed as dist
from torch.distributed.nn.functional import all_to_all_single
from torch.nn.functional import scaled_dot_product_attention

from dabble.errors import ContractError

from .runtime import agree_on, require_everywhere


def _exchange_sequence_heads(
    value: torch.Tensor, group: dist.ProcessGroup, *, gather_sequence: bool
) -> torch.Tensor:
    """Exchange [batch, heads, sequence, width] between head and sequence shards.

    This is an all-to-all permutation, not a replication of the full activation.
    PyTorch owns the inverse collective in backward, including zero gradients.
    """
    size = dist.get_world_size(group)
    batch, heads, length, width = value.shape
    split_axis = 1 if gather_sequence else 2
    extent = heads if gather_sequence else length
    if extent % size:
        raise ContractError("the exchanged dimension must divide by the context group size")
    packed = torch.stack(value.chunk(size, dim=split_axis), dim=0).contiguous()
    received = all_to_all_single(torch.empty_like(packed), packed, group=group)
    if gather_sequence:
        return received.permute(1, 2, 0, 3, 4).reshape(batch, heads // size, length * size, width)
    return received.permute(1, 0, 2, 3, 4).reshape(batch, heads * size, length // size, width)


def attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    causal: bool,
    scale: float | None = None,
    document_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Context-parallel causal attention with contiguous, equal sequence shards.

    Q/K/V use [batch, heads, local_sequence, head_width]. Grouped-query heads
    expand explicitly before exchange. Optional global document IDs isolate
    packed documents; -1 denotes padding and padded queries return zeros.
    """
    size = dist.get_world_size(group)
    valid = (
        query.ndim == key.ndim == value.ndim == 4
        and type(causal) is bool
        and (scale is None or math.isfinite(scale))
    )
    if valid:
        valid = (
            key.shape == value.shape
            and query.shape[0] == key.shape[0]
            and query.shape[2:] == key.shape[2:]
            and key.shape[1] > 0
            and query.shape[1] % key.shape[1] == 0
            and query.shape[1] % size == 0
            and query.dtype == key.dtype == value.dtype
            and query.device == key.device == value.device
            and query.is_floating_point()
            and all(torch.isfinite(item).all().item() for item in (query, key, value))
        )
    require_everywhere(
        valid, group, query.device, "invalid context-attention shape, dtype, or head divisibility"
    )
    agree_on(
        (
            list(query.shape),
            list(key.shape),
            str(query.dtype),
            causal,
            scale,
            None if document_ids is None else list(document_ids.shape),
        ),
        group,
        query.device,
    )
    repeats = query.shape[1] // key.shape[1]
    key = key.repeat_interleave(repeats, dim=1)
    value = value.repeat_interleave(repeats, dim=1)
    q, k, v = (
        _exchange_sequence_heads(item, group, gather_sequence=True) for item in (query, key, value)
    )
    mask = None
    if document_ids is not None:
        expected = (q.shape[0], q.shape[2])
        require_everywhere(
            tuple(document_ids.shape) == expected
            and document_ids.dtype == torch.int64
            and document_ids.device == q.device
            and (document_ids >= -1).all().item(),
            group,
            q.device,
            "invalid packed document IDs",
        )
        shared_ids = document_ids.clone()
        dist.broadcast(shared_ids, src=dist.get_global_rank(group, 0), group=group)
        require_everywhere(
            torch.equal(shared_ids, document_ids),
            group,
            q.device,
            "context ranks disagree on packed documents",
        )
        mask = document_ids[:, None, :, None] == document_ids[:, None, None, :]
        mask &= (document_ids[:, None, :, None] >= 0) & (document_ids[:, None, None, :] >= 0)
        if causal:
            mask &= torch.ones((q.shape[2], q.shape[2]), device=q.device, dtype=torch.bool).tril()
    output = scaled_dot_product_attention(
        q, k, v, attn_mask=mask, is_causal=causal and mask is None, scale=scale
    )
    return _exchange_sequence_heads(output, group, gather_sequence=False)


def sequence_shard(
    value: torch.Tensor, group: dist.ProcessGroup, *, dimension: int
) -> torch.Tensor:
    """Slice tokens, masks, and absolute positions with identical ownership."""
    size = dist.get_world_size(group)
    if value.shape[dimension] % size:
        raise ContractError("sequence length must be divisible by context parallelism")
    return value.chunk(size, dim=dimension)[dist.get_rank(group)].contiguous()
