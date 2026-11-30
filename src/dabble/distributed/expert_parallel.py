"""Dropless expert dispatch with explicit capacity and differentiable exchange."""

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.nn.functional import all_to_all_single

from dabble.errors import ContractError

from .runtime import agree_on, require_everywhere


@dataclass(frozen=True)
class Routes:
    experts: torch.Tensor
    weights: torch.Tensor


def route_tokens(
    logits: torch.Tensor, top_k: int, *, normalize: bool, selection_bias: torch.Tensor | None = None
) -> Routes:
    """Select experts; a balancing bias affects selection, never router weights."""
    if logits.ndim != 2 or not logits.is_floating_point() or not 1 <= top_k <= logits.shape[1]:
        raise ContractError("router requires [tokens, experts] logits and a valid top-k")
    if not torch.isfinite(logits).all().item():
        raise ContractError("router logits must be finite")
    probabilities = (logits.double() if logits.dtype == torch.float64 else logits.float()).softmax(
        -1
    )
    scores = probabilities
    if selection_bias is not None:
        if (
            selection_bias.shape != (logits.shape[1],)
            or selection_bias.device != logits.device
            or not torch.isfinite(selection_bias).all().item()
        ):
            raise ContractError("invalid expert selection bias")
        scores = scores + selection_bias.detach()
    # Stable ordering resolves ties by expert index, independently of devices.
    indices = scores.argsort(dim=-1, descending=True, stable=True)[:, :top_k]
    weights = probabilities.gather(1, indices)
    if normalize:
        denominator = weights.sum(-1, keepdim=True)
        if (denominator <= 0).any().item():
            raise ContractError("selected router weights have zero total probability")
        weights = weights / denominator
    return Routes(indices, weights)


class ExpertParallel(nn.Module):
    """Own a contiguous set of existing expert modules on each expert rank.

    The caller owns the router and any shared experts. ETP can shard each local
    expert using a separate tensor mesh. No token is dropped on overflow.
    """

    def __init__(
        self,
        experts: list[nn.Module],
        group: dist.ProcessGroup,
        *,
        total_experts: int,
        max_dispatch_tokens: int,
        max_receive_tokens: int,
    ):
        super().__init__()
        size = dist.get_world_size(group)
        if total_experts <= 0 or total_experts % size or len(experts) != total_experts // size:
            raise ContractError("expert ownership must divide evenly across the group")
        if min(max_dispatch_tokens, max_receive_tokens) <= 0:
            raise ContractError("expert token capacities must be positive")
        self.experts = nn.ModuleList(experts)
        self.group = group
        self.total_experts = total_experts
        self.max_dispatch_tokens = max_dispatch_tokens
        self.max_receive_tokens = max_receive_tokens

    def forward(self, hidden: torch.Tensor, routes: Routes) -> torch.Tensor:
        indices, weights = routes.experts, routes.weights
        size = dist.get_world_size(self.group)
        valid = (
            hidden.ndim == 2
            and indices.ndim == weights.ndim == 2
            and indices.shape == weights.shape
            and indices.shape[0] == hidden.shape[0]
            and indices.dtype == torch.int64
            and indices.device == weights.device == hidden.device
            and indices.numel() <= self.max_dispatch_tokens
            and indices.shape[1] > 0
            and hidden.is_floating_point()
            and weights.is_floating_point()
            and torch.isfinite(hidden).all().item()
            and torch.isfinite(weights).all().item()
            and (weights >= 0).all().item()
            and ((indices >= 0) & (indices < self.total_experts)).all().item()
            and (indices.sort(-1).values.diff(dim=-1) != 0).all().item()
        )
        require_everywhere(
            valid, self.group, hidden.device, "invalid expert routes or dispatch capacity exceeded"
        )
        agree_on(
            (hidden.shape[1], str(hidden.dtype), self.total_experts), self.group, hidden.device
        )
        local_count = len(self.experts)
        flattened = indices.flatten()
        owners = flattened // local_count
        order = owners.argsort(stable=True)
        send_counts = torch.bincount(owners, minlength=size).to(torch.int64)
        receive_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(receive_counts, send_counts, group=self.group)
        sends, receives = send_counts.tolist(), receive_counts.tolist()
        require_everywhere(
            sum(receives) <= self.max_receive_tokens,
            self.group,
            hidden.device,
            "expert receive capacity exceeded; no token payload was sent",
        )
        token_rows = torch.arange(hidden.shape[0], device=hidden.device).repeat_interleave(
            indices.shape[1]
        )
        outgoing = hidden.index_select(0, token_rows[order]).contiguous()
        incoming = all_to_all_single(
            hidden.new_empty((sum(receives), hidden.shape[1])),
            outgoing,
            receives,
            sends,
            self.group,
        )
        incoming_ids = torch.empty(sum(receives), dtype=torch.int64, device=hidden.device)
        dist.all_to_all_single(
            incoming_ids,
            (flattened[order] % local_count).contiguous(),
            receives,
            sends,
            group=self.group,
        )
        computed = incoming * 0.0  # Keep collective backward participation on empty ranks.
        for number, expert in enumerate(self.experts):
            rows = (incoming_ids == number).nonzero(as_tuple=True)[0]
            output = expert(incoming.index_select(0, rows))
            if output.shape != (rows.numel(), hidden.shape[1]):
                raise ContractError("expert must preserve token count and hidden width")
            computed = computed.index_copy(0, rows, output)
        returned = all_to_all_single(
            torch.empty_like(outgoing), computed.contiguous(), sends, receives, self.group
        )
        restored = torch.empty_like(returned).index_copy(0, order, returned)
        return (
            restored.reshape(hidden.shape[0], indices.shape[1], hidden.shape[1])
            * weights.to(hidden.dtype).unsqueeze(-1)
        ).sum(1)


@torch.no_grad()
def update_selection_bias(
    bias: torch.Tensor, routes: Routes, group: dist.ProcessGroup, *, rate: float
) -> torch.Tensor:
    """Return a staged balancing-bias update from globally counted assignments."""
    if bias.ndim != 1 or not math.isfinite(rate) or rate <= 0:
        raise ContractError("invalid balancing bias or update rate")
    valid = (
        torch.isfinite(bias).all().item()
        and routes.experts.dtype == torch.int64
        and routes.experts.device == bias.device
        and ((routes.experts >= 0) & (routes.experts < bias.numel())).all().item()
    )
    require_everywhere(valid, group, bias.device, "invalid balancing routes")
    agree_on((bias.numel(), rate), group, bias.device)
    counts = torch.bincount(routes.experts.flatten(), minlength=bias.numel()).to(torch.float64)
    dist.all_reduce(counts, group=group)
    candidate = bias + rate * (counts.mean() - counts).sign().to(bias.dtype)
    candidate = candidate - candidate.mean()
    require_everywhere(
        torch.isfinite(candidate).all().item(), group, bias.device, "balancing bias overflowed"
    )
    return candidate
