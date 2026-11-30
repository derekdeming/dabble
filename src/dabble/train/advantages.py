"""Outcome advantages, evaluated per prompt group with fixed reward data."""

import math
from collections.abc import Sequence
from enum import Enum

import torch

from dabble.data.trajectory import EpisodeEnd, Trajectory
from dabble.errors import ContractError


class Estimator(Enum):
    REINFORCE = "reinforce"
    GROUP_CENTERED = "group_centered"
    LEAVE_ONE_OUT = "leave_one_out"
    GRPO = "grpo"


def estimate_advantages(
    rewards: torch.Tensor, estimator: Estimator, *, epsilon: float = 1e-8
) -> torch.Tensor:
    """Accept [groups, samples] rewards; return detached, equally shaped values.

    GRPO uses population standard deviation with epsilon after the square root.
    Constant groups carry exactly zero relative signal, including large rewards.
    """
    if not isinstance(estimator, Estimator):
        raise ContractError("select an explicit advantage estimator")
    minimum = 1 if estimator is Estimator.REINFORCE else 2
    if rewards.ndim != 2 or rewards.shape[0] == 0 or rewards.shape[1] < minimum:
        raise ContractError(f"expected nonempty reward groups with at least {minimum} samples")
    if (
        rewards.dtype not in (torch.float32, torch.float64)
        or not torch.isfinite(rewards).all().item()
    ):
        raise ContractError("rewards must be finite float32 or float64 values")
    if estimator is Estimator.REINFORCE:
        return rewards.detach()
    if estimator is Estimator.GRPO and (not math.isfinite(epsilon) or epsilon <= 0):
        raise ContractError("GRPO epsilon must be positive and finite")
    fixed = rewards.detach().double()
    constant = (fixed == fixed[:, :1]).all(1, keepdim=True)
    mean = (fixed / fixed.shape[1]).sum(1, keepdim=True)
    centered = torch.where(constant, 0.0, fixed - mean)
    if estimator is Estimator.LEAVE_ONE_OUT:
        centered = centered * (fixed.shape[1] / (fixed.shape[1] - 1))
    elif estimator is Estimator.GRPO:
        variance = (centered.square() / fixed.shape[1]).sum(1, keepdim=True)
        if not torch.isfinite(variance).all().item():
            raise ContractError("reward variance overflowed")
        centered = centered / (variance.sqrt() + epsilon)
    result = centered.to(rewards.dtype)
    if not torch.isfinite(result).all().item():
        raise ContractError("advantage estimation overflowed")
    return result


def group_advantages(
    trajectories: Sequence[Trajectory],
    *,
    expected_version: int,
    estimator: Estimator,
    device: torch.device,
) -> torch.Tensor:
    if not trajectories:
        raise ContractError("empty trajectory group")
    observation = trajectories[0].decisions[0].observation
    for trajectory in trajectories:
        if trajectory.decisions[0].observation != observation:
            raise ContractError("group contains different initial tasks")
        if trajectory.end is not EpisodeEnd.COMPLETED:
            raise ContractError("synchronous groups require completed trajectories")
        if any(
            decision.sample.policy_version != expected_version for decision in trajectory.decisions
        ):
            raise ContractError("group contains a stale or mixed policy version")
    rewards = torch.tensor(
        [[sum(d.reward for d in trajectory.decisions) for trajectory in trajectories]],
        dtype=torch.float64,
        device=device,
    )
    return estimate_advantages(rewards, estimator).squeeze(0)
