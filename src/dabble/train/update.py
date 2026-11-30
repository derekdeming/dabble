"""Visible accumulation and optimizer ownership for local RL training."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from dabble.data import TokenBatch
from dabble.errors import ContractError, UpdateError
from dabble.models import score_tokens

Objective = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class TrainingBatch:
    tokens: TokenBatch
    behavior_log_probabilities: torch.Tensor
    advantages: torch.Tensor
    policy_version: int

    def __post_init__(self) -> None:
        behavior, advantage = self.behavior_log_probabilities, self.advantages
        if (
            type(self.policy_version) is not int
            or self.policy_version < 0
            or behavior.shape != self.tokens.response_mask.shape
            or advantage.shape != (self.tokens.input_ids.shape[0],)
            or behavior.dtype not in (torch.float32, torch.float64)
            or advantage.dtype != behavior.dtype
            or behavior.device != self.tokens.input_ids.device
            or advantage.device != behavior.device
            or not torch.isfinite(behavior).all().item()
            or (behavior > 0).any().item()
            or not torch.isfinite(advantage).all().item()
        ):
            raise ContractError(
                "invalid training batch, fixed probabilities, advantages, or policy version"
            )


@dataclass(frozen=True)
class UpdateResult:
    policy_version: int
    loss: float
    responses: int


def validate_gradients(parameters: Sequence[nn.Parameter]) -> None:
    if not parameters:
        raise ContractError("no trainable parameters")
    for parameter in parameters:
        gradient = parameter.grad
        if (
            gradient is None
            or gradient.shape != parameter.shape
            or gradient.dtype != parameter.dtype
            or gradient.device != parameter.device
            or gradient.is_sparse
            or not torch.isfinite(gradient).all().item()
        ):
            raise ContractError("missing, incompatible, sparse, or nonfinite parameter gradient")


class Trainer:
    """One model and optimizer; an ordinary caller-owned loop supplies each batch.

    This local update does not implicitly wrap DDP/FSDP or retry an optimizer.
    Distributed schedules call the same objectives with their own reduction
    ownership. A failed optimizer poisons this trainer until explicit recovery.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        temperature: float,
        policy_version: int = 0,
    ):
        if (
            not math.isfinite(temperature)
            or temperature <= 0
            or type(policy_version) is not int
            or policy_version < 0
        ):
            raise ContractError("invalid policy version or temperature")
        parameters = tuple(p for p in model.parameters() if p.requires_grad)
        owned = [p for group in optimizer.param_groups for p in group["params"]]
        if (
            not parameters
            or len(owned) != len(parameters)
            or {id(p) for p in owned} != {id(p) for p in parameters}
        ):
            raise ContractError("optimizer must own every trainable parameter exactly once")
        self.model = model
        self.optimizer = optimizer
        self.temperature = temperature
        self._policy_version = policy_version
        self.parameters = parameters
        self._usable = True

    @property
    def policy_version(self) -> int:
        return self._policy_version

    def update(
        self, batch: TrainingBatch, objective: Objective, *, microbatch_size: int
    ) -> UpdateResult:
        if not self._usable:
            raise UpdateError("trainer has an uncertain optimizer outcome and cannot be reused")
        if batch.policy_version != self.policy_version:
            raise ContractError("batch was sampled from a different policy version")
        if type(microbatch_size) is not int or microbatch_size <= 0 or self.model.training:
            raise ContractError("need positive microbatch size and dropout disabled")
        rows = batch.tokens.input_ids.shape[0]
        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        try:
            for start in range(0, rows, microbatch_size):
                end = min(start + microbatch_size, rows)
                tokens = batch.tokens.select(start, end)
                current = score_tokens(self.model, tokens, temperature=self.temperature)
                behavior = batch.behavior_log_probabilities[start:end].detach()
                advantage = batch.advantages[start:end, None].detach().expand_as(current)
                loss = tokens.mean_response_loss(objective(current, behavior, advantage)) * (
                    (end - start) / rows
                )
                loss.backward()
                total_loss += loss.detach().item()
            validate_gradients(self.parameters)
        except BaseException:
            self.optimizer.zero_grad(set_to_none=True)
            raise
        # No rollback is promised for a native optimizer that fails during mutation.
        self._usable = False
        try:
            self.optimizer.step()
            if any(not torch.isfinite(p).all().item() for p in self.parameters):
                raise UpdateError("optimizer produced nonfinite model parameters")
        except Exception as error:
            raise UpdateError(
                "optimizer failed; discard or explicitly recover this model and optimizer"
            ) from error
        self._policy_version += 1
        self._usable = True
        return UpdateResult(self.policy_version, total_loss, rows)
