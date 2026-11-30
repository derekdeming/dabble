"""Operator-level update lifecycle tests; model fidelity is tested on published weights."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from dabble.data import TokenBatch
from dabble.errors import ContractError, UpdateError
from dabble.train import ClipRange, Trainer, TrainingBatch, clipped_surrogate


class TokenProjection(nn.Module):
    def __init__(self, unused=False):
        super().__init__()
        self.weight = nn.Parameter(torch.arange(16, dtype=torch.float32).reshape(4, 4) / 20)
        if unused:
            self.unused = nn.Parameter(torch.ones(1))
        self.eval()

    def forward(self, ids, *, use_cache):
        return SimpleNamespace(logits=self.weight[ids])


def batch_for(model):
    tokens = TokenBatch.from_sequences(
        [[0, 1, 2], [1, 2]], [1, 1], vocabulary_size=4, device=torch.device("cpu")
    )
    behavior = tokens.log_probabilities(
        model(tokens.input_ids, use_cache=False).logits, 1.0
    ).detach()
    return TrainingBatch(tokens, behavior, torch.tensor([1.0, -1.0]), 0)


def objective(current, behavior, advantage):
    return clipped_surrogate(current, behavior, advantage, ClipRange(0.2))


def test_stale_samples_and_missing_gradients_do_not_update_parameters():
    model = TokenProjection(unused=True)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    trainer = Trainer(model, torch.optim.SGD(model.parameters(), lr=0.1), temperature=1.0)
    batch = batch_for(model)
    with pytest.raises(ContractError, match="gradient"):
        trainer.update(batch, objective, microbatch_size=1)
    for parameter, expected in zip(model.parameters(), before, strict=True):
        torch.testing.assert_close(parameter, expected)
        assert parameter.grad is None
    assert trainer.policy_version == 0
    stale = TrainingBatch(batch.tokens, batch.behavior_log_probabilities, batch.advantages, 1)
    with pytest.raises(ContractError, match="policy version"):
        trainer.update(stale, objective, microbatch_size=1)


def test_partial_optimizer_failure_poisons_trainer_without_publishing_version():
    class BrokenOptimizer(torch.optim.SGD):
        @torch.no_grad()
        def step(self, closure=None):
            self.param_groups[0]["params"][0].add_(1)
            raise OSError("failure during mutation")

    model = TokenProjection()
    trainer = Trainer(model, BrokenOptimizer(model.parameters(), lr=0.1), temperature=1.0)
    batch = batch_for(model)
    with pytest.raises(UpdateError, match="discard"):
        trainer.update(batch, objective, microbatch_size=2)
    assert trainer.policy_version == 0
    with pytest.raises(UpdateError, match="cannot be reused"):
        trainer.update(batch, objective, microbatch_size=2)


def test_custom_objective_and_uneven_microbatches_match_full_batch():
    full, split = TokenProjection(), TokenProjection()

    def custom(current, behavior, advantage):
        return -current * advantage.detach()

    for model, size in ((full, 2), (split, 1)):
        trainer = Trainer(model, torch.optim.SGD(model.parameters(), lr=0.1), temperature=1.0)
        result = trainer.update(batch_for(model), custom, microbatch_size=size)
        assert result.policy_version == 1
    torch.testing.assert_close(full.weight, split.weight)
