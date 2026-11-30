"""Independent scalar calculations check the production tensor learning rules."""

import itertools
import math

import pytest
import torch

from dabble.data import TokenBatch, token_log_probabilities
from dabble.errors import ContractError
from dabble.train import ClipRange, Estimator, clipped_surrogate, estimate_advantages


def test_exact_expected_policy_gradient():
    probabilities = torch.tensor([0.15, 0.35, 0.50], dtype=torch.float64)
    rewards = torch.tensor([0.0, 0.25, 1.0], dtype=torch.float64)
    exact = probabilities * (rewards - (probabilities * rewards).sum())
    for estimator, factor in (
        (Estimator.REINFORCE, 1.0),
        (Estimator.LEAVE_ONE_OUT, 1.0),
        (Estimator.GROUP_CENTERED, 2 / 3),
    ):
        expected = torch.zeros(3, dtype=torch.float64)
        for actions in itertools.product(range(3), repeat=3):
            ids = torch.tensor(actions)
            logits = probabilities.log().requires_grad_()
            log_probs = logits.log_softmax(0)[ids]
            advantages = estimate_advantages(rewards[ids].unsqueeze(0), estimator).squeeze(0)
            loss = clipped_surrogate(
                log_probs, log_probs.detach(), advantages, ClipRange(0.2)
            ).mean()
            (gradient,) = torch.autograd.grad(loss, logits)
            expected -= probabilities[ids].prod() * gradient
        torch.testing.assert_close(expected, exact * factor, atol=1e-12, rtol=1e-12)


def test_clipping_gradients_and_constant_data():
    current = torch.tensor([-2.0, -1.0, -2.0, -1.0], dtype=torch.float64, requires_grad=True)
    behavior = torch.tensor([-1.0, -2.0, -1.0, -2.0], dtype=torch.float64, requires_grad=True)
    advantage = torch.tensor([2.0, 2.0, -2.0, -2.0], dtype=torch.float64, requires_grad=True)
    loss = clipped_surrogate(current, behavior, advantage, ClipRange(0.2))
    loss.sum().backward()
    expected = [-2 * math.exp(-1), 0, 0, 2 * math.exp(1)]
    torch.testing.assert_close(current.grad, torch.tensor(expected, dtype=torch.float64))
    assert behavior.grad is None and advantage.grad is None
    for index in range(4):

        def scalar(value, index=index):
            ratio = math.exp(value - behavior[index].item())
            a = advantage[index].item()
            return -min(ratio * a, min(max(ratio, 0.8), 1.2) * a)

        difference = (
            scalar(current[index].item() + 1e-6) - scalar(current[index].item() - 1e-6)
        ) / 2e-6
        assert current.grad[index].item() == pytest.approx(difference, abs=1e-8)


def test_group_estimators_and_numerical_rejection():
    values = torch.tensor(
        [[0.0, 1.0, 2.0], [1e100, 1e100, 1e100]], dtype=torch.float64, requires_grad=True
    )
    result = estimate_advantages(values, Estimator.GRPO, epsilon=1e-8)
    torch.testing.assert_close(
        result[0], torch.tensor([-1, 0, 1], dtype=torch.float64) / (math.sqrt(2 / 3) + 1e-8)
    )
    assert torch.equal(result[1], torch.zeros(3, dtype=torch.float64))
    assert not result.requires_grad
    with pytest.raises(ContractError):
        estimate_advantages(torch.tensor([[float("nan"), 1.0]]), Estimator.GRPO)
    with pytest.raises(ContractError):
        estimate_advantages(torch.tensor([[-1e300, 1e300]], dtype=torch.float64), Estimator.GRPO)
    with pytest.raises(ContractError):
        estimate_advantages(torch.ones(1, 1), Estimator.LEAVE_ONE_OUT)
    with pytest.raises(ContractError):
        clipped_surrogate(
            torch.tensor([-1.0]), torch.tensor([-1000.0]), torch.ones(1), ClipRange(0.2)
        )


def test_response_masks_normalize_once_and_preserve_tokens():
    batch = TokenBatch.from_sequences(
        [[1, 2, 3, 4], [2, 3, 1]], [2, 2], vocabulary_size=5, device=torch.device("cpu")
    )
    loss = torch.tensor([[1000.0, 2.0, 4.0], [1000.0, 8.0, 1000.0]], requires_grad=True)
    reduced = batch.mean_response_loss(loss)
    assert reduced.item() == 5.5
    reduced.backward()
    torch.testing.assert_close(loss.grad, torch.tensor([[0.0, 0.25, 0.25], [0.0, 0.5, 0.0]]))
    logits = torch.arange(40, dtype=torch.float64).reshape(2, 4, 5)
    actual = batch.log_probabilities(logits, 0.7)
    expected = torch.stack(
        [
            (logits[row, :-1] / 0.7).log_softmax(-1)[torch.arange(3), batch.input_ids[row, 1:]]
            for row in range(2)
        ]
    )
    torch.testing.assert_close(actual, expected)
    with pytest.raises(ContractError):
        TokenBatch.from_sequences([[1, 5]], [1], vocabulary_size=5, device=torch.device("cpu"))
    with pytest.raises(ContractError):
        token_log_probabilities(torch.tensor([1.0, 2.0]), 0.0)
