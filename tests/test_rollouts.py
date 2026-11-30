import pytest
import torch

from dabble.data.trajectory import ActionSample, Decision, EpisodeEnd, Trajectory
from dabble.environments import Complete, Continue
from dabble.errors import ContractError
from dabble.generation.rollout import rollout
from dabble.train import Estimator
from dabble.train.advantages import group_advantages


class CountingEnvironment:
    def __init__(self, terminal):
        self.terminal = terminal

    def reset(self):
        self.count = 0
        return self.count

    def step(self, action):
        self.count += 1
        if self.count == self.terminal:
            return Complete(float(action == self.count))
        return Continue(0.0, self.count)


def test_completion_at_budget_and_group_provenance():
    def policy(observation):
        return ActionSample(observation + 1, -0.5, 7)

    completed = rollout(CountingEnvironment(2), policy, max_steps=2)
    truncated = rollout(CountingEnvironment(3), policy, max_steps=2)
    assert completed.end is EpisodeEnd.COMPLETED
    assert truncated.end is EpisodeEnd.STEP_LIMIT
    assert sum(d.reward for d in completed.decisions) == 1.0

    def advantages(other):
        return group_advantages(
            [completed, other],
            expected_version=7,
            estimator=Estimator.LEAVE_ONE_OUT,
            device=torch.device("cpu"),
        )

    assert torch.equal(advantages(completed), torch.zeros(2, dtype=torch.float64))
    stale = Trajectory(
        (completed.decisions[0], Decision(1, ActionSample(2, -0.5, 6), 1.0)), EpisodeEnd.COMPLETED
    )
    for invalid in (
        truncated,
        stale,
        Trajectory((Decision(4, policy(4), 1.0),), EpisodeEnd.COMPLETED),
    ):
        with pytest.raises(ContractError):
            advantages(invalid)


def test_environment_failure_is_not_a_reward():
    class Broken(CountingEnvironment):
        def step(self, action):
            raise OSError("verifier unavailable")

    with pytest.raises(OSError, match="verifier unavailable"):
        rollout(Broken(1), lambda value: ActionSample(0, -1, 0), max_steps=1)
