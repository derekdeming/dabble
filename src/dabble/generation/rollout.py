"""Owned synchronous rollout progression; callers supply policies and environments."""

from collections.abc import Callable

from dabble.data.trajectory import ActionSample, Decision, EpisodeEnd, Trajectory
from dabble.environments import Complete, Continue, Environment
from dabble.errors import ContractError


def rollout[Observation, Action](
    environment: Environment[Observation, Action],
    sample: Callable[[Observation], ActionSample[Action]],
    *,
    max_steps: int,
) -> Trajectory[Observation, Action]:
    if type(max_steps) is not int or max_steps <= 0:
        raise ContractError("rollout needs a positive decision budget")
    observation = environment.reset()
    decisions = []
    for _ in range(max_steps):
        action = sample(observation)
        transition = environment.step(action.action)
        if not isinstance(transition, (Complete, Continue)):
            raise ContractError("environment returned an invalid transition")
        decisions.append(Decision(observation, action, transition.reward))
        if isinstance(transition, Continue):
            observation = transition.observation
        else:
            return Trajectory(tuple(decisions), EpisodeEnd.COMPLETED)
    return Trajectory(tuple(decisions), EpisodeEnd.STEP_LIMIT)
