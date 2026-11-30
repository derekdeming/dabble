"""Policy provenance and episode outcomes, without a tensor dependency."""

import math
from dataclasses import dataclass
from enum import Enum

from dabble.errors import ContractError


@dataclass(frozen=True)
class ActionSample[Action]:
    action: Action
    log_probability: float
    policy_version: int

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.log_probability)
            or self.log_probability > 0
            or type(self.policy_version) is not int
            or self.policy_version < 0
        ):
            raise ContractError("invalid behavior probability or policy version")


class EpisodeEnd(Enum):
    COMPLETED = "completed"
    STEP_LIMIT = "step_limit"


@dataclass(frozen=True)
class Decision[Observation, Action]:
    observation: Observation
    sample: ActionSample[Action]
    reward: float


@dataclass(frozen=True)
class Trajectory[Observation, Action]:
    decisions: tuple[Decision[Observation, Action], ...]
    end: EpisodeEnd

    def __post_init__(self) -> None:
        if not self.decisions or not isinstance(self.end, EpisodeEnd):
            raise ContractError("a trajectory needs decisions and an explicit end reason")
        if any(not math.isfinite(decision.reward) for decision in self.decisions):
            raise ContractError("trajectory rewards must be finite")
