"""Synchronous local environment contracts. Remote tools need their own deadlines."""

import math
from dataclasses import dataclass
from typing import Protocol

from dabble.errors import ContractError


@dataclass(frozen=True)
class Transition:
    reward: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.reward):
            raise ContractError("environment rewards must be finite")


@dataclass(frozen=True)
class Complete(Transition):
    pass


@dataclass(frozen=True)
class Continue[Observation](Transition):
    observation: Observation


class Environment[Observation, Action](Protocol):
    def reset(self) -> Observation: ...

    def step(self, action: Action) -> Continue[Observation] | Complete: ...
