"""One owner for rank arithmetic and layer partitions."""

import math
from dataclasses import dataclass, fields

from dabble.errors import ContractError


@dataclass(frozen=True)
class Parallelism:
    replicas: int = 1
    shards: int = 1
    context: int = 1
    tensor: int = 1
    pipeline: int = 1
    experts: int = 1
    expert_tensor: int = 1

    def __post_init__(self) -> None:
        if any(
            type(getattr(self, field.name)) is not int or getattr(self, field.name) <= 0
            for field in fields(self)
        ):
            raise ContractError("all parallelism degrees must be positive integers")
        if self.workers % (self.pipeline * self.experts * self.expert_tensor):
            raise ContractError("dense and expert layouts must use the same worker allocation")

    @property
    def dense_shape(self) -> tuple[int, ...]:
        return self.pipeline, self.replicas, self.shards, self.context, self.tensor

    @property
    def workers(self) -> int:
        return math.prod(self.dense_shape)

    @property
    def data_parallel_size(self) -> int:
        return self.replicas * self.shards

    @property
    def expert_shape(self) -> tuple[int, ...]:
        replicas = self.workers // (self.pipeline * self.experts * self.expert_tensor)
        return self.pipeline, replicas, self.experts, self.expert_tensor

    @property
    def state_shape(self) -> tuple[int, ...]:
        return self.pipeline, self.replicas, self.shards * self.context, self.tensor


@dataclass(frozen=True)
class LayerPartition:
    counts: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.counts or any(type(count) is not int or count <= 0 for count in self.counts):
            raise ContractError("pipeline stages must own nonempty layer partitions")

    @classmethod
    def balanced(cls, layers: int, stages: int) -> "LayerPartition":
        if type(layers) is not int or type(stages) is not int or not 0 < stages <= layers:
            raise ContractError("cannot partition layers into the requested nonempty stages")
        return cls(
            tuple(layers // stages + int(stage < layers % stages) for stage in range(stages))
        )

    def layers(self, stage: int) -> range:
        if type(stage) is not int or not 0 <= stage < len(self.counts):
            raise ContractError("pipeline stage is outside its partition")
        start = sum(self.counts[:stage])
        return range(start, start + self.counts[stage])
