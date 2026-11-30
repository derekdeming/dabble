"""Process groups under torchrun; no second launcher or cross-language protocol."""

import hashlib
import json
import logging
import math
import os
import signal
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.elastic.timer import FileTimerClient, expires

from dabble.errors import ContractError

from .layout import Parallelism


def agree_on(value: object, group: dist.ProcessGroup, device: torch.device) -> None:
    """Compare fixed-size digests without pickle/object collectives."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    digest = torch.tensor(list(hashlib.sha256(encoded).digest()), dtype=torch.uint8, device=device)
    received = [torch.empty_like(digest) for _ in range(dist.get_world_size(group))]
    dist.all_gather(received, digest, group=group)
    if any(not torch.equal(digest, item) for item in received):
        raise ContractError("workers disagree on their execution contract")


def require_everywhere(
    valid: bool, group: dist.ProcessGroup, device: torch.device, message: str
) -> None:
    flag = torch.tensor(int(valid), dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    if flag.item() == 0:
        raise ContractError(message)


@dataclass(frozen=True)
class Limits:
    collective_seconds: float
    job_seconds: float

    def __post_init__(self) -> None:
        if any(
            not math.isfinite(value) or value <= 0
            for value in (self.collective_seconds, self.job_seconds)
        ):
            raise ContractError("collective and job deadlines must be positive and finite")


class Runtime:
    """Own groups for one fixed allocation, with no automatic worker restart.

    Launch with TORCHELASTIC_ENABLE_FILE_TIMER=1 and torchrun --max-restarts=0.
    The elastic watchdog enforces the job deadline, including blocked native
    calls. Every group receives a collective timeout. Torchrun owns signals,
    sibling termination, and worker reaping; this library spawns no workers.
    """

    def __init__(self, layout: Parallelism, *, device: str, limits: Limits, run_id: str):
        if device not in ("cpu", "cuda") or not run_id or len(run_id) > 128:
            raise ContractError("select a CPU/CUDA backend and a bounded run identifier")
        self.layout, self.limits, self.run_id = layout, limits, run_id
        self.rank = int(os.environ["RANK"])
        self.local_rank = int(os.environ["LOCAL_RANK"])
        if int(os.environ["WORLD_SIZE"]) != layout.workers or not 0 <= self.rank < layout.workers:
            raise ContractError("torchrun allocation does not match parallelism dimensions")
        if int(os.environ["TORCHELASTIC_MAX_RESTARTS"]) != 0:
            raise ContractError("automatic restarts require an optimizer recovery protocol")
        if "TORCHELASTIC_TIMER_FILE" not in os.environ:
            raise ContractError("enable TORCHELASTIC_ENABLE_FILE_TIMER=1 for the job deadline")
        if device == "cuda":
            if (
                not torch.cuda.is_available()
                or not 0 <= self.local_rank < torch.cuda.device_count()
            ):
                raise ContractError("the requested CUDA device is unavailable")
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device("cuda", self.local_rank)
        else:
            self.device = torch.device("cpu")
        self.timeout = timedelta(seconds=limits.collective_seconds)
        self._groups: dict[tuple[int, ...], dist.ProcessGroup] = {}
        self._lifetime = ExitStack()
        self._owned = False

    def __enter__(self) -> "Runtime":
        if dist.is_initialized():
            raise ContractError("an existing process group is active")
        self._lifetime.enter_context(
            expires(
                after=self.limits.job_seconds,
                scope=self.run_id,
                # The file watchdog also signals its agent. SIGTERM lets
                # torchrun terminate/reap every sibling, including workers
                # whose own timer has not expired yet.
                client=FileTimerClient(
                    os.environ["TORCHELASTIC_TIMER_FILE"], signal=signal.SIGTERM
                ),
            )
        )
        try:
            backend = "nccl" if self.device.type == "cuda" else "gloo"
            dist.init_process_group(backend=backend, timeout=self.timeout)
            self._owned = True
            agree_on(
                (asdict(self.layout), asdict(self.limits), self.run_id, torch.__version__),
                dist.group.WORLD,
                self.device,
            )
            self.dense = self._mesh(
                self.layout.dense_shape, ("pipeline", "replica", "shard", "context", "tensor")
            )
            self.expert = self._mesh(
                self.layout.expert_shape, ("pipeline", "expert_replica", "expert", "expert_tensor")
            )
            self.state = self._mesh(
                self.layout.state_shape, ("pipeline", "replica", "state_shard", "tensor")
            )
            self.pipeline_endpoints = None
            if self.layout.pipeline > 1:
                ranks = torch.arange(self.layout.workers).reshape(self.layout.dense_shape)
                for row in ranks.movedim(0, -1).reshape(-1, self.layout.pipeline).tolist():
                    endpoints = (row[0], row[-1])
                    group = self._group(endpoints)
                    if self.rank in endpoints:
                        self.pipeline_endpoints = group
        except BaseException:
            self.__exit__(None, None, None)
            raise
        logging.getLogger(__name__).info(
            "run=%s rank=%d initialized %s", self.run_id, self.rank, backend
        )
        return self

    def _group(self, ranks: tuple[int, ...]) -> dist.ProcessGroup:
        if ranks not in self._groups:
            self._groups[ranks] = dist.new_group(list(ranks), timeout=self.timeout)
        return self._groups[ranks]

    def _mesh(self, shape: tuple[int, ...], names: tuple[str, ...]) -> DeviceMesh:
        ranks = torch.arange(self.layout.workers, dtype=torch.int64).reshape(shape)
        own_groups = []
        for axis, size in enumerate(shape):
            for row in ranks.movedim(axis, -1).reshape(-1, size).tolist():
                group = self._group(tuple(row))
                if self.rank in row:
                    own_groups.append(group)
        return DeviceMesh.from_group(own_groups, self.device.type, mesh=ranks, mesh_dim_names=names)

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            if self._owned:
                # Keep the watchdog armed during teardown; do not barrier on failure.
                dist.destroy_process_group()
                self._owned = False
                self._groups.clear()
        finally:
            self._lifetime.close()
