"""Observed local CUDA connectivity. NCCL owns transport and link selection."""

from dataclasses import dataclass

import torch

from dabble.errors import ContractError


@dataclass(frozen=True)
class DeviceTopology:
    ordinal: int
    name: str
    memory_bytes: int
    compute_capability: tuple[int, int]
    peer_access: tuple[bool, ...]


def inspect_cuda_topology() -> tuple[DeviceTopology, ...]:
    """Report visible devices and peer access, without inferring NVLink bandwidth.

    CUDA peer access is a capability, not proof of a particular interconnect.
    Device visibility and placement remain explicit launch configuration.
    """
    if not torch.cuda.is_available():
        raise ContractError("CUDA topology inspection requires an available NVIDIA backend")
    count = torch.cuda.device_count()
    devices = []
    for ordinal in range(count):
        properties = torch.cuda.get_device_properties(ordinal)
        peers = tuple(
            other == ordinal or torch.cuda.can_device_access_peer(ordinal, other)
            for other in range(count)
        )
        devices.append(
            DeviceTopology(
                ordinal,
                properties.name,
                properties.total_memory,
                (properties.major, properties.minor),
                peers,
            )
        )
    return tuple(devices)
