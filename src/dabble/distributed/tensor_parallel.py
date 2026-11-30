"""Tensor sharding plans for official Llama blocks, including expert MLPs."""

from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

from dabble.errors import ContractError


def shard_llama_blocks(
    blocks: tuple[nn.Module, ...], mesh: DeviceMesh, *, attention_heads: int, key_value_heads: int
) -> None:
    """Shard Q/K/V and gate/up; reduce output/down projections.

    Official Llama attention infers local head counts from projection outputs.
    Normalization and residual activations stay replicated. Validate every
    projection before modifying any module.
    """
    size = mesh.size()
    if (
        mesh.ndim != 1
        or attention_heads <= 0
        or key_value_heads <= 0
        or attention_heads % size
        or key_value_heads % size
        or not blocks
    ):
        raise ContractError("tensor mesh must divide positive attention and key/value head counts")
    columns = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
    )
    rows = ("self_attn.o_proj", "mlp.down_proj")
    _shard_projections(blocks, mesh, columns, rows)


def shard_expert_mlps(experts: tuple[nn.Module, ...], mesh: DeviceMesh) -> None:
    """Apply expert tensor parallelism to explicit gate/up/down MLP modules."""
    _shard_projections(experts, mesh, ("gate_proj", "up_proj"), ("down_proj",))


def _shard_projections(
    modules: tuple[nn.Module, ...],
    mesh: DeviceMesh,
    columns: tuple[str, ...],
    rows: tuple[str, ...],
) -> None:
    if mesh.ndim != 1 or not modules:
        raise ContractError("need a one-dimensional tensor mesh and nonempty modules")
    for module in modules:
        for name in (*columns, *rows):
            try:
                layer = module.get_submodule(name)
            except AttributeError as error:
                raise ContractError(f"model has no projection {name}") from error
            if not isinstance(layer, nn.Linear):
                raise ContractError(f"projection {name} must be linear")
            extent = layer.out_features if name in columns else layer.in_features
            if extent % mesh.size():
                raise ContractError(f"tensor parallelism cannot divide projection {name}")
    for module in modules:
        plan = {name: ColwiseParallel() for name in columns}
        plan.update({name: RowwiseParallel() for name in rows})
        parallelize_module(module, mesh, plan)
