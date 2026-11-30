import time
from pathlib import Path

import pytest
import torch

from dabble.distributed.expert_parallel import route_tokens
from dabble.distributed.layout import LayerPartition, Parallelism
from dabble.distributed.lora import fold_weights
from dabble.errors import ContractError


def test_folded_rank_arithmetic_and_layer_coverage():
    layout = Parallelism(replicas=2, shards=2, tensor=2, pipeline=2, experts=4)
    assert layout.workers == 16 and layout.data_parallel_size == 4
    assert layout.expert_shape == (2, 2, 4, 1)
    partition = LayerPartition.balanced(13, 3)
    assert [list(partition.layers(stage)) for stage in range(3)] == [
        list(range(5)),
        list(range(5, 9)),
        list(range(9, 13)),
    ]
    for kwargs in ({"tensor": 0}, {"experts": 3, "replicas": 2}, {"context": True}):
        with pytest.raises(ContractError):
            Parallelism(**kwargs)


def test_lora_folding_is_staged_and_router_bias_only_changes_selection():
    base = torch.ones(2, 3, 4, dtype=torch.float64)
    down = torch.arange(16, dtype=torch.float64).reshape(2, 2, 4)
    up = torch.arange(12, dtype=torch.float64).reshape(2, 3, 2)
    actual = fold_weights(base, down, up, scale=0.25)
    torch.testing.assert_close(
        actual, base + 0.25 * torch.stack([up[index] @ down[index] for index in range(2)])
    )
    assert torch.equal(base, torch.ones_like(base))
    with pytest.raises(ContractError):
        fold_weights(base, down * float("inf"), up, scale=1.0)
    logits = torch.tensor([[4.0, 1.0, 0.0]], requires_grad=True)
    routes = route_tokens(
        logits, 1, normalize=False, selection_bias=torch.tensor([-10.0, 0.0, 10.0])
    )
    assert routes.experts.item() == 2
    torch.testing.assert_close(routes.weights, logits.softmax(-1)[:, 2:3])
    routes.weights.sum().backward()
    assert logits.grad is not None


@pytest.mark.parametrize("mode", ["numerics", "failure", "deadline"])
def test_two_rank_collectives_and_supervision(mode, launch_workers):
    script = Path(__file__).parent / "distributed/collectives.py"
    started = time.monotonic()
    result = launch_workers(script, mode, timeout=90)
    if mode == "numerics":
        assert result.returncode == 0, result.stdout + result.stderr
        assert "checks passed" in result.stdout
    else:
        assert result.returncode != 0
        assert time.monotonic() - started < 20, result.stdout + result.stderr
