"""Two-rank numerical checks against independent unpartitioned calculations."""

import copy
import os
import sys
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

from dabble.distributed.context_parallel import attention
from dabble.distributed.expert_parallel import ExpertParallel, Routes, update_selection_bias
from dabble.distributed.gradients import Reduction, clip_gradients, reduce_gradients, token_mean
from dabble.distributed.layout import Parallelism
from dabble.distributed.runtime import Limits, Runtime
from dabble.errors import ContractError


def context_check(runtime):
    group = runtime.dense["context"].get_group()
    rank = dist.get_rank(group)
    torch.manual_seed(19)
    q = torch.randn(1, 4, 6, 4, dtype=torch.float64, requires_grad=True)
    k = torch.randn(1, 2, 6, 4, dtype=torch.float64, requires_grad=True)
    v = torch.randn(1, 2, 6, 4, dtype=torch.float64, requires_grad=True)
    reference = scaled_dot_product_attention(
        q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True
    )
    reference.square().sum().backward()
    local = [
        value.detach()[:, :, rank * 3 : (rank + 1) * 3].clone().requires_grad_()
        for value in (q, k, v)
    ]
    result = attention(*local, group, causal=True)
    torch.testing.assert_close(
        result, reference[:, :, rank * 3 : (rank + 1) * 3], rtol=1e-10, atol=1e-10
    )
    result.square().sum().backward()
    for shard, full in zip(local, (q, k, v), strict=True):
        torch.testing.assert_close(
            shard.grad, full.grad[:, :, rank * 3 : (rank + 1) * 3], rtol=1e-10, atol=1e-10
        )
    docs = torch.tensor([[0, 0, 1, 1, -1, -1]])
    mask = (
        (docs[:, None, :, None] == docs[:, None, None, :])
        & (docs[:, None, :, None] >= 0)
        & (docs[:, None, None, :] >= 0)
        & torch.ones(6, 6, dtype=torch.bool).tril()
    )
    expected = scaled_dot_product_attention(
        q.detach(),
        k.detach().repeat_interleave(2, 1),
        v.detach().repeat_interleave(2, 1),
        attn_mask=mask,
    )
    packed = attention(*(value.detach() for value in local), group, causal=True, document_ids=docs)
    torch.testing.assert_close(
        packed, expected[:, :, rank * 3 : (rank + 1) * 3], rtol=1e-10, atol=1e-10
    )
    if rank == 1:
        docs[0, 0] = 99
    try:
        attention(*(value.detach() for value in local), group, causal=True, document_ids=docs)
    except ContractError:
        pass
    else:
        raise AssertionError("inconsistent packed document boundaries were accepted")


def expert_check(runtime):
    group = runtime.expert["expert"].get_group()
    rank = dist.get_rank(group)
    torch.manual_seed(29)
    baseline = [nn.Linear(4, 4, bias=False, dtype=torch.float64) for _ in range(4)]
    local_modules = copy.deepcopy(baseline[rank * 2 : (rank + 1) * 2])
    layer = ExpertParallel(
        local_modules, group, total_experts=4, max_dispatch_tokens=20, max_receive_tokens=20
    )
    hidden = (
        torch.arange((rank + 2) * 4, dtype=torch.float64).reshape(-1, 4) / 10
    ).requires_grad_()
    logits = torch.arange((rank + 2) * 2, dtype=torch.float64).reshape(-1, 2).requires_grad_()
    weights = logits.softmax(-1)
    ids = torch.tensor([[0, 1]]).expand(rank + 2, -1)  # Rank one receives no tokens.
    expected = sum(baseline[index](hidden) * weights[:, index : index + 1] for index in range(2))
    expected.square().sum().backward()
    input_gradient, router_gradient = hidden.grad.clone(), logits.grad.clone()
    hidden.grad = None
    logits.grad = None
    result = layer(hidden, Routes(ids, logits.softmax(-1)))
    torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-12)
    result.square().sum().backward()
    torch.testing.assert_close(hidden.grad, input_gradient, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(logits.grad, router_gradient, rtol=1e-12, atol=1e-12)
    for index, expert in enumerate(baseline):
        expected_grad = expert.weight.grad if index < 2 else torch.zeros_like(expert.weight)
        dist.all_reduce(expected_grad, group=group)
        if index // 2 == rank:
            torch.testing.assert_close(
                local_modules[index % 2].weight.grad, expected_grad, rtol=1e-12, atol=1e-12
            )
    overflowing = ExpertParallel(
        local_modules, group, total_experts=4, max_dispatch_tokens=20, max_receive_tokens=1
    )
    try:
        overflowing(hidden.detach(), Routes(ids, weights.detach()))
    except ContractError:
        pass
    else:
        raise AssertionError("expert capacity overflow was accepted")
    bias = torch.zeros(4, dtype=torch.float64)
    updated = update_selection_bias(bias, Routes(ids, weights.detach()), group, rate=0.1)
    torch.testing.assert_close(updated, torch.tensor([-0.1, -0.1, 0.1, 0.1], dtype=torch.float64))
    assert torch.equal(bias, torch.zeros_like(bias))


def gradient_check(runtime):
    group = dist.group.WORLD
    parameter = nn.Parameter(torch.ones(4, dtype=torch.float64))
    parameter.grad = torch.full_like(parameter, float(runtime.rank + 1))
    reduce_gradients(
        (("weight", parameter),), group, reduction=Reduction.MEAN, bucket_bytes=16, staging_bytes=32
    )
    torch.testing.assert_close(parameter.grad, torch.full_like(parameter, 1.5))
    assert clip_gradients((parameter,), group, max_norm=1.0, copies_per_parameter=2) == 3.0
    torch.testing.assert_close(parameter.grad, torch.full_like(parameter, 0.5))
    try:
        reduce_gradients(
            (("weight", parameter),),
            group,
            reduction=Reduction.MEAN,
            bucket_bytes=8 if runtime.rank == 0 else 16,
            staging_bytes=32,
        )
    except ContractError:
        torch.testing.assert_close(parameter.grad, torch.full_like(parameter, 0.5))
    else:
        raise AssertionError("inconsistent collective bucket sizes were accepted")
    if runtime.rank == 1:
        parameter.grad[0] = float("nan")
    before = parameter.grad.clone()
    try:
        reduce_gradients(
            (("weight", parameter),),
            group,
            reduction=Reduction.SUM,
            bucket_bytes=16,
            staging_bytes=32,
        )
    except ContractError:
        torch.testing.assert_close(parameter.grad, before, equal_nan=True)
    else:
        raise AssertionError("invalid gradient was accepted")
    numerator = torch.tensor(float(runtime.rank + 2), requires_grad=True)
    loss = token_mean(numerator, runtime.rank + 2, group, gradient_reduction=Reduction.MEAN)
    loss.backward()
    assert numerator.grad.item() == torch.tensor(2 / 5).item()


if __name__ == "__main__":
    mode = sys.argv[1]
    job_seconds = 2 if mode == "deadline" else 60
    if mode == "deadline" and int(os.environ["RANK"]) == 1:
        # One timer must expire while a sibling still has time remaining.
        time.sleep(1)
    with Runtime(
        Parallelism(context=2, experts=2), device="cpu", limits=Limits(15, job_seconds), run_id=mode
    ) as runtime:
        if mode == "failure":
            if runtime.rank == 0:
                raise RuntimeError("intentional worker failure")
            time.sleep(30)
        elif mode == "deadline":
            time.sleep(30)
        else:
            context_check(runtime)
            expert_check(runtime)
            gradient_check(runtime)
            if runtime.rank == 0:
                print("context, expert, gradient, and capacity checks passed", flush=True)
