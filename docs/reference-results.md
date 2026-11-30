# CPU reference results

Observed November 29, 2026, on the local Apple Silicon Mac using the locked Python 3.12 environment, PyTorch 2.10.0, and Transformers 4.57.1. These are correctness results, not throughput or held-out quality claims.

## Exact estimator comparison

`uv run --locked --extra cpu pytest tests/test_learning.py -k exact_expected_policy_gradient` enumerates all 27 groups of three actions with probabilities `[0.15, 0.35, 0.50]` and rewards `[0.0, 0.25, 1.0]`. It compares the expected production tensor gradient with an independent analytic gradient.

| Estimator | Expected reward gradient |
| --- | --- |
| REINFORCE | `[-0.088125, -0.118125, 0.206250]` |
| Group centered | `[-0.058750, -0.078750, 0.137500]` |
| Leave one out | `[-0.088125, -0.118125, 0.206250]` |

The self-including group baseline scales the expected gradient by two thirds in this example; leave-one-out recovers the analytic expectation under the stated sampling assumptions. Separate tests check GRPO population-standard-deviation semantics, exact zero signal for constant groups, invalid numerics, clipping derivatives, and fixed behavior/advantage data. This finite calculation does not rank objectives for language models.

## Finite RLVR experiment

Command: `uv run --locked --extra cpu python examples/finite_rlvr.py`.

The task is `(a + b) mod 10` for all 100 decimal-digit pairs. Each task has its own categorical policy, initialized uniformly. With seed 7, eight samples per group, 300 updates, GRPO-style advantages, and SGD learning rate 10.0, the exact mean probability of the correct answer on those training tasks changed from **0.100000 to 0.982466**, after 240,000 sampled actions.

This is memorization in a finite policy. The learning rate is not a recommendation for language models. No pretrained transformer or held-out arithmetic generalization is involved.

## Published model and process groups

The reference checkpoint is SmolLM2-135M at revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`: 134,515,008 parameters in 272 distinct trainable tensors. The independent fixed-batch reference objective changed from `0.0` to approximately `-0.13297732` after one SGD update. Dabble's local accumulated update matches the reference within declared tolerances.

The checks compare logits, token probabilities, every parameter gradient, and updated weights. Two-process DDP, three-process attention tensor parallelism, and two-stage pipeline execution match the same reference. The pipeline check includes tied embedding gradients. Two-process expert tensor parallelism matches an unpartitioned MLP taken from the published checkpoint. Context and expert-dispatch numerical tests use synthetic operator inputs, without pretending to validate a separate model architecture.

The focused local validation covered 19 Python tests across learning, rollout/update lifecycle, distributed operators, and pretrained execution. Worker-failure and watchdog tests exercised actual process termination. See [testing](../.agents/docs/testing.md) and [the pretrained guide](pretrained-backend.md) for commands, artifacts, and numerical tolerances.

## Limits

Both Dabble and the independently written reference use the official Transformers model. This validates Dabble's contracts and partitioning, not an independent transformer implementation. No live NVIDIA, FSDP2, NCCL, multi-node, checkpoint/resume, serving-publication, held-out improvement, or comparative throughput result is recorded here. Historical Rust implementation results are available in Git history; they are not the current runtime or validation commands.
