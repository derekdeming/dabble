# Dabble engineering instructions

## Objective and ownership

- Build a minimal, performant, customizable post-training library in Python and PyTorch. Comparative performance and quality claims require reproducible evidence.
- Python owns the training loop, rollout/update ordering, losses, advantages, masks, log probabilities, model execution, optimizers, mixed precision, and distributed compute.
- Use official PyTorch, Transformers, CUDA/NCCL, and supported backend APIs. Do not recreate model implementations, autograd, or process supervisors.
- Keep single-device execution in-process. Use torchrun for distributed worker lifecycle. Persistent scheduling and serving are separate future services, not local dependencies.
- The repository has one production implementation under `src/dabble`. There is no Rust workspace, Candle backend, or cross-language launch protocol. Add native code later only for a substantial implemented workload or measured bottleneck.
- Preserve trainer, generator, model/inference, environment, and scheduling boundaries. New objectives and environments should be ordinary functions or focused interfaces, without modifying a central registry.
- Model verification uses published pretrained weights and the official implementation. Synthetic tensors may test operators; a random-weight transformer may not replace model validation.

## Engineering

- Read relevant implementation, callers, and tests before editing. Fix the owning code and reuse existing functionality.
- Use small modules, explicit dataclasses/enums/protocols, complete type annotations at public boundaries, and ordinary readable names.
- Organize code by responsibility: `train`, `models`, `data`, `generation`, `environments`, and `distributed`. Recipes belong in `examples`; independent verification belongs in `tests/reference`.
- Keep mandatory dependencies small. Select CPU or CUDA installation explicitly. Do not add speculative backends, empty packages, universal tensor wrappers, or extension machinery without a caller.
- Keep tensor ownership, allocation, transfers, batching, and synchronization visible. Measure hot paths before adding copies, host work, dispatch, or service boundaries.
- Keep environment/domain contracts independent of model, transport, and persistence implementations. Tensor learning operations remain together in Python/PyTorch.
- Prefer full cutovers. Do not add fallbacks, compatibility shims, dual paths, runtime monkey patches, shadow execution, or legacy-preserving scaffolding.
- Validate inputs before mutation. Invalid samples, nonfinite values, missing gradients, and unsupported layouts raise explicit errors. Do not synthesize rewards/probabilities or silently skip parameters.
- A failed optimizer may have partially mutated model/state. Do not publish a new policy version, reuse the uncertain trainer, or automatically retry. Discard or explicitly recover it.
- New remote paths need end-to-end and upstream deadlines, bounded concurrency/memory/queues/retries, backpressure, cancellation, tracing, and supervised shutdown. Never block an async event loop with model or blocking environment work.
- Version public API and serialized contracts. Persistent-format changes, destructive data operations/migrations, broad unrelated rewrites, and history rewrites require confirmation.
- Checkpoint/resume belongs to the Python compute backend and must consistently capture model, optimizer, RNG, data position, and consumed update identity. No persistent training checkpoint format is implemented yet.
- State assumptions and validation gaps. Separate recipes and planned capabilities from measured results.

## Documentation

- Start with [the engineering guide](.agents/docs/architecture.md). Use [the parallelism strategy skill](.agents/skills/parallelism-strategies/SKILL.md) for compute sizing and placement.
- Explain mechanisms, reasons, benefits, costs, and limitations in plain language. Define unfamiliar terms and symbols; prose must be useful without decoding an equation.
- Preserve precise mathematics. Use GitHub-supported inline/display math and verify rendered changes, including tables.
- Document current ownership and runnable commands. Do not preserve obsolete Rust instructions or claim planned integrations exist.

## Validation

- Use Python 3.12 and `uv.lock`. Select `--extra cpu` or, on Linux NVIDIA hardware, `--extra cuda` explicitly.
- Run focused tests for changed and closely adjacent components; do not run an unrestricted backend suite. Update existing behavior tests, adding strong tests for new contracts or demonstrated gaps.
- Run Ruff checks/formatting on touched Python code. Follow focused commands in README and the testing guide.
- Official-model checks require the pinned checkpoint and independent reference artifacts. CPU/Gloo evidence does not establish CUDA/NCCL, FSDP2, multi-node performance, recovery, or held-out quality.
- Docker builds and Dockerized tests require exactly eight configured jobs/workers. Native torchrun tests use the worker count appropriate to their layout.

## Git and communication

- Use `ddeming/<feature>` branches.
- Refer to pull requests by descriptive titles and links, never sequential numbers.
- Explain the final behavior, why it changed, validation, material assumptions, and remaining gaps.
