# Dabble engineering instructions

## Objective and scope

- Aim to make Dabble the most minimal, performant, and customizable post-training framework, implemented in Rust wherever practical. Treat this as an engineering goal; comparative claims require reproducible evidence.
- Build a library of composable training primitives with explicit trainer, generator, inference, environment, and controller boundaries.
- Target full distributed NVIDIA GPU support, including future FSDP, Megatron, and JAX backends. Keep local execution of smaller models first-class, evaluate MLX for Apple Silicon, and retain CPU correctness experiments on a Mac.
- Start with RLVR; extend to multi-turn agent/tool-use RL, SFT, and preference training.
- The trainable backend loads the official SmolLM2 checkpoint and is verified on CPU. Finite estimator experiments remain separate mathematical references. GPU/distributed training and held-out quality improvements need their own evidence.
- Model validation must use published pretrained weights and the official model implementation as the independent reference. Do not substitute a custom random-weight transformer for an official checkpoint.

## Engineering

- Read the relevant implementation before editing. Fix root causes in existing owners; reuse shared logic.
- Prefer clear crates, explicit structs/enums, ordinary readable names, and inward dependencies.
- Keep the public API and mandatory dependencies small. Each abstraction must serve an implemented use case; do not add extension machinery solely for hypothetical future backends.
- Keep training loops inspectable and customizable through ordinary functions and focused interfaces. A new user objective or environment should not require modifying central dispatch logic or forking the core.
- Keep single-device execution in-process. Distributed services and their dependencies belong behind explicit boundaries and must not be required by local execution.
- Make tensor ownership, allocation, transfers, batching, and synchronization explicit. Measure hot paths before adding dispatch, copies, per-token host work, or additional service boundaries.
- Evaluate performance at matched model, hardware, precision, workload, sampling semantics, and quality budgets. Report framework overhead and time-to-quality separately from raw throughput.
- Keep domain code independent of transport, persistence, and tensor-framework types.
- Keep shared values and capability contracts in `dabble-types`. Organize the main framework in `dabble`, with `src/train/` and `src/backends/` as peer modules for learning rules and model execution. Keep backend dependencies opt-in through Cargo features.
- Independent model verification belongs in `tests`, and runnable training recipes belong in `examples`. Do not confuse verification tooling with the production backend or duplicate package generations.
- Prefer clean cutovers. Do not add fallback behavior, compatibility shims, duplicated old/new paths, or speculative abstractions.
- Invalid data must produce an explicit typed error and leave state consistent. Do not silently substitute data or apply a partial optimizer update. Surface failures to callers and operators.
- Do not add empty crates or claim planned components are implemented.
- New request paths require explicit deadlines, bounded work/queues/retries, backpressure, cancellation, tracing, and supervised worker lifecycles. Do not run blocking work on async runtime threads.
- Version any new wire/serialized contract. Persistent-format changes, destructive migrations/data operations, and history rewrites require confirmation.
- Remote optimizer steps must not be automatically retried after an ambiguous outcome without a protocol establishing whether the update committed.
- Keep experiment definitions and implementation details separate from measured results.

## Documentation and explanations

- Start with [the engineering guide](.agents/docs/architecture.md) for topic-specific ownership and design guidance. Use [the parallelism strategy skill](.agents/skills/parallelism-strategies/SKILL.md) when sizing or diagnosing distributed compute; its examples are planning calculations, not implemented configurations.
- Preserve precise equations and technical content while adding explanations that do not require a mathematics background.
- Define unfamiliar terms and symbols, give concrete examples, and explain the reasoning behind each method, why it is used, its benefits, and its tradeoffs or limitations.
- Make the explanatory prose useful on its own; readers should not need to decode an equation to understand its purpose or practical consequences.
- Use GitHub-supported display and inline math for formulas, and verify their actual rendering, including tables. Keep commands and code in code formatting.
- Apply this standard to future documentation and technical explanations; distinguish intuition, implementation behavior, and measured evidence.

## Validation

- Run only tests for changed and closely adjacent components; do not run an entire backend test suite.
- Prefer meaningful numerical, contract, and behavior tests over snapshots or tests that restate implementation.
- Follow the focused commands in README.md for the initial reference implementation.
- Do not run Docker builds or Dockerized tests unless exactly eight workers/jobs are configured.
- Report material assumptions and validation gaps, especially the distinction between CPU reference checks and live GPU/distributed validation.

## Git and communication

- Feature branches use `ddeming/<feature>`.
- Refer to pull requests by descriptive titles and links, not sequential numbers.
- Repository docs should describe current behavior, the reason for a change, and evidence that supports it.
