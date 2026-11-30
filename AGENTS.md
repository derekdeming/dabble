# Dabble engineering instructions

## Objective and scope

- Build a Rust-first post-training system with explicit trainer, generator, inference, environment, and controller boundaries.
- Target distributed NVIDIA GPUs. Keep CPU correctness experiments runnable on a Mac.
- Start with RLVR; extend to multi-turn agent/tool-use RL, SFT, and preference training.
- Current implementation is a finite CPU reference, not an LLM or distributed backend. Preserve this distinction in documentation and claims.

## Engineering

- Read the relevant implementation before editing. Fix root causes in existing owners; reuse shared logic.
- Prefer clear crates, explicit structs/enums, ordinary readable names, and inward dependencies.
- Keep domain code independent of transport, persistence, and tensor-framework types.
- Prefer clean cutovers. Do not add fallback behavior, compatibility shims, duplicated old/new paths, or speculative abstractions.
- Invalid data must produce an explicit typed error and leave state consistent. Do not silently substitute data or apply a partial optimizer update. Surface failures to callers and operators.
- Do not add empty crates or claim planned components are implemented.
- New request paths require explicit deadlines, bounded work/queues/retries, backpressure, cancellation, tracing, and supervised worker lifecycles. Do not run blocking work on async runtime threads.
- Version any new wire/serialized contract. Persistent-format changes, destructive migrations/data operations, and history rewrites require confirmation.
- Remote optimizer steps must not be automatically retried after an ambiguous outcome without a protocol establishing whether the update committed.
- Keep experiment definitions and implementation details separate from measured results.

## Documentation and explanations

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
