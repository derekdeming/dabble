# Developing Dabble RL

The repository includes a trainable Rust model backend verified on CPU and separate finite reference experiments. Start at [README](../../README.md) and [the ownership map](architecture.md). The `candle` Cargo feature enables the existing model backend; FSDP, Megatron, JAX, and MLX integrations and distributed launch commands remain future work.

## Local workflow

The repository pins Rust 1.98.1 in [`rust-toolchain.toml`](../../rust-toolchain.toml). Run commands from the repository root. The lockfile records dependency resolution; `--locked` prevents a validation command from silently changing it.

```sh
cargo run --locked -p dabble-lab -- compare
cargo run --locked -p dabble-lab -- train --estimator rloo --seed 7
```

The first command checks estimators against an exactly calculable problem. The second exercises sampling, verification, and learning on finite training tasks. Neither downloads a language model or requires a Python environment, container, or GPU.

For a real model update, follow [the pretrained backend guide](../../docs/pretrained-backend.md) to prepare the official checkpoint and independent reference, then run its `smollm2_rlvr` example. The training runtime is Rust; Python is used for model download and independent verification. Keep that tooling in tests and recipes in examples, separate from production backend operations.

Before editing, read the owning function, its callers, and its existing tests. State the invariant that changes: for example, whether a completed group may contain samples from different policy versions. Alter that owner and its tests together. Avoid creating a second helper that interprets the same contract differently.

Choose checks from [testing](testing.md) based on the affected behavior. Run formatting for Rust edits, scoped linting for changed crates and relevant callers, and focused integration targets. A prose edit normally needs source verification, links, and rendering checks rather than rerunning every experiment.

## Keep the implementation small

Use structs and enums for known concepts. Keep framework, transport, and storage types inside their adapters. An interface should express a capability a caller needs, such as sampling a policy action, rather than mirroring an entire external SDK. Reuse the library's own API inside that boundary.

Prefer a complete cutover when changing an internal API. Compatibility wrappers create two behaviors to understand and validate; this development repository does not need them by default. A persistent format or destructive migration is different: explain its impact and obtain confirmation before changing it. There is currently no Dabble training-checkpoint/resume or worker wire format; the published model checkpoint is read as an existing external contract.

Return typed errors for invalid input and keep previously valid state intact. A diagnostic warning can help explain a failure, but cannot make an invalid batch safe to train on. Do not replace missing probabilities with zeros, failed verifiers with negative rewards, or unsupported GPU features with another backend. [The finite update](../../crates/dabble-lab/src/policy.rs) stages candidate parameters before replacement. [The pretrained example](../../crates/dabble-train/examples/smollm2_rlvr.rs) validates gradients before the native optimizer step, but does not provide rollback if that step fails during mutation; stop and discard or recover that model instead of reusing uncertain state.

For a future remote path, specify deadlines, admission limits, bounded queues, cancellation, and who owns worker shutdown. The synchronous local `Policy` and `Environment` traits do not supply those guarantees. Do not hide network calls inside them and assume a maximum step count also limits elapsed time.

## Explain the reason for each decision

Future docs and technical explanations should stand on their own for a reader without a mathematics background:

- Begin with the problem, then explain how the mechanism helps using a concrete example.
- Define unfamiliar terms before relying on them. Explain every symbol near an equation.
- Describe the advantage, the cost, and when the choice is inappropriate.
- Label examples as calculations or hypotheses unless a recorded experiment supports them.
- Link to the owning implementation for current behavior and primary documentation for external APIs. Verify version-sensitive claims when adopting a dependency.

Use GitHub math blocks for display equations and supported inline math for short expressions. Keep shell commands and API names in code formatting. Check actual GitHub rendering, including tables; correct source notation alone does not establish a readable page. Keep detailed derivations in their owning guide and link to them instead of maintaining duplicate explanations.

## Reviewable changes

Use a `ddeming/<feature>` branch and a descriptive pull request title. Describe the problem, resulting behavior, focused validation, and material gaps. State whether evidence comes from the CPU reference, a live GPU, or distributed execution. Keep measured results separate from recipes and planned capabilities.

Performance changes need an identified bottleneck and a comparable before/after measurement. A shorter function is not necessarily faster, and a faster kernel may not shorten a run dominated by generation or verification. Preserve useful customization through small explicit interfaces; avoid adding knobs that have no demonstrated consumer.
