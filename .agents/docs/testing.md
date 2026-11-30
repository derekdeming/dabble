# Testing Dabble RL

Choose a test by the claim it can establish. The current tests cover finite learning semantics, tensor contracts, and CPU agreement of the official pretrained model with Transformers. They do not establish GPU kernel correctness, network transport behavior, distributed recovery, or held-out quality improvements.

## Focused checks that exist

Run from the repository root. Select the row affected by the change; do not run the entire backend suite by default.

| Changed behavior | Command | Evidence |
| --- | --- | --- |
| Advantage calculation or scalar loss | `cargo test --locked -p dabble-train --test numerics` | Baseline definitions, zero spread, numerical rejection, and gradients on both clipping branches |
| Task/version/completion grouping | `cargo test --locked -p dabble-train --test groups` | Mixed tasks, stale or mixed policy versions, and incomplete episodes are rejected |
| Rollout or environment lifecycle | `cargo test --locked -p dabble-agent --test rollouts` | Completion at the step boundary differs from truncation; environment errors propagate |
| Finite policy or experiment composition | `cargo test --locked -p dabble-lab --test experiments` | Exact gradient expectations, learning progress, and failed-update atomicity |
| Tensor loss, token masks, or sampling | `cargo test --locked -p dabble-train --features candle --test tensor_contracts` | Agreement with scalar clipping, fixed behavior/advantage data, response normalization, temperature, and invalid input/gradient rejection |

For model loading, forward/backward, or optimizer changes, prepare the official checkpoint and independent artifacts using [the pretrained guide](../../docs/pretrained-backend.md), then explicitly run `cargo test --locked --release -p dabble-train --features candle --test pretrained -- --ignored --nocapture`. This target requires `DABBLE_MODEL_DIR` and `DABBLE_REFERENCE_DIR`; it compares logits, all parameter gradients, and one update. Do not substitute random-weight model tests for published-model verification.

Shared core contract changes can affect several rows; inspect their callers and choose those adjacent targets. For an unchanged test target with one relevant behavior, Cargo also accepts a test-name filter after the target arguments.

For Rust edits:

```sh
cargo fmt --all -- --check
# Example: a change confined to the training crate.
cargo clippy --locked -p dabble-train --all-targets -- -D warnings
```

Expand lint targets to affected callers when a public interface changes. The complete set used by CI is recorded in [the workflow](../../.github/workflows/rust.yml), not maintained as a second independent script here.

Enable `--features candle` when linting changed Candle code; the default feature set deliberately omits that backend.

## Why these checks are useful

A **finite-difference check** slightly changes an input, observes how the output changes, and compares that slope with the implementation's derivative. This independently checks the direction used to update parameters. Avoid nondifferentiable clipping boundaries when comparing a smooth derivative; test the boundary's declared convention separately if changing it.

**Exact enumeration** evaluates every possible small sample group. It reveals whether an estimator is correct on average, rather than relying on one lucky training run. It is practical only because the reference problem is tiny. **Atomicity** checks that a failed update leaves both parameters and their version unchanged, preventing subsequent sampling from an unidentified partial model.

Alter existing tests when changing existing behavior. Add a new test for a new meaningful contract or a demonstrated gap; avoid one test per helper, snapshots of implementation details, or assertions that only repeat the formula being tested.

## Documentation changes

Verify file links and code owners, check commands against the real CLI or workflow, and review rendered GitHub math and tables. Recalculate worked examples independently. If documentation changes no executable behavior, do not add a Rust test that checks its wording. No Markdown validation job currently runs in CI.

## Evidence required for future adapters

The pretrained CPU path already exercises forward/backward/update agreement. Extend the following acceptance criteria to each newly supported model, precision, or distributed layout:

- Compare fixed-token logits and log probabilities with an independent trusted model implementation. Token IDs, masks, positions, weights, and precision must match.
- Check a backward pass and one optimizer update on a small representative model. Forward parity alone says nothing about training gradients.
- Compare a distributed update with a single-device calculation using the same effective batch and loss normalization. Allow a justified numerical tolerance for reduction order.
- After weight publication, verify version acknowledgement, changed outputs, and cache invalidation. Inject an incomplete transfer and ensure the receiver cannot serve partially replaced weights.
- When checkpointing is introduced, compare interrupted/resumed training with a continuous run, including optimizer state, random-number state, and data position.

Use realistic tolerances specified before examining the result. Mixed precision changes rounding; token-for-token sampled output equality can be brittle even when logits agree closely. Report numerical error directly as well as end-to-end behavior.

Performance evidence needs warm-up, repeated measurements, synchronized device completion, and an unchanged workload. Record peak memory as well as throughput. A skipped hardware test is a validation gap, not a pass. Follow [CI](ci.md) for lifecycle and container constraints.
