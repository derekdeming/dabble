# Dabble

Rust-first post-training research and infrastructure.

Dabble is being built to study and improve reinforcement learning for language models, with distributed NVIDIA GPUs as the execution target and local Mac development. The first workflow is reinforcement learning with verifiable rewards (RLVR). Multi-turn agent learning, supervised fine-tuning, and preference optimization are planned on the same component boundaries.

**Current status:** a working Rust workspace with validated trajectory contracts, policy-gradient reference calculations, local environment/agent interfaces, and a runnable finite RLVR experiment. There is no language-model, CUDA, distributed-worker, checkpoint, or remote-tool backend yet. The CPU experiment checks learning semantics; it does not establish LLM capability or performance.

## Run the experiments

Install Rust with rustup; the repository pins Rust 1.92.0. No model downloads, Python environment, containers, or GPU are needed for these experiments.

```sh
cargo run --locked -p dabble-lab -- compare
cargo run --locked -p dabble-lab -- train
cargo run --locked -p dabble-lab -- train --estimator rloo --seed 7
```

`compare` exactly enumerates a three-action policy's possible sample groups. It compares REINFORCE, a group-mean baseline, leave-one-out baselines, and GRPO-style reward standardization with the true gradient of expected reward.

`train` samples answers, verifies them with an arithmetic environment, computes group advantages, and updates a categorical policy entirely in Rust. Each task has its own parameters, so this is a memorization sanity check, not a generalization benchmark. With the default seed and configuration, expected reward on the 100 training tasks increased from **0.100000 to 0.982482** after 300 updates and 240,000 sampled actions. See [the recorded results](docs/reference-results.md).

## Components

Dabble separates training, rollout generation, policy inference, environments, and experiment control into explicit Rust components:

| Crate | Implemented responsibility |
| --- | --- |
| `dabble-core` | Validated rewards/log probabilities, policy versions, samples, trajectories, and the local policy capability |
| `dabble-train` | Advantage estimation, group validation, and a scalar clipped-objective reference with an analytic derivative |
| `dabble-gym` | Environment transitions and an exact arithmetic verifier |
| `dabble-agent` | Bounded local rollout loop, completion/truncation distinction, and error propagation |
| `dabble-lab` | Experiment composition, a finite categorical backend, exact gradient comparisons, and CLI |

The tensor backend and distributed runtime will be separate adapters. Their APIs will be driven by a working LLM training path rather than empty service scaffolding. See [architecture](docs/architecture.md) for ownership and distributed-system requirements.

## Learn and extend

- [RL foundations](docs/rl-foundations.md): the objective, gradient estimators, credit assignment, and what the experiments prove.
- [Research plan](docs/research-plan.md): progression from RLVR to multi-turn agents and the experiments needed to substantiate an improvement over existing systems.
- [Architecture](docs/architecture.md): Rust ownership, compute backend choices, and distributed correctness requirements.

## Validate the implemented components

```sh
cargo fmt --all -- --check
cargo clippy --locked -p dabble-core -p dabble-train -p dabble-gym -p dabble-agent -p dabble-lab --all-targets -- -D warnings
cargo test --locked -p dabble-train --test numerics --test groups
cargo test --locked -p dabble-agent --test rollouts
cargo test --locked -p dabble-lab --test experiments
```

These focused tests check finite-difference gradients, exact estimator expectations, invalid numerical inputs, group provenance, truncation, environment failures, atomic parameter updates, and an actual reward-driven learning loop.
