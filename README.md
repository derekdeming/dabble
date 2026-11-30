# Dabble

Minimal, performant, customizable post-training in Rust.

Dabble's goal is to make post-training easy to understand, efficient to execute, and straightforward to change. It is a library of composable training primitives, with full distributed NVIDIA GPU support as the target and local execution of smaller models as a first-class requirement. FSDP, Megatron, and JAX are future backend targets; MLX is being evaluated for Apple Silicon. The first workflow is reinforcement learning with verifiable rewards (RLVR). Multi-turn agent learning, supervised fine-tuning, and preference optimization will build on the same core.

**Current status:** a trainable Rust backend loads the official [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) weights and tokenizer. CPU checks compare logits, every parameter gradient, and one update against the official Transformers implementation. A sampled RLVR example supports built-in and user-written objectives. Distributed execution, GPU training, checkpoint/resume, and held-out capability improvements remain unverified or unimplemented.

## Design goals

- **Minimal:** a small public API, few mandatory dependencies, and explicit training loops. Add abstractions when an implemented workflow needs them. Single-device execution should run in-process without requiring distributed services.
- **Performant:** measure framework overhead, device utilization, memory movement, and time to a fixed held-out quality target. Preserve training semantics and expose expensive operations. Rust is the implementation preference; performance claims require measurements.
- **Customizable:** users should be able to compose their own objective, reward, environment, sampling strategy, and training schedule through public functions and focused interfaces. Configuration selects implementations; it must not define the limits of what users can change.

These are design objectives. Dabble has not yet established comparative performance on real-model training. See [architecture](docs/architecture.md) for the criteria that guide implementation.

## Train the official pretrained model

Start with the [pretrained backend guide](docs/pretrained-backend.md) to download the pinned checkpoint, prepare an independent reference, and run one CPU RL update:

```sh
cargo run --locked --release -p dabble --features candle --example smollm2_rlvr -- \
    --model-dir "$DABBLE_MODEL_DIR"
```

The model loads its published weights; the backend does not invent a model or initialize missing parameters. The training runtime is Rust. Python is used only to download and independently verify the model.

## Inspect the estimator mathematics

Install Rust with rustup; the repository pins Rust 1.98.1. No model downloads, Python environment, containers, or GPU are needed for these experiments.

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
| `dabble-types` | Shared contracts: validated rewards/log probabilities, policy versions, samples, trajectories, and the local policy interface |
| `dabble` | Main framework: `train` contains learning rules; peer module `backends` contains model execution |
| `dabble-gym` | Environment transitions and an exact arithmetic verifier |
| `dabble-agent` | Bounded local rollout loop, completion/truncation distinction, and error propagation |
| `dabble-lab` | Experiment composition, a finite categorical backend, exact gradient comparisons, and CLI |

The public API follows those responsibilities:

```rust
use dabble::train::{AdvantageEstimator, ClipRange};
use dabble::backends::candle::{LlamaModel, TokenBatch, TokenSampler};
use dabble_types::{PolicyVersion, Reward, Trajectory};
```

`dabble-types` gives agents, environments, and backends one definition of a sample or reward without making environments depend on training algorithms. `dabble::train` owns advantage estimation, group validation, and scalar objectives. `dabble::backends` owns model computation used for both training and sampling. These are modules in the same framework crate, so a local loop calls them directly in-process.

The production model backend lives in `crates/dabble/src/backends/candle` and is enabled with the `candle` feature. Candle is the underlying tensor/autograd library; Dabble owns the model-loading, sampling/scoring, and training contracts around it. Validation tools live in `tests`, and runnable recipes live in `examples`. The caller owns the training loop and optimizer. See [architecture](docs/architecture.md) for ownership and distributed-system requirements.

## Learn and extend

- [RL foundations](docs/rl-foundations.md): the objective, gradient estimators, credit assignment, and what the experiments prove.
- [Research plan](docs/research-plan.md): progression from RLVR to multi-turn agents and the experiments needed to substantiate an improvement over existing systems.
- [Architecture](docs/architecture.md): Rust ownership, compute backend choices, and distributed correctness requirements.
- [Pretrained backend](docs/pretrained-backend.md): official weights, CPU training, independent verification, customization, and current limits.
- [Engineering guides](.agents/docs/architecture.md): implementation map, backend design choices, training and inference contracts, development, and focused validation.
- [Parallelism strategy skill](.agents/skills/parallelism-strategies/SKILL.md): reason about memory, communication, and GPU placement before choosing a distributed layout.

## Validate the implemented components

```sh
cargo fmt --all -- --check
cargo clippy --locked -p dabble-types -p dabble -p dabble-gym -p dabble-agent -p dabble-lab --features dabble/candle --all-targets -- -D warnings
cargo test --locked -p dabble --test numerics --test groups
cargo test --locked -p dabble-agent --test rollouts
cargo test --locked -p dabble-lab --test experiments
cargo test --locked -p dabble --features candle --test tensor_contracts
```

These focused tests check finite-difference gradients, exact estimator expectations, invalid numerical inputs, group provenance, truncation, environment failures, atomic parameter updates, and an actual reward-driven learning loop.

The official-model parity check is explicitly invoked with the downloaded checkpoint and generated reference artifacts. CI runs it on CPU; see the backend guide for the same local command.
