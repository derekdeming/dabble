# Dabble RL engineering guide

Dabble RL aims to be the most minimal, performant, and customizable post-training framework. Minimal means that each component has a clear purpose and a small interface. Performant means improving measured time and compute cost to reach useful model quality. Customizable means an experiment can replace an objective, environment, or compute implementation without copying the training system.

These goals reinforce each other when boundaries match real responsibilities. They conflict when a generic abstraction hides data movement or adds overhead. Start with the smallest working path, measure it, and introduce a new boundary only when it makes an actual capability easier to implement or replace.

## Execution targets and current implementation

Full distributed NVIDIA GPU support is the target, including FSDP, Megatron, and JAX backends. Local execution of smaller models is also a first-class requirement; [MLX](backends/mlx.md) is a candidate for Apple Silicon acceleration. A developer's Mac limits which hardware checks run locally, not which systems Dabble is designed to support.

The repository contains a trainable Rust backend that loads the official SmolLM2 checkpoint and tokenizer, plus separate finite estimator experiments. The opt-in Candle backend provides differentiable model execution, token sampling/scoring, and composable losses, with CPU verification against the official model implementation. Distributed execution, GPU training, optimized serving, and training checkpoint/resume remain unimplemented or unverified. The FSDP, Megatron, JAX, and MLX pages describe future integrations; [the pretrained backend guide](../../docs/pretrained-backend.md) documents the working local path.

[The system architecture](../../docs/architecture.md) owns the dependency diagram and distributed requirements. The map here connects engineering tasks to the implementation:

| Responsibility | Current owner | Reason for the boundary |
| --- | --- | --- |
| Policy samples, rewards, log probabilities, trajectories | [`dabble-types`](../../crates/dabble-types/src/lib.rs) | An environment or objective should not depend on a tensor library to describe an attempt. |
| Learning rules and group validation | [`dabble::train`](../../crates/dabble/src/train/mod.rs) | Tensor-independent algorithms express how scored attempts should influence an update; callers compose the training loop. |
| Model computation for training and sampling | [`dabble::backends`](../../crates/dabble/src/backends/mod.rs), with opt-in [`candle`](../../crates/dabble/src/backends/candle/mod.rs) | Compute is a peer of learning rules inside the main framework crate and owns framework-specific tensor operations. |
| Task transitions and verification | [`dabble-gym`](../../crates/dabble-gym/src/lib.rs) | The verifier determines success; the policy cannot assign itself a reward. |
| Local rollout progression | [`dabble-agent`](../../crates/dabble-agent/src/lib.rs) | Reuse the interaction loop across policies and environments. |
| Finite policy, updates, experiment composition, CLI | [`dabble-lab`](../../crates/dabble-lab/src/lib.rs) | The concrete experiment owns its implementation choices. |

A **rollout** is one attempt at a task. **Inference** chooses actions using current weights. **Training** changes those weights using scored attempts. The **controller** decides which work happens next. Keeping these responsibilities separate lets us change how an answer is scored without changing how a GPU executes the model.

## From local models to distributed execution

The pretrained example performs one synchronous update in-process. The distributed target extends that ordering: collect attempts from one policy version, verify them, calculate an update, finish that update, publish the new weights, then collect again. This makes the relationship between a sample and its model unambiguous. It can leave hardware idle while another phase runs; overlap is a later optimization with its own algorithmic and recovery requirements.

Keep shared values and capability contracts in `dabble-types`. In the main `dabble` crate, keep learning rules under `src/train/` and compute implementations under peer module `src/backends/`, with opt-in backend dependencies. Build future FSDP, Megatron, and JAX integrations around the same scientific and lifecycle contracts, while exposing capabilities particular to each backend explicitly. Candle already supplies the local Rust model path; evaluate MLX for Apple Silicon acceleration. Keep single-device execution in-process. Introduce a process boundary only for a demonstrated placement, isolation, or scaling requirement, with a versioned contract that leaves task identity, reward interpretation, and scheduling outside framework-specific code. Each adapter should arrive with a working model path, not an empty crate or a speculative interface hierarchy.

Use direct library APIs inside adapters. Avoid a universal tensor wrapper, duplicate model registry, or service layer added before it has a caller. Do not make callers probe a backend and silently switch to another implementation. Unsupported capabilities need explicit errors and an actionable explanation.

Large weights belong in a bounded tensor transfer path. A controller should exchange identifiers, tensor descriptions, and completion status, not turn model tensors into JSON. Customization should occur at stable scientific and lifecycle boundaries, not through arbitrary callbacks that can mutate shared state mid-update.

## Find the relevant guide

| Task | Read |
| --- | --- |
| Change the estimator or training schedule | [Training](training.md), then [RL foundations](../../docs/rl-foundations.md) |
| Run or extend the existing pretrained model | [Pretrained backend](../../docs/pretrained-backend.md) |
| Generate actions or integrate a serving engine | [Inference](inference.md) |
| Publish a trained model to sampling workers | [Weight synchronization](weight_sync.md) |
| Add a model architecture or compute adapter | [New model support](new_model_support.md) |
| Evaluate sharded data parallel training | [FSDP](backends/fsdp.md) |
| Evaluate explicit model parallel training | [Megatron](backends/megatron.md) |
| Evaluate compiled array programs | [JAX](backends/jax.md) |
| Run smaller models on Apple Silicon | [MLX](backends/mlx.md) |
| Size or diagnose a GPU layout | [Parallelism strategy skill](../skills/parallelism-strategies/SKILL.md) |
| Make and validate a change | [Development](development.md), [testing](testing.md), [CI](ci.md) |

## Evidence and scope

Separate a proposed design, implemented behavior, and a measured result. The [reference results](../../docs/reference-results.md) establish finite learning behavior; the [pretrained backend guide](../../docs/pretrained-backend.md) records CPU model agreement and one-update evidence. Neither establishes distributed throughput or held-out quality improvements. A faster kernel, passing forward pass, or rising training reward alone does not establish a faster or better post-training framework.

For performance claims, compare the same model, task distribution, verifier, precision, sampling rules, and quality target. Report wall time, GPU time, accepted training tokens, verification cost, publication overhead, and recovery cost. A highly customizable system is useful only if those choices remain visible and reproducible.
