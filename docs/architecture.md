# Architecture

Dabble is a Python/PyTorch post-training framework. The goal is a small public API, visible training loops, and measurable performance at a fixed model, workload, precision, and quality budget. Language choice alone establishes none of those properties.

## One production execution path

Python owns learning and model execution together. Tokens, activations, gradients, optimizer state, sharding decisions, and collective ordering remain in the PyTorch process. Transformers supplies the official model implementation. There is no custom transformer, Rust training loop, or model-tensor serialization through another language.

The main entry points are ordinary functions and small typed objects:

- [`Trainer`](../src/dabble/train/update.py) owns one local model/optimizer pair and its policy version. The calling recipe supplies the objective and decides when to generate, verify, and update.
- [`TokenBatch`](../src/dabble/data/batch.py) owns next-token alignment and response normalization. [`Trajectory`](../src/dabble/data/trajectory.py) records actual sampled actions, behavior probabilities, versions, and termination.
- [`sample_next_tokens`](../src/dabble/generation/sampling.py) computes a prompt distribution once and samples a one-action group. [`rollout`](../src/dabble/generation/rollout.py) handles bounded local environment interaction.
- [`Environment`](../src/dabble/environments.py) owns observations, transition rules, and verification. A verifier failure is an error, not a negative reward.
- [`distributed`](../src/dabble/distributed/) owns layout, process groups, model partitioning, and collective operations. It uses native PyTorch execution APIs.

```mermaid
flowchart TD
    Recipe["Python recipe: training loop"] --> Generate["generation: sample and interact"]
    Recipe --> Train["train: objectives and update"]
    Generate --> Environment["environment: transitions and rewards"]
    Generate --> Models["models: official pretrained execution"]
    Train --> Models
    Generate --> Data["data: tokens and provenance"]
    Train --> Data
    Recipe --> Distributed["distributed: layouts and collectives"]
    Distributed --> Torch["PyTorch / CUDA / NCCL"]
    Models --> Torch
```

The package structure follows ownership, not a list of future integrations. There are no empty controller, serving, kernel, or optimizer packages. New objectives and environments do not require a registry change or a subclass of a central trainer hierarchy.

## Responsibility boundaries

| Responsibility | Owner | Reason |
| --- | --- | --- |
| Training loop, generation/update ordering, accumulation | Python recipe and trainer | These are visible research customization points |
| Losses, advantages, masks, log probabilities | Python/PyTorch | Differentiable operations and normalization stay together |
| Models, autograd, optimizer, mixed precision | PyTorch and its native backend | State and execution semantics belong to the compute owner |
| FSDP, tensor/context/expert/pipeline parallelism | Python distributed modules | Model transformations and collective ordering have one owner |
| Future training checkpoint/resume | Python compute backend | Model, optimizer, RNG, data position, and committed update must agree |
| Environments and reward verification | Python now; focused native code when justified | User-defined tasks remain straightforward to implement |
| CPU data processing | Existing native libraries, then measured improvements | Reuse tokenizers and established implementations |
| Future durable scheduling and fleet routing | A separate service only when required | Placement and reliability requirements justify the boundary |
| Kernels and communication | Established backend libraries | Optimize the measured execution bottleneck |

Rust remains an option for a substantial verifier/simulator or a persistent service with a real caller. Introduce a batch-oriented interface for such work. Do not add a binding, Rust planner, or process supervisor merely to create a language split.

## Scientific contracts

Actual generated token IDs are training inputs; decode/re-encode is not equivalent. Behavior probabilities are captured under the sampling version and held fixed. The local path disables dropout while retaining autograd, so sampling and scoring describe the same policy. Temperature has one shared implementation, with no implicit top-k/top-p truncation.

`mean_response_loss` averages within each response, then across responses. Uneven microbatches are weighted by their response counts. Distributed token averaging is a separate explicit contract: ranks contribute valid-token sums/counts, and normalization accounts for whether gradients are summed or averaged. Context shards are parts of the same examples; they do not multiply the data-parallel batch size.

A valid local update checks every intended gradient before mutation. A native optimizer may fail after modifying some state. `Trainer` then becomes unusable and does not advance its policy version. It does not promise rollback or automatically retry. Distributed recipes must apply the same rule to the whole worker group.

## Process lifecycle and placement

Single-device execution stays in-process. Distributed execution uses `torchrun` with a fixed worker allocation and no automatic restarts. `Runtime` owns process groups, collective timeouts, configuration agreement, and an elastic watchdog deadline for the worker job. Torchrun owns signal propagation, sibling termination, and reaping.

The runtime exchanges only small configuration digests for agreement. Tensor payloads use PyTorch collectives. The core library has no RPC service, request queue, durable scheduler, or custom worker wire format. New remote services need separately designed deadlines, admission limits, bounded queues/retries, cancellation, tracing, and idempotency.

Rank arithmetic does not prove a model/layout combination works. Dabble's current CPU evidence covers the combinations listed in [distributed execution](distributed.md). Parameter initialization still loads a complete official checkpoint into host memory before partitioning; this is not a demonstrated memory-optimal loader for models larger than host RAM.

## Recovery and publication

A published Hugging Face model checkpoint is input, not resumable Dabble training state. There is no new persistent checkpoint format in this cutover. Future checkpoint/resume belongs in the Python compute backend using supported PyTorch state APIs, and must include optimizer state, RNG streams, data position, and consumed update identity. Compare interrupted/resumed execution with a continuous run before claiming recovery.

A separate inference fleet would need a complete version-publication protocol: drain generation, transfer and validate all owned tensors, invalidate dependent caches, acknowledge the version, then admit work. The [weight synchronization guide](../.agents/docs/weight_sync.md) owns that future contract. An ambiguous remote optimizer outcome must never be retried as though no update occurred.

## Evidence and limits

The official pretrained tests verify Dabble's batching, objectives, gradients, update semantics, and model partitioning against a separately written reference using the same official Transformers implementation. They do not independently validate Transformers itself. Synthetic tensors test collective operators, not model fidelity.

CPU/Gloo tests cannot establish NCCL correctness, CUDA memory behavior, multi-node throughput, or model quality. FSDP2 and CUDA paths require live NVIDIA checks. Megatron, JAX, MLX, quantized training, asynchronous RL, and production serving remain separate future integrations. Performance claims require matched workloads and measurements of the full generation/verification/update cycle.
