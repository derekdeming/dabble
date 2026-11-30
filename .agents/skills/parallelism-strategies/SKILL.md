---
name: parallelism-strategies
description: Plan or diagnose Dabble RL model parallelism, sharding, memory use, and GPU placement for a specified model and hardware topology. Use when sizing distributed training, investigating memory or communication bottlenecks, or scaling a layout. Also assess whether a smaller model fits local Apple Silicon execution. Produces explicit assumptions and a validation plan, not invented backend configuration.
---

# Choose an execution layout

Dabble targets full distributed NVIDIA GPU training through future FSDP, Megatron, and JAX backends, while keeping smaller-model local execution first-class. The repository has an opt-in Candle backend verified on the official SmolLM2 checkpoint on CPU, plus separate finite mathematical references. Read [the architecture guide](../../docs/architecture.md), [the pretrained backend guide](../../../docs/pretrained-backend.md), and the actual adapter/configuration before recommending runnable settings. Distributed and MLX integrations are still future work; local execution stays in-process with optional backend dependencies.

Choose the smallest layout that meets the workload and measured performance objective. Explain what is divided, why that relieves the bottleneck, and what communication or complexity it adds. Avoid parameter-count lookup tables presented as capacity guarantees.

## Establish the workload and hardware

Use available configuration and hardware evidence before asking for missing information. Separate known facts from assumptions. A useful plan needs:

- Total/trainable parameters; dense or mixture-of-experts architecture; hidden dimensions, layers, attention heads, and expert count/top-k where applicable.
- Model, gradient, master-weight, and optimizer-state precision; full fine-tuning or LoRA; any quantized/frozen state.
- Prompt/output length distribution, maximum context, effective batch/group size, microbatch size, gradient accumulation, and activation recomputation policy.
- GPU count and usable memory, node layout, fast local interconnect groups, inter-node bandwidth, host memory, and training/inference placement.
- Objective: fit the model, shorten an update, improve usable rollout throughput, or reduce total time to a quality target.

Do not ask for irrelevant dimensions. For a local model fit estimate, prioritize chip/memory, model revision, training mode, precision, and context. If critical facts are missing, give conditional estimates and ask only for facts that change feasibility. Do not silently assume an 80 GB GPU or unlimited laptop memory.

## Budget memory before choosing parallelism

Account for persistent model/training state, activations, communication and export buffers, temporary workspaces, and any colocated inference KV cache. Check peak usage in generation, forward, backward, optimizer update, and publication; their peaks can differ.

This is an illustrative full-training byte budget, not a framework default:

| State | Explicit assumption | Bytes per parameter |
| --- | --- | --- |
| Compute weights | One resident BF16 copy | 2 |
| Gradients | One BF16 gradient buffer | 2 |
| Master weights | Separate FP32 update copy | 4 |
| Adam moments | Two FP32 arrays | 8 |
| Total persistent state | All four allocations coexist | 16 |

Adam keeps two running statistics for each trained parameter, not one. Under these assumptions, seven billion parameters need 112 GB of persistent state before activations or scratch space. Here GB means decimal gigabytes; that is about 104.3 GiB. If gradient storage is FP32, the estimate becomes 18 bytes per parameter, or 126 GB. Some implementations share or omit copies: inspect the actual optimizer rather than adding imaginary buffers or forgetting real ones.

Perfectly sharding the 112 GB state over eight owners gives 14 GB per owner, approximately 13.0 GiB, before transient costs. This calculation is not a promise that the job fits a 16 GB device: gathered layers and activations can exceed the remaining space. Ordinary replicated DP does not divide model state by the replica count. LoRA needs a separate budget for frozen base state and trainable adapters.

Do not divide activations by TP times PP times DP as a generic rule. Replicated data workers each hold their own examples; pipeline schedules retain different numbers of microbatches; attention implementation and recomputation change the peak. Measure the implementation or clearly label an architecture-specific estimate.

## Match the technique to the bottleneck

Read only the relevant backend guide for API and integration details:

| Observed constraint | Candidate change | Tradeoff and reference |
| --- | --- | --- |
| Full training state does not fit | Shard state, adjust trainable parameters, or explicitly offload | Communication, CPU transfers, or a changed training method; [FSDP](../../docs/backends/fsdp.md) |
| A layer is too large or compute-heavy | Tensor parallelism | Frequent communication and smaller matrix operations; [Megatron](../../docs/backends/megatron.md) |
| Model depth needs more devices | Pipeline parallelism | Stage balance and idle pipeline bubbles; [Megatron](../../docs/backends/megatron.md) |
| Long contexts dominate activations | Smaller microbatches, recomputation, sequence/context partitioning | More compute or communication; preserve effective batch and normalization |
| Expert state or routing dominates | Expert placement, EP, and possibly ETP | All-to-all traffic, resident state, and load imbalance; [Megatron](../../docs/backends/megatron.md) |
| A stable array workload needs explicit placement | Device mesh and array sharding | Compiler/layout costs; [JAX](../../docs/backends/jax.md) |
| A smaller model should run locally | Evaluate MLX on the available Apple Silicon memory budget | Local model/kernel support and shared memory pressure; [MLX](../../docs/backends/mlx.md) |

Inactive experts still occupy memory. Active parameter count informs per-token work, not total resident model capacity. Select expert parallelism using both residency and routing cost.

Prefer communication-heavy groups within a fast interconnect domain, but profile instead of declaring cross-node TP always invalid. Likewise, CP has no universal 8K-token threshold: context shape, hidden size, memory, kernels, and network determine its usefulness. Megatron SP partitions selected activations in the TP path; it does not independently divide the model across another set of devices.

## Validate the worker arithmetic and model constraints

For a conventional dense Megatron layout:

```math
\mathrm{DP} = \frac{W}{\mathrm{TP}\,\mathrm{PP}\,\mathrm{CP}}.
```

Here $W$ is total worker ranks; TP, PP, CP, and DP mean tensor, pipeline, context, and data parallel group sizes. With 64 ranks, TP=4, PP=2, CP=2 leaves four data replicas. Each factor must be a positive integer and the product must fit the available ranks.

Expert parallelism reuses ranks rather than automatically adding another independent factor. Under a supported Megatron parallel-folding layout:

```math
\mathrm{EDP} = \frac{W}{\mathrm{PP}\,\mathrm{EP}\,\mathrm{ETP}}.
```

EDP counts replicas of expert shards, EP distributes experts, and ETP splits an expert's tensors. Validate both the dense and expert layouts against the same rank set. On 16 ranks, TP=2, PP=2, CP=1 gives DP=4; EP=4 and ETP=1 gives EDP=2. This is feasible worker arithmetic, not proof a particular model, topology, or library version supports the layout. See [Megatron's guide](../../docs/backends/megatron.md) for the authoritative API references and restrictions.

Check head and tensor-dimension divisibility, experts per group, layer-stage balance, batch/microbatch divisibility, and the selected attention kernel's sequence/packing constraints. The common requirement that sequence length divide by twice CP belongs to particular algorithms; do not apply it universally. Do not apply Megatron's group formulas verbatim to an arbitrary JAX mesh or hybrid FSDP layout.

For ordinary un-packed dense data parallel batching, effective sequences per update equal microbatch sequences per data replica times accumulation steps times DP. CP workers process parts of the same examples and do not multiply this count. Packed variable-length token batches need their own explicit counting and [loss normalization](../../docs/training.md).

## Validate performance without changing the claim

First compare correctness with a smaller or unsharded calculation. Then measure a full generation/training/publication cycle after warm-up, waiting for device completion when timing. Record peak device/host memory, useful tokens, padding, collective time, pipeline idle time, expert imbalance, and transfer cost. Change one major layout choice at a time while keeping the workload and loss weighting comparable.

Propose the hardware checks needed for the claim; do not launch expensive jobs merely because this skill was invoked. Respect the task's existing execution authorization and repository test constraints. A Mac result validates local behavior, not NVIDIA collectives or multi-node throughput. Distinguish an unavailable test from a passing test.

## Deliver an actionable recommendation

Return the proposed layout, worker arithmetic, memory assumptions, hardware mapping, expected bottleneck/tradeoff, and the next measurement that could change the recommendation. Name unsupported or unverified combinations. If the adapter does not exist, provide a design recommendation rather than fabricated CLI flags. Keep explanations useful without the equations and distinguish calculated estimates from measured results.
