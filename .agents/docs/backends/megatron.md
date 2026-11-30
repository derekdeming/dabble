# Megatron: distribute model computation

Megatron is a future Dabble backend target for large NVIDIA GPU workloads. Its value is explicit control over how model computation and state are divided across devices. That control enables large dense and mixture-of-experts models, while increasing the number of layout, communication, and model-conversion decisions that must be correct. Dabble does not implement a Megatron adapter. Its current [distributed module](../../../src/dabble/distributed/) implements tensor, context, expert, and pipeline primitives directly through PyTorch; those should not be described as a Megatron backend.

Megatron Core supplies model/distributed compute components. Megatron Bridge provides model integration and weight conversion facilities. Use their supported APIs inside a compute adapter; keep Dabble's controller, environments, and learning definitions outside them. Consult the [Bridge parallelism guide](https://docs.nvidia.com/nemo/megatron-bridge/latest/parallelisms.html) for API details, and verify the selected pinned release before adding configuration.

## What gets split

| Method | Plain-language mechanism | Benefit and cost |
| --- | --- | --- |
| Data parallelism (DP) | Different workers process different examples and combine gradients | More examples per step; replicated state unless separately sharded |
| Tensor parallelism (TP) | Several GPUs compute pieces of a layer | Fits larger layers; frequent communication can dominate small pieces |
| Pipeline parallelism (PP) | Different stages own different layers | Spreads model depth; stages can wait idle for work or gradients |
| Sequence parallelism (SP) | In Megatron's TP path, distribute selected sequence-wise activations, such as normalization inputs | Saves activation memory; is not independent whole-model parallelism |
| Context parallelism (CP) | Split one sequence's work across GPUs, exchanging attention information | Supports larger contexts; adds communication and kernel/layout constraints |
| Expert parallelism (EP) | Put different mixture-of-experts modules on different GPUs | Spreads expert state; token routing causes communication and possible imbalance |
| Expert tensor parallelism (ETP) | Split computation within an expert | Fits a large expert; smaller matrix operations can lose efficiency |

An **expert** is a learned subnetwork. A router sends each token to a subset of experts. Fewer active experts reduce work per token, but inactive expert weights still need storage. Size memory using all resident parameters and optimizer state, not just the advertised active parameter count.

## Count workers before proposing a layout

A **rank** is one participant in a distributed group. For the ordinary dense layout, let $W$ be total ranks; TP, PP, CP, and DP are the corresponding group sizes:

```math
W = \mathrm{TP}\,\mathrm{PP}\,\mathrm{CP}\,\mathrm{DP}.
```

For example, 64 ranks with TP=4, PP=2, and CP=2 leave DP=4. Every group size must fit the actual rank arrangement; a fractional replica count is invalid. Model dimensions, attention heads, sequence packing, and layer distribution impose additional constraints.

Experts do not generally add another independent multiplier to that dense equation. Under Megatron's documented **parallel folding**, the same ranks are reorganized for attention and expert computation. With EDP denoting replicas of expert shards, the expert layout instead satisfies

```math
W = \mathrm{PP}\,\mathrm{EP}\,\mathrm{ETP}\,\mathrm{EDP}.
```

Both descriptions must fit the same hardware. A 64-rank layout cannot use PP=4 and EP=32 even with ETP=1: it already requires at least 128 ranks. Do not fix this by silently changing a parallelism degree. Older or restricted layouts can impose tighter coupling; inspect the pinned implementation's process groups. NVIDIA describes the distinction in [MoE parallel folding](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html#moe-parallel-folding).

## Choose a bottleneck-driven layout

Keep communication-heavy groups within fast interconnect domains where practical. TP within a node is a useful starting point, not a physical law: inter-node viability depends on the actual fabric, matrix sizes, and overlap. PP can span nodes, but slow links and unbalanced stages still matter. A **pipeline bubble** is time a stage waits because no useful microbatch is ready. More microbatches or interleaving can reduce it while increasing scheduling complexity and sometimes memory.

CP is a response to measured context compute/memory pressure, not a universal switch at 8,000 tokens. Megatron SP usually accompanies TP greater than one; Dabble does not auto-enable sequence parallelism; each activation placement must be explicit. Sequence divisibility requirements depend on the selected CP attention algorithm, packing, and library version. Verify those exact constraints rather than treating one kernel's rule as universal.

The [parallelism skill](../../skills/parallelism-strategies/SKILL.md) supplies the memory and topology workflow. Profile a complete training/publication cycle; a good training layout may be expensive to export into a different serving layout.

## Model conversion and correctness

Checkpoint tensors may use different names, transposes, fused projections, expert ordering, or tied storage than the executable model. One model-mapping owner should validate complete coverage and the inverse export where required. A shape match alone cannot detect every swapped attention head or expert. Compare fixed-token logits, then gradients and a real update, before claiming support.

Full fine-tuning, LoRA, and quantized training are distinct capabilities. Add each with its own numerical and publication checks. Prefer a supported dependency extension or a deliberate version update over runtime patches, source-text rewriting, or private-method overrides. If a required capability is absent, identify the upstream gap and proposed scope rather than accumulate hidden compatibility paths.

Use [new model support](../new_model_support.md) for acceptance gates and [weight synchronization](../weight_sync.md) for publication. Live multi-GPU and multi-node evidence is required for distributed claims; local reference checks remain useful for the learning semantics.
