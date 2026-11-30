# FSDP: distribute training state

Fully Sharded Data Parallel (FSDP) training is implemented as an explicit Python adapter around the public PyTorch FSDP2 API. It addresses a basic limit: training stores more than the model's weights, and the complete training state may not fit on one GPU. The [adapter](../../../src/dabble/distributed/fsdp.py) accepts explicit block ownership, a one- or two-dimensional CUDA mesh, mixed-precision policy, resharding, and CPU offload. It requires live NVIDIA validation; CPU tests do not exercise its device operations.

## How it works

Ordinary **data parallelism** gives workers different examples while each keeps a copy of the model. They combine gradients so their copies take the same update. FSDP additionally divides persistent parameters, gradients, and optimizer state across workers. Each worker owns a **shard**, meaning a portion of that state.

For a layer to run, workers assemble its required weights using an **all-gather**: each participant contributes its shard and receives the combined data. During backward, a **reduce-scatter** combines gradient contributions and gives each participant its owned portion. Smaller persistent storage is exchanged for repeated communication. See [PyTorch's FSDP2 contract](https://docs.pytorch.org/docs/2.10/distributed.fsdp.fully_shard.html).

Dabble uses FSDP2's `fully_shard` and explicit device meshes, and creates the optimizer after sharding. Keep its tensors and process groups inside the adapter. Do not describe FSDP1's `FULL_SHARD` or `NO_SHARD` enum values as FSDP2 configuration. A one-worker run is an explicit layout, not an automatic fallback when distributed setup fails.

## Memory: storage is only part of the peak

Let $P$ be the number of parameters, $b$ the bytes of persistent training state per parameter for the chosen optimizer/precision, and $S$ the number of workers that shard that state. The idealized per-worker storage is

```math
M_{\mathrm{state}} \approx \frac{P b}{S}.
```

In words, divide the state among its owners. This does not divide every allocation in the program. The largest gathered layer, saved intermediate values, communication buffers, and temporary optimizer allocations still contribute to peak memory. **Activations** are intermediate model values needed to compute gradients; **recomputation** discards some and calculates them again later, saving memory at a compute cost.

The [parallelism skill](../../skills/parallelism-strategies/SKILL.md) contains an explicit byte budget. Do not assume a universal bytes-per-parameter constant: master weights, gradient precision, optimizer state, frozen parameters, and temporary casts change it. Measure peaks during forward, backward, update, and weight publication separately.

Choose sharding boundaries near meaningful model blocks. One enormous group may require a large transient all-gather; very small groups can pay excessive communication latency. Prefetching can overlap communication with computation, but makes additional weights resident sooner. Tune it against measured memory headroom and step time.

## Hybrid sharding and topology

Hybrid sharding uses one device-mesh dimension to shard state and another to replicate shard groups. For example, two nodes with eight GPUs each can shard within each node and synchronize replicated groups across nodes. The persistent state is divided by eight in this layout, not sixteen. The advantage is keeping frequent gathers on a fast local interconnect; the cost is more replicated state and cross-group gradient synchronization.

FSDP itself is a data-parallel sharding technique. It can be composed with tensor parallelism when supported by the model and library. It is incorrect to treat tensor parallelism as impossible simply because the training adapter uses FSDP. Such composition still needs a tested mesh, parameter ownership, and reduction contract.

## Offload and precision

**CPU offload** moves state into host memory to free GPU memory. FSDP2's `CPUOffloadPolicy` covers parameters, gradients, and optimizer state, with the optimizer step on CPU; it is not merely an optimizer-state toggle. Host transfers and CPU work may dominate the step. Offloading a whole trainer between training and inference phases is a separate scheduling decision. Verify the exact policy in the [FSDP2 API](https://docs.pytorch.org/docs/2.10/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.CPUOffloadPolicy).

Record parameter storage, compute, gradient reduction, and optimizer dtypes separately. BF16 compute with FP32 accumulation can trade memory/bandwidth for numerical stability, but a BF16 flag alone does not specify all those choices. LoRA reduces trainable state while leaving the base model and many activations resident; measure its complete budget rather than counting adapter weights alone.

## Integration and acceptance

Reuse Dabble's task, loss, and [publication contracts](../weight_sync.md). The adapter owns sharding, autograd, collective order, and tensor export. Match a single-device update on identical data before measuring scale. Test gradient accumulation with unequal valid-token counts, tied/frozen parameters, and the chosen precision policy. Exercise multi-node behavior on real hardware; a Mac CPU check cannot validate NCCL or CUDA memory peaks. No GPU recipe in this guide is a measured Dabble result.
