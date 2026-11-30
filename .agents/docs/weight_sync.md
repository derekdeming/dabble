# Weight synchronization

Training changes a model's weights; inference must use the intended complete version when generating the next attempts. Weight synchronization is therefore both a data-transfer problem and a publication protocol. Fast transfer is useful only if a receiver cannot accidentally sample from a mixture of versions.

This guide defines a future serving-publication contract. The current Python [Trainer](../../src/dabble/train/update.py) advances its local policy version only after a successful native optimizer step. An optimizer failure poisons the trainer because partial mutation is possible. There is no receiver fleet, training-checkpoint store, or publication manifest format. Published model checkpoints are input, not resumable Dabble training state.

Collectives used for distributed training and tied pipeline gradients are implemented separately in [distributed](../../src/dabble/distributed/). Those operations do not constitute a serving-publication protocol. Future publication and checkpoint tensor handling belong to the Python compute backend; a separate controller would exchange identities/status, not reinterpret model tensors.

## Ownership and the smallest complete protocol

The trainer owns committed weights. A compute adapter maps its local tensor layout into the receiver's required layout. A transfer implementation moves bounded chunks. The controller owns publication readiness and which versions can receive requests. Keep one owner for model mapping; do not repeat tensor-name and sharding interpretation in a router, trainer, and receiver.

Start with synchronous publication and an explicit receiver set:

1. **Identify the update.** Name the run, model, committed version, transfer attempt, and required receivers. Validate their capabilities and the tensor inventory before mutation.
2. **Quiesce generation.** Stop admission and finish or explicitly cancel existing requests. Wait for device work to complete; an empty HTTP queue is insufficient.
3. **Transfer.** Stream a consistent snapshot with declared names, global shapes, dtypes, shard ownership, and integrity checks. Bound staging buffers and in-flight chunks. Do not gather the whole model onto a controller.
4. **Validate and prepare.** Every required receiver verifies complete coverage, finishes required repacking/device work, and invalidates caches derived from the old weights. A transfer receipt alone is not readiness.
5. **Commit publication.** Record the authoritative version and acknowledgements before routing new requests. The required set must not shrink silently after a failed worker.

An inference worker may update in place while it is unavailable, avoiding a second full model copy. This reduces memory at the cost of making that worker unusable after a partial failure until explicit recovery completes. If a backend stages a complete second model, budget the extra peak memory. Both implementations must satisfy the same visible rule: only complete committed versions serve requests.

Publication is not a magic distributed atomic assignment. The coordinator's decision and workers' acknowledgements can become separated by a failure. On uncertainty, keep affected workers unavailable and reconcile the named attempt/version. Recovery and coordinator persistence need their own reviewed contract before implementation. A retry of an idempotent version load is different from retrying an optimizer step that may already have modified training state.

## Choose a transport explicitly

| Mechanism | Why use it | Constraints and costs |
| --- | --- | --- |
| NCCL GPU collectives | Established GPU-to-GPU communication across a compatible worker group | All required ranks must enter compatible collectives; group setup, ordering, and network topology matter |
| CUDA interprocess memory sharing | Share device allocations between compatible processes on a host | Allocation lifetime, device/driver support, synchronization, and receiver copies still matter; this is not an inter-node transport |
| Shared storage or object storage | Decouple clusters without a shared collective fabric | Adds upload/download and storage latency, integrity checks, retention, and publication ordering |
| Direct shard transfer | Send each receiver only the slices it needs | Requires explicit ownership/layout planning and progress accounting; greater implementation complexity |

CUDA IPC is a locality mechanism, not a requirement that trainer and receiver always occupy the identical GPU. Support depends on the concrete allocation and device arrangement. Neither IPC nor a reusable packed buffer eliminates ownership: a producer must not overwrite or free bytes while a consumer still reads them.

Prefer direct framework transfer APIs before building a custom transport. [NCCL's collective documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) describes coordinated rank participation, and [vLLM's weight-transfer interface](https://docs.vllm.ai/en/latest/training/weight_updates/) separates tensor sources from transfer engines. Pin and validate the chosen API; do not depend on undocumented worker patches or assume a health response proves reload success.

## Bound the work, including failure paths

Streaming only saves memory when the source releases consumed tensors and the receiver bounds staged data. Account for model export gathers, conversion scratch, transfer buffers, quantization scales, receiver repacking, and any resident KV cache. Delegating chunking to a library does not remove Dabble's responsibility to configure and verify the memory limit.

Every rank needed to assemble a shard must participate even if only one rank transmits externally. Inconsistent collective order can hang the group. Use operation deadlines, progress monitoring, bounded fan-out, cancellation, and supervised worker teardown. If a collective cannot be safely cancelled, terminate and reconstruct its worker group rather than leave it running against reused state.

A timed-out transfer has an uncertain outcome until reconciled. Do not automatically resume the previous policy, pick another transport, skip missing tensors, or route around a required replica. Surface a typed failure with run/version/phase identifiers and leave partial receivers unavailable. Diagnostics should identify the missing tensor or stalled rank without logging weights or secrets.

## Layout, adapters, and precision

Training and serving may shard tensors differently. Define exactly how fused projections, expert ownership, tied weights, and dtypes map between them. Validate the declared metadata against the stream actually sent, including duplicate and missing names. A version label cannot compensate for a wrong mapping.

**LoRA** trains smaller low-rank adapter matrices over a base model. Adapter-only transfer reduces bytes but requires the base model revision, target modules, scaling rule, and adapter version to agree. A receiver that applies a scaling factor twice has loaded a different model. Full-model and adapter publication should share lifecycle ownership while retaining distinct typed payload contracts.

Quantized weights also require their scales and layout metadata. Fewer bits can reduce transfer and serving cost but change probabilities. Establish an unquantized numerical baseline before measuring the quality/cost tradeoff. A smaller numerical weight update does not necessarily produce a small compressed byte delta; floating-point bit changes can compress poorly. Defer delta formats until measurements justify their base-version, replay, integrity, and recovery complexity. Any persistent format requires separate confirmation.

## Acceptance evidence

Check complete and incomplete transfers, duplicate attempts, receiver loss, version mismatch, and producer buffer lifetime. Compare fixed-token log probabilities before and after a known update in both training and inference. Verify that stale caches cannot survive publication and that a failed receiver stays unavailable. CPU protocol tests can establish ordering, but live GPU and multi-node tests are required for allocation lifetimes, collective behavior, peak memory, and measured transfer latency.
