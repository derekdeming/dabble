# Distributed computation

Dabble's distributed module is a collection of Python/PyTorch primitives. A recipe selects a layout, transforms the model, chooses its loss normalization, and executes native PyTorch schedules. There is no custom launcher, Rust planning protocol, implicit backend switch, or automatic optimizer retry.

## Implemented capabilities and evidence

| Capability | Owner | Evidence and limits |
| --- | --- | --- |
| Dense and folded expert layouts | `layout.py` | Positive degrees, consistent worker arithmetic, complete layer partitions |
| Meshes, rank agreement, lifecycle | `runtime.py` | Actual Gloo groups, configuration agreement, worker failure and job-deadline termination |
| Replicated data parallelism | Native `DistributedDataParallel` | Two-process official SmolLM2 logits, all gradients, and update parity |
| FSDP2 and hybrid state sharding | `fsdp.py` | Public `fully_shard`, explicit precision/resharding/offload; live CUDA validation remains required |
| Tensor parallelism | `tensor_parallel.py` | Three-process official SmolLM2 output, all-gradient, and update parity |
| Expert tensor parallelism | `shard_expert_mlps` | Two-process output, gradient, and update parity on an MLP from the published checkpoint |
| Context parallel attention | `context_parallel.py` | Two-process causal and packed-document attention, grouped-query heads, and backward agreement against unpartitioned SDPA |
| Expert routing and dispatch | `expert_parallel.py` | Differentiable variable-size all-to-all, router/input/expert gradients, empty expert destinations, coordinated capacity rejection |
| Pipeline execution | `pipeline_parallel.py` plus native `PipelineStage`/`Schedule1F1B` | Two-stage official-model logits, gradients, tied embeddings, and one update |
| Gradient synchronization and loss weighting | `gradients.py` | Bounded communication buckets, staged commit, invalid-gradient rejection, unequal token counts |
| LoRA weight folding | `lora.py` | Scalar and batched expert matrices, explicit scale, finite destination checks, no input mutation |
| Local topology inspection | `topology.py` | Public CUDA properties and peer-access queries; requires NVIDIA hardware and does not infer link bandwidth |

These are specific primitives and model checks, not a claim that every combination is supported. The full-model adapter currently covers the official Llama implementation used by SmolLM2. Expert dispatch accepts existing local expert modules and caller-owned routing; it does not advertise a roster of validated MoE architectures. Hybrid recurrent/attention models, quantized experts, DeepEP acceleration, and arbitrary combinations of all parallelism modes need their own model integration and numerical evidence.

## Layout and ownership

`Parallelism` describes a dense mesh in `pipeline, replica, shard, context, tensor` order. Its worker count is the product of those degrees. Expert computation folds the same stage-local ranks into `expert_replica, expert, expert_tensor` dimensions; it does not multiply the dense worker count. Both shapes must fit exactly.

The state mesh combines data shards and context ranks into `state_shard`, with an outer replica dimension for hybrid sharding. Context ranks contribute different pieces of an example. They do not count as independent data replicas. A shape that fits is only worker arithmetic; model dimensions and gradient ownership still need validation.

Global ranks follow torchrun's allocation. `LOCAL_RANK` selects the CUDA device explicitly. Device visibility, host placement, and rendezvous are launch configuration. `inspect_cuda_topology()` reports observed peer access; NCCL selects its transport. Peer access alone does not prove NVLink connectivity or bandwidth, and Dabble does not guess a topology or rewrite the user's layout.

## Lifecycle and deadlines

Construct `Runtime(layout, device=..., limits=Limits(...), run_id=...)` on every rank. It validates the torchrun allocation, agrees on the layout and deadlines, and creates process groups in the same order everywhere. Identical memberships are reused across meshes. Each group receives the configured collective timeout.

Enable `TORCHELASTIC_ENABLE_FILE_TIMER=1`. The runtime arms PyTorch's elastic watchdog before initializing groups and keeps it armed through teardown. The watchdog uses SIGTERM so its agent can terminate and reap every sibling, including workers whose timers have not yet expired. A stuck worker becomes eligible for termination when the job deadline expires; watchdog polling and torchrun's shutdown grace add latency. Torchrun owns signal escalation and reaping. Run with `--max-restarts=0`: an optimizer failure or timeout can leave an uncertain update, so restarting without a recovery protocol is forbidden.

Worker deadlines begin inside the worker. Bound rendezvous separately with torchrun's rendezvous configuration and use a scheduler/job deadline when submitting remotely. This library has no remote job submission API and does not claim cluster-wide transactional shutdown after a network partition.

## Run a small distributed update

Prepare the official checkpoint using [the pretrained guide](pretrained-backend.md). The example selects one parallelism mode explicitly and performs a supervised update using ordinary Python loss code.

```sh
TORCHELASTIC_ENABLE_FILE_TIMER=1 OMP_NUM_THREADS=2 \
uv run --locked --extra cpu torchrun \
    --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 --local-addr=127.0.0.1 \
    --rdzv-conf join_timeout=60,last_call_timeout=5,close_timeout=10 \
    --nnodes=1 --nproc-per-node=2 --max-restarts=0 \
    examples/distributed_update.py --model-dir "$DABBLE_MODEL_DIR" \
    --device cpu --mode pipeline --collective-seconds 60 --job-seconds 300
```

Choose `--mode data` for two data replicas. For SmolLM2 attention tensor parallelism, use `--mode tensor` and `--nproc-per-node=3`: its nine query heads and three key/value heads cannot be evenly divided over two ranks. There is no automatic degree adjustment.

On a Linux NVIDIA machine, explicitly install the CUDA extra, change the command to `--extra cuda --device cuda`, and select `--mode fsdp` to exercise FSDP2. This is a runnable hardware recipe, not a recorded GPU result. Multi-node launch needs a shared reachable rendezvous endpoint and the correct node allocation; loopback addresses are only for local tests.

The loader reads a complete published checkpoint into host memory before partitioning. Pipeline stages retain only owned layers, embeddings on the first stage, and normalization/output projection on the last. Discard the full model before device transfer. Large-model initialization that exceeds host memory requires a separately validated loading design.

## Scientific correctness

**Pipeline:** native schedules operate on fixed microbatch shapes. The recipe scales each microbatch loss by its fraction of the complete response batch and disables the schedule's additional gradient division. Tied embedding/output weights have two stage-local contributions; sum them over the endpoint group before either optimizer changes its copy. Dabble does not untie the model silently.

**Context:** attention trades sequence shards for head shards with differentiable all-to-all, executes native SDPA, then reverses the exchange. Absolute positions must be sharded consistently by the caller. Packed documents are explicitly isolated and padding is excluded. The packed mask is dense and has quadratic sequence memory cost; this is not an optimized long-context packing kernel.

**Experts:** the router remains caller-owned. Selection bias affects which experts are chosen, while routing weights use the actual probabilities. Dispatch sends tokens to their declared owners and restores source order before combining outputs. Empty destinations still participate in backward. Token capacity is checked collectively before payload transfer; overflow never drops tokens. Expert parameters that are replicated across groups need an explicit reduction over the corresponding expert-replica group.

**Gradients:** state who already reduces each parameter. Do not reduce FSDP/DDP gradients a second time. `reduce_gradients` stages all candidate gradients within a caller-provided memory budget, transfers bounded buckets, checks finiteness, then replaces local gradients. Gradient clipping requires explicit duplicate-ownership accounting. Token-average loss and response-average loss are different objectives; neither is an implicit default for the other.

**LoRA:** folding returns `W + scale * (B @ A)` without mutating the base or adapters. The caller supplies the complete scale once. This utility does not establish end-to-end LoRA training, quantized folding, or serving publication.

## Validation

[The tests](../tests/test_distributed.py) run real CPU process groups for attention, expert exchange, gradients, capacity rejection, and supervised failure/deadline behavior. [Pretrained partition checks](../tests/test_distributed_pretrained.py) compare actual DDP, tensor, pipeline, and expert-tensor calculations with an independent official-model reference.

PyTorch is pinned to 2.10.0. The prior 2.9.1 pipeline startup handshake sent an integer tensor into a float receive buffer and failed on Gloo; the selected release contains the upstream fix. No runtime patch or alternate execution path is installed.

Before claiming GPU or multi-node support, run fixed-token forward/backward/update comparisons on the actual hardware and layouts, then measure memory, collective time, initialization, and a full training cycle. CPU/Gloo correctness is valuable evidence but does not establish NCCL behavior or performance. Checkpoint/resume and inference weight publication remain separate future contracts.
