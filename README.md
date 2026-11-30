# Dabble

Minimal, performant, customizable post-training in Python and PyTorch.

Dabble is a library of composable training primitives. Python owns the training loop, generation, losses, model state, and distributed execution. PyTorch, Transformers, and native communication libraries supply model computation. Single-device work runs in-process; distributed work uses `torchrun`. There is no Rust workspace, foreign-function bridge, service requirement, or second production training implementation.

**Current evidence:** the official [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) checkpoint is checked against an independently written Transformers reference for logits, every parameter gradient, and one optimizer update. CPU process groups exercise data parallelism, tensor parallelism, pipeline execution, context attention, and expert dispatch. FSDP2 uses the public PyTorch API but needs live NVIDIA validation. No comparative throughput or held-out quality improvement is claimed.

## Install and run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Select the compute installation explicitly:

```sh
uv sync --locked --extra cpu
# On Linux with NVIDIA hardware:
uv sync --locked --extra cuda
```

The extras are mutually exclusive. The lockfile pins PyTorch 2.10.0 and Transformers 4.57.1. CPU and CUDA packages come from their respective official PyTorch indexes. Rust, Docker, Ray, and external services are not needed for local execution.

Prepare the published checkpoint using [the pretrained guide](docs/pretrained-backend.md), then run:

```sh
uv run --locked --extra cpu python examples/smollm2_rlvr.py \
    --model-dir "$DABBLE_MODEL_DIR" --device cpu
uv run --locked --extra cpu python examples/smollm2_rlvr.py \
    --model-dir "$DABBLE_MODEL_DIR" --device cpu --objective reinforce
```

The example samples one-token actions, verifies answers, computes group-relative advantages, and performs one update. A user-defined objective is an ordinary function. It is a correctness example, not sustained training or a capability benchmark.

## Structure and ownership

| Location | Responsibility |
| --- | --- |
| `src/dabble/train/` | Advantages, per-token objectives, accumulation, optimizer ownership, policy versions |
| `src/dabble/models/` | Published checkpoint loading and token scoring through official model implementations |
| `src/dabble/data/` | Exact token IDs, response masks, trajectory provenance and completion reasons |
| `src/dabble/generation/` | Sampling and bounded local rollout progression |
| `src/dabble/environments.py` | Small local environment protocol and explicit transitions |
| `src/dabble/distributed/` | Rank layouts, process groups, sharding, context/expert exchange, pipeline stages, gradient reduction and LoRA folding |
| `examples/` | Runnable training recipes with visible control flow |
| `tests/reference/` | Independent reference calculations; never imported by production code |

A trainer consumes scored attempts. A generator obtains actions from a model and interacts with an environment. The environment owns verification. The recipe owns the order of these operations. A persistent controller, inference fleet, checkpoint/resume service, and asynchronous rollout queue are future work; they are not hidden requirements of this library.

Rust can be introduced later for a measured CPU bottleneck, a simulator, or an independently useful service. Its interface must serve an implemented use case. It is not a requirement for configuration arithmetic or launching PyTorch workers.

## Distributed execution

[The distributed guide](docs/distributed.md) describes the working primitives, ownership rules, recipes, and support limits. Model tensors stay inside PyTorch workers. Use the native `DistributedDataParallel`, `PipelineStage`, and schedule interfaces directly; Dabble supplies model partitioning and scientific contracts around them.

```sh
TORCHELASTIC_ENABLE_FILE_TIMER=1 OMP_NUM_THREADS=2 \
uv run --locked --extra cpu torchrun \
    --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 --local-addr=127.0.0.1 \
    --nnodes=1 --nproc-per-node=2 --max-restarts=0 \
    examples/distributed_update.py --model-dir "$DABBLE_MODEL_DIR" \
    --device cpu --mode pipeline
```

The worker runtime requires explicit collective and job deadlines and disables automatic restart. Failed optimizer outcomes require explicit recovery. The example is a small supervised update; the same partitioned model operations can be composed with other objectives.

## Focused validation

Run the checks affected by a change, using the ownership map in [testing](.agents/docs/testing.md):

```sh
uv run --locked --extra cpu ruff check src tests examples
uv run --locked --extra cpu ruff format --check src tests examples
uv run --locked --extra cpu pytest tests/test_learning.py tests/test_rollouts.py tests/test_update.py
uv run --locked --extra cpu pytest tests/test_distributed.py
```

Official-model tests are explicitly invoked after preparing the checkpoint and reference artifacts. Their fixture requirements, numerical tolerances, and CPU/distributed evidence are documented in [the pretrained guide](docs/pretrained-backend.md). The [finite experiment](examples/finite_rlvr.py) remains separate from model validation.

Read [architecture](docs/architecture.md), [RL foundations](docs/rl-foundations.md), [reference results](docs/reference-results.md), and [the engineering guide](.agents/docs/architecture.md) for the design, mathematics, and evidence. The [research plan](docs/research-plan.md) distinguishes implemented foundations from future experiments.
