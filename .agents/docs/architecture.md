# Dabble engineering guide

Dabble is a Python/PyTorch library for inspectable, composable post-training. Read [the system architecture](../../docs/architecture.md) for responsibility boundaries and [distributed execution](../../docs/distributed.md) for current capabilities. Rust is not a dependency or a production implementation in this repository.

## Find the owner

| Responsibility | Owner |
| --- | --- |
| Advantages, objectives, local optimizer lifecycle | [`src/dabble/train`](../../src/dabble/train/) |
| Official pretrained loading and scoring | [`src/dabble/models`](../../src/dabble/models/) |
| Tokens, masks, policy provenance, completion | [`src/dabble/data`](../../src/dabble/data/) |
| Sampling and local environment interaction | [`src/dabble/generation`](../../src/dabble/generation/) |
| Environment transition contract | [`environments.py`](../../src/dabble/environments.py) |
| Rank layout, collectives, sharding, pipeline stages | [`src/dabble/distributed`](../../src/dabble/distributed/) |
| Runnable training control flow | [`examples`](../../examples/) |
| Independent model reference | [`tests/reference`](../../tests/reference/) |

A rollout is an attempt at a task. Inference chooses actions, an environment verifies them, and training changes the policy using scored attempts. The calling Python recipe owns scheduling. Do not introduce a second model registry, Rust configuration authority, service boundary, or central callback dispatcher for work that ordinary functions can express.

Single-device execution remains in-process. Distributed execution uses torchrun and PyTorch process groups. Keep model tensors and optimizer state inside workers. A future native component must have a substantial implemented use case, such as an expensive verifier or simulator; a future controller service must justify its persistence and placement boundary.

## Task-specific guides

| Task | Guide |
| --- | --- |
| Change learning rules or accumulation | [Training](training.md), [RL foundations](../../docs/rl-foundations.md) |
| Execute the official checkpoint | [Pretrained backend](../../docs/pretrained-backend.md) |
| Add distributed compute | [Distributed execution](../../docs/distributed.md), [FSDP](backends/fsdp.md) |
| Add generation or serving | [Inference](inference.md), [weight synchronization](weight_sync.md) |
| Support another model or precision | [New model support](new_model_support.md) |
| Evaluate another compute stack | [Megatron](backends/megatron.md), [JAX](backends/jax.md), [MLX](backends/mlx.md) |
| Size a GPU allocation | [Parallelism strategy skill](../skills/parallelism-strategies/SKILL.md) |
| Validate a change | [Development](development.md), [testing](testing.md), [CI](ci.md) |

CPU tests establish learning contracts, official-model agreement, and the actual Gloo process groups they run. They do not establish NVIDIA execution, distributed throughput, or held-out quality. Keep implemented behavior, experimental recipes, and measured evidence separate.
