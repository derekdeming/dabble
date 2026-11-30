# MLX: local models on Apple Silicon

Local execution of smaller models is a first-class Dabble goal alongside distributed NVIDIA GPU training. The existing Candle backend already trains official pretrained weights on CPU; MLX is a candidate for Apple Silicon acceleration. This page is an evaluation plan; Dabble does not yet contain an MLX adapter or measured MLX results.

## Why consider it

MLX provides array operations, automatic differentiation, and CPU/GPU execution for Apple Silicon. Its Python and C++ APIs offer possible integration surfaces. [The MLX project](https://ml-explore.github.io/mlx/build/html/index.html) documents those capabilities; their availability does not establish a stable Rust binding or support for every model architecture.

Apple Silicon uses **unified memory**: CPU and GPU share the physical memory pool. MLX can use arrays across these devices without the explicit host-to-device copies typical of a discrete GPU. This simplifies some data movement, but does not remove synchronization or allocation costs. Model state also competes with the operating system and other applications. [MLX's unified-memory guide](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html) explains the execution model.

The practical benefit is a short local cycle: generate attempts, inspect scores, change the objective, and run another small update without reserving a cluster. The tradeoff is a different kernel/runtime stack and a finite laptop memory budget. Local performance cannot predict multi-node NVIDIA scaling.

## Reuse models, keep one learning contract

[MLX LM](https://github.com/ml-explore/mlx-lm) provides model loading, generation, quantization, and fine-tuning facilities. Evaluate supported model implementations before writing another transformer stack. Existing generation or fine-tuning support is only a starting point: Dabble still needs exact sampled-token probabilities, a differentiable selected-token loss, explicit optimizer ownership, and complete model-version publication for RL.

Choose a small supported model that fits both inference and training state, using a fixed checkpoint and tokenizer revision. Check an unquantized path first where feasible. Full fine-tuning trains the model's weights; LoRA trains smaller added matrices and can reduce optimizer/gradient memory. Neither removes base-model or activation memory. A quantized model that fits for generation may still be too large to train.

Keep the Rust controller and scientific contracts shared with other backends, and preserve in-process single-device execution. Evaluate MLX's supported C++ surface and a focused Rust integration against the existing Candle path. Binding ownership and errors need explicit contracts; do not introduce a Python worker or service merely to run locally. Any future process boundary must be justified by a concrete isolation or placement requirement. Avoid creating a general foreign-function wrapper before a working local model path shows what is needed.

Even inside a single process, publication needs a clear phase boundary: finish generation, complete the update, invalidate model-dependent caches, and advance the version. Do not let generation read tensors while an optimizer mutates them.

## Measure real execution

MLX uses lazy evaluation: constructing a calculation does not necessarily execute it. Force the required evaluation/device completion when measuring a step and before reporting an update committed. Separate graph construction/compilation from steady-state time, and observe peak memory rather than counting model weights alone. See [MLX lazy evaluation](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html).

Measure prompt processing, decode, backward/update, and the full generation-to-update cycle. Record the Mac chip, available memory, model revision, precision, context length, batch/group sizes, and actual completion timing. Track system memory pressure and thermal effects during longer runs; an initially fast sample is not evidence of sustained throughput.

MLX also has [distributed communication facilities](https://ml-explore.github.io/mlx/build/html/usage/distributed.html). Those deserve separate evaluation if multiple-Mac execution becomes a concrete requirement; they do not replace the target NVIDIA backend work or prove parity with its interconnect and collective behavior.

## Acceptance for a useful local backend

First verify tokenizer identity and fixed-token log probabilities. Check gradients and one optimizer update against an independent small-model calculation, then run a complete local RLVR loop with correct versioning and invalid-update handling. Compare full fine-tuning and LoRA only where each is implemented and validated. Quantization should have its own numerical and quality checks.

Report useful training work, memory, and held-out behavior separately from the existing finite experiment. Keep CPU-only contract checks available on machines without MLX. Selecting MLX must be explicit; an unavailable device or unsupported model must not silently switch execution to a different backend. See [new model support](../new_model_support.md) for the shared progression.
