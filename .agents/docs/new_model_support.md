# Adding model support

Supporting a model means more than loading its weights or generating a plausible sentence. For post-training, Dabble must generate traceable samples, compute correct gradients, commit updates, publish the resulting policy, and recover according to a declared contract. A model can support inference before it supports training, and one training mode before another.

The target includes distributed FSDP, Megatron, and JAX execution plus useful local smaller-model execution, with MLX under evaluation. The [Python/PyTorch backend](../../docs/pretrained-backend.md) loads official SmolLM2 weights and has independently calculated CPU forward, gradient, and update checks, plus actual CPU process-group comparisons. The stages below guide additional models and capabilities; CPU process-group evidence establishes only the tested layouts, not CUDA/NCCL or other model families.

## Define the supported capability

Record the model/checkpoint revision, tokenizer and chat-template revision, architecture, precision, intended context, training mode, backend, and hardware layout. A **chat template** converts structured messages into the exact token sequence expected by a model. Changing it can change behavior even when weights are identical.

State which capabilities the change adds: inference, full fine-tuning, LoRA, a particular distributed layout, quantization, or recovery. Each has distinct validation. Adding one model does not require implementing every backend at once, but shared scientific contracts must stay portable. Unsupported combinations should be explicit errors, not implicit conversions or reduced-capability execution.

Prefer supported model-library implementations and direct extension points. If a needed kernel or model mapping is missing, identify that gap and fix its owner. Do not build a layer of monkey patches, source-text substitution, or parallel legacy model loaders.

## Establish model and token identity

Start with exact input token IDs, attention masks, positions, special tokens, and output vocabulary ordering. Validate tensor names, shapes, dtypes, tied weights, fused projections, and expert ordering. Define one mapping owner for loading and export; a second independent mapping is another opportunity for silent divergence.

Use published pretrained weights and the official model implementation as the independent reference. A smaller official model or a slice of its published weights can cover every relevant layer pattern for focused checks; do not substitute a custom random-weight transformer. A hybrid model might alternate attention and another sequence mechanism; testing only its attention layers misses half the architecture. Preserve meaningful head, expert, positional, and vocabulary settings. Document where a slice differs from the full model and verify the full target model before claiming support. The current CPU CI checks the complete SmolLM2-135M checkpoint; larger models may need separate hardware jobs.

Compare fixed-token logits and selected-token log probabilities against an independently assembled reference using matching inputs and precision. Both current paths use the official Transformers model; the independent calculation verifies Dabble batching, loss, and partitioning rather than reimplementing the model. **Logits** are the scores from which token probabilities are computed. A plausible generated answer is weak evidence because many different logits can produce readable text. Establish numerical tolerances and report the observed errors, including worst cases.

## Prove an update, not just a forward pass

A **forward pass** computes outputs. A **backward pass** computes how weights affect a chosen loss. Verify both, then one optimizer step on the same small batch as the reference. Check sampled-token alignment, prompt/padding/tool masks, gradient finiteness, and reduction over tokens/responses.

For distributed execution, compare the complete update with the equivalent single-device batch before tuning performance. Exercise the actual TP/PP/CP/EP or sharding layout being claimed, not merely a one-rank import. Use [the parallelism skill](../skills/parallelism-strategies/SKILL.md) to check feasibility and process-group assumptions.

LoRA needs separate checks for target modules, rank/scaling, frozen base weights, and adapter export. Quantized training needs separate precision and kernel checks. A successful full-precision step does not establish either capability.

## Close the generation-to-learning loop

Run a synchronous RLVR loop with a verifier whose scoring rule is inspectable. Preserve the actual sampling distribution, fixed behavior probabilities, and complete policy-version provenance. After updating, publish weights and check that inference now reports and computes with the intended version. Verify failure behavior for missing tensors and stale caches.

Use a learnable small task to diagnose the loop and a separate held-out evaluation to assess usefulness. Rising reward on training data may reflect memorization, reward shortcuts, or altered response length. A saturated benchmark may offer no learning signal at all. Inspect loss/gradient diagnostics and verifier behavior rather than require a particular benchmark to rise after an arbitrary number of steps.

Record model/config revisions, seeds, sampling rules, tokens, verifier calls, memory, and wall time. Choose existing logging tools only if they meet the task; external accounts and publishing model slices are not prerequisites for local numerical validation.

## Recovery and scale

Before introducing a checkpoint format, review its persistent contract and obtain confirmation. A training checkpoint needs model/optimizer state, random state, data position, and consumed update/work identities; an inference export alone cannot resume the same training process.

Compare a continuous run with an interrupted/resumed run at a meaningful update boundary. State the numerical tolerance and expected stochastic behavior. Inject worker loss and uncertain optimizer outcomes. Recovery must not silently apply a batch twice, resume partial model state, or substitute another backend.

Then measure a representative full-model workload, followed by the distributed layout and context sizes to be supported. Profile generation, verification, backward/update, transfer, and idle time. Introduce optimizations one at a time against a fixed baseline; quantization or a faster sampler can change the data distribution and therefore the learning comparison.

## Publish a precise support statement

Document exactly which model/backend/precision/layout combinations ran, what numerical checks passed, what hardware was used, and what remains unvalidated. Link the runnable configuration to its implementation and keep measured results separate from the recipe. A completed stage supports its specific claim; it does not imply universal model or production readiness. See [testing](testing.md), [inference](inference.md), and [weight synchronization](weight_sync.md) for the shared contracts.
