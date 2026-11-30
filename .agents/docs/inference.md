# Inference

Inference runs a model to choose its next action. In post-training, generated actions become training data, so the inference engine is part of the learning contract. A fast service that reports probabilities for a different sampler can produce incorrect updates.

The target includes distributed NVIDIA serving and local execution of smaller models. [`Policy::sample`](../../crates/dabble-core/src/trajectory.rs) remains a synchronous local interface with [`TabularPolicy`](../../crates/dabble-lab/src/policy.rs) as its finite implementation. The opt-in Candle backend separately exposes [`TokenSampler` and `token_log_probabilities`](../../crates/dabble-train/src/backends/candle/sampling.rs) over the official pretrained model. Sampling and differentiable scoring share the temperature transform without top-k/top-p filtering; the sampler records its normalized behavior probability and policy version. `TokenSampler` prepares one vocabulary row on the host and reuses its distribution for independent draws from the same context and policy version. Rebuild it when context, temperature, or weights change. It has no persistent KV cache or optimized generation loop. HTTP serving, routing, and GPU inference remain future work.

## Preserve what actually happened

A future generation request needs task/trajectory identity, exact input token IDs, model and tokenizer revisions, a requested policy version, sampling rules, and token/time budgets. Its result must identify the version actually used, sampled token IDs, their actual behavior log probabilities, and why generation ended. These are contract requirements, not a proposed wire schema.

**Tokenization** converts text into model vocabulary IDs. Decode-and-reencode can change those IDs, so training must use the original sampled sequence. **Temperature** changes how concentrated probabilities are. **Top-k/top-p filtering** removes candidates and renormalizes the remainder. A raw model probability before those operations is not necessarily the probability that generated the token.

For example, suppose three tokens have probabilities 0.6, 0.3, and 0.1. Keeping only the first two changes their sampling probabilities to two-thirds and one-third. Reporting 0.6 for a sampled first token would describe a different distribution. Capture the sampling settings as well as processed probabilities so the trainer can interpret the data.

Probability correction cannot repair missing support: if filtering gives a token zero chance of being sampled, samples from that distribution cannot estimate its contribution to an unrestricted target objective. Establish a matching sampling/scoring baseline before introducing truncated sampling or off-policy methods. Eager execution and compiled execution both need numerical validation; disabling compilation is not a proof that two engines agree.

## Separate generation from model control

The **data plane** carries requests and generated tokens. The **control plane** owns readiness, pause/drain, model publication, and shutdown. This separation prevents a partially loaded engine from appearing available just because its HTTP endpoint responds.

Use an explicitly selected backend adapter with bounded queues, token-based admission, maximum active sequences, end-to-end deadlines, and per-upstream timeouts. Reject excess work with a typed capacity error. Supervise workers, propagate cancellation to the engine, and record request/run/version correlation. A client timeout alone does not stop GPU computation.

Reads such as status queries may use bounded retries for transient errors. Retrying generation is a new stochastic attempt unless a request identity and result cache establish otherwise. Tool actions need their own idempotency rules; regenerating an action must not silently execute a purchase or write twice. This is particularly important for multi-turn agent training.

## Memory and scheduling

**Prefill** processes an existing prompt. **Decode** repeatedly chooses new tokens. The **key/value (KV) cache** retains attention information from preceding tokens so the model need not recompute the entire prefix at every step. Its memory grows with active context and concurrency, in a way that depends on the architecture and cache precision.

Continuous batching admits work as other requests finish. It can improve utilization, but queue delay and long generations still need bounds. Chunking a long prefill can improve fairness at the cost of scheduling overhead. Measure usable training tokens and latency, not just a peak token rate on uniform short requests.

Choose placement based on the whole learning cycle:

| Placement | Benefit | Cost |
| --- | --- | --- |
| Training and inference take turns on the same GPUs | Each phase can use the available devices | Offloading, loading, and synchronization add latency and temporary memory pressure |
| Separate training and inference GPU groups | Enables overlap and independent sizing | Requires transfer capacity and an explicit policy for stale samples |
| Local model on Apple Silicon | Short iteration cycle for smaller models without a cluster | Fits within local memory and kernel/model support; not a proxy for NVIDIA throughput |

Separate groups do not need equal GPU counts. A good split depends on measured generation, verification, training, and transfer times. Separate prefill/decode workers can be useful later, but moving KV state introduces another transfer and failure boundary. Establish a combined-engine baseline first.

## Cache correctness and publication

A cache entry is valid only for the computation that created it, including model version, adapter identity, positions, and relevant input/context settings. Offloading old KV tensors to host memory preserves their bytes; it does not make them valid after changing weights.

For the initial synchronous system, drain generation before publishing new weights and invalidate caches that depend on the old model. An asynchronous continuation under changed weights would need new cache computation plus explicit segment provenance and learning semantics. Do not silently resume a trajectory on stale KV state.

[Weight synchronization](weight_sync.md) owns the publication protocol. Serving integration must verify log-probability parity and reject partially updated engines. [vLLM's weight-update API](https://docs.vllm.ai/en/latest/training/weight_updates/) is one integration reference; its general health endpoint alone is insufficient evidence that a weight update completed. The [MLX guide](backends/mlx.md) covers the local model candidate.
