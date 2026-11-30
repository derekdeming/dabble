# Architecture

## Current implementation

Dabble separates training, rollout generation, policy inference, environment execution, and overall control. Each component has one owner and an explicit Rust interface, so experiments can change a policy objective or environment without rewriting the execution system.

```mermaid
flowchart TD
    Lab["dabble-lab: local experiment controller + finite backend"] --> Agent["dabble-agent: rollout loop"]
    Lab --> Train["dabble-train: validation + objectives"]
    Lab --> Gym["dabble-gym: environments"]
    Agent --> Gym
    Agent --> Core["dabble-core: policy + trajectories + values"]
    Train --> Core
    Gym --> Core
```

All executable code is currently Rust. The lab owns the concrete policy, random-number generator, training schedule, and optimizer update. The agent owns local rollout progression. Environments own reward verification and their terminal state. The training crate owns group validation and numerical objective definitions. Core has no dependency on any of these implementations.

## Contracts that already matter

- A sampled action carries its actual behavior log probability and policy version. Recomputing a log probability after changing the model would change the estimator.
- Rewards and sampled-action log probabilities are finite. Log probabilities are nonpositive. Invalid values return typed errors.
- A trajectory is nonempty, records only policy decisions, and distinguishes completion from a step budget being exhausted. Tool/environment observations are not independent policy actions.
- The synchronous reference update accepts only complete groups with equal initial observations and the expected version at every decision. It rejects mixed-policy trajectories, including a version change within a trajectory.
- The arithmetic environment has explicit reset/active/completed behavior and an exact reward. An execution failure is an error, not a fabricated negative reward.
- Parameter updates are calculated and checked before replacing parameters and advancing the version. An error leaves the previous policy usable.

The present synchronous traits are for owned local computations. A step bound does not bound the duration of an arbitrary blocking function. They must not be called with remote HTTP/tool implementations on an async executor. Worker adapters will introduce asynchronous operations with enforceable deadlines.

There is no checkpoint or wire format yet. There are also no external worker identities or exactly-once guarantees. The current finite experiment groups tasks by their observation value. Real data ingestion will require explicit dataset/task/trajectory IDs and provenance before asynchronous execution is added.

## Rust ownership as the system grows

| Component | Intended implementation | Boundary |
| --- | --- | --- |
| Run configuration, data selection, curriculum, evaluation | Rust | Typed run/task/model identities and immutable experiment configuration |
| Rollout orchestration and agent state | Rust | Owned episodes with action/token provenance and cancellation |
| Reward verification and tool lifecycle | Rust where practical | Isolated environment execution with explicit outcomes and budgets |
| Scheduling, queues, worker supervision, policy publication | Rust | Bounded asynchronous runtime, leases, versioned worker protocol |
| Objective definitions and diagnostics | Rust | Mathematical reference shared by experiments and backend validation |
| Tensor/autograd and distributed model compute | Rust preferred; select by evidence | Forward/logprob/backward/update/checkpoint operations |
| Model inference | Explicit backend adapter | Token-in/token-out sampling, exact sampling semantics, weight version |

For model compute, evaluate [Candle](https://github.com/huggingface/candle) and [Burn](https://github.com/tracel-ai/burn) against the actual model, CUDA kernels, gradients, memory behavior, and distributed requirements. Their existence is not evidence that either matches a full FSDP/Megatron training stack for our workload. An explicitly configured PyTorch backend is an option if a required capability is missing; it would be a documented implementation choice, not an automatic fallback. Do not recreate autograd, collectives, or model operators without a demonstrated need.

Large tensor payloads belong in the compute/data-transfer layer. Rust orchestration should exchange descriptors and ownership information instead of serializing gradients or model weights through generic JSON messages. The RPC/tensor transport choice remains open until the first real model backend establishes its requirements.

## Requirements before distributed training

These are design requirements, not implemented capabilities:

1. **Versioned provenance:** run/task/trajectory IDs, model/tokenizer revisions, sampling temperature/support, token log probabilities, action masks, termination reason, and policy version per sampled segment. Prompt and tool-result tokens must not acquire policy-loss gradients.
2. **Bounded lifecycle:** explicit end-to-end and per-worker deadlines, configured concurrency/queue/memory limits, admission control, cancellation, tracked tasks, and graceful drain. Blocking or heavy CPU work belongs on a bounded blocking executor.
3. **Delivery semantics:** rollout work is at-least-once, with lease expiry and deduplication by stable result identity. Repeated environment actions need their own idempotency contract; a retry must not repeat a non-idempotent tool action silently.
4. **Optimizer commit semantics:** a named update consumes a declared batch against a declared model version. An ambiguous worker failure requires reconciliation or checkpoint recovery. Sending another optimizer request cannot be assumed safe.
5. **Weight publication:** publish a complete model version atomically. Sampling workers acknowledge that version. Cache reuse must follow a verified model-version policy. The first real trainer stays synchronous; asynchronous mixtures require an explicit algorithm and captured behavior probabilities.
6. **Recovery:** checkpoint model, optimizer, RNG, data position, and consumed work consistently. Validate resumed updates against a continuous run. Persistent contracts and migration decisions need separate review.
7. **Measurement:** held-out quality, sampled/accepted tokens, verifier cost, staleness distribution, update latency, GPU-hours, failure/recovery behavior, and wall time to a fixed quality target.

SFT and preference objectives should reuse model execution, data handling, checkpoint ownership, and evaluation. Multi-turn RL should reuse the environment and trajectory boundaries. Add capabilities at those owners instead of making a separate trainer stack for each workflow.
