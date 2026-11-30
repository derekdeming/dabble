# Architecture

## Design objective

Dabble aims to be the most minimal, performant, and customizable post-training framework. The implementation strategy is a small Rust framework with explicit data ownership, composable training operations, and replaceable compute and environment implementations. This is a goal, not a claim of demonstrated comparative performance.

| Property | Architectural consequence | Evidence to collect |
| --- | --- | --- |
| Minimal | Small public contracts, ordinary composition, few mandatory dependencies, one owner per responsibility | Mandatory dependencies and services, public API surface, setup/build cost, and code needed for a complete training loop |
| Performant | Batch-oriented backend calls, explicit tensor ownership, measured allocation/transfers/synchronization, and work scheduled near the compute | Framework overhead against direct backend execution, peak memory, GPU idle time, transfer volume, throughput/latency, and time to held-out quality |
| Customizable | Public functions and focused interfaces for objectives, data, rewards, environments, sampling, and training schedules | A user-supplied objective and environment working through public APIs without editing core dispatch or introducing another trainer stack |

Minimality is about concepts and required machinery, not a line-count target. Correct provenance, failure semantics, and numerical validation remain part of the core contract. Customization should expose real control over the training process; growing configuration enums is not sufficient evidence of extensibility.

Begin with an in-process training loop. Add process/service boundaries for a demonstrated placement, isolation, or scaling requirement, and keep their dependencies out of the local path. Maintain one model implementation across compatible sampling and scoring operations, with explicit cache/autograd modes. A separate inference backend must establish numerical and sampling-contract equivalence before integration.

Keep algorithm composition flexible outside expensive compute operations. Batch the work across backend boundaries and make ownership/lifetimes clear enough to avoid unnecessary tensor copies. Introduce static or dynamic dispatch where it improves the actual API; measure its effect on the relevant path instead of assuming either choice is universally best. Rust ownership and modularity support performance, but kernel efficiency, memory behavior, and scheduling still need independent validation.

The finite lab's built-in estimator enum and categorical policy are reference tools. The pretrained backend demonstrates a user-written objective as an ordinary function receiving tensors. New objectives do not require modifying a registry or extending a central enum. Do not generalize the lab tools into a large plugin framework.

## Current implementation

Dabble separates training, rollout generation, policy inference, environment execution, and overall control. Each component has one owner and an explicit Rust interface, so experiments can change a policy objective or environment without rewriting the execution system.

```mermaid
flowchart TD
    subgraph Framework["dabble"]
        Algorithms["train: advantages, group validation, objectives"]
        Backend["backends/candle: model execution, sampling, tensor operations"] --> Algorithms
    end
    Lab["dabble-lab: mathematical experiments"] --> Agent["dabble-agent: rollout loop"]
    Lab --> Algorithms
    Lab --> Gym["dabble-gym: environments"]
    Agent --> Gym
    Agent --> Types["dabble-types: shared policy, trajectories, values"]
    Algorithms --> Types
    Gym --> Types
    Backend --> Types
    Lab --> Types
```

Model execution, sampling, objectives, and updates run in Rust. Python tooling uses the official Transformers implementation to generate independent verification artifacts. The caller owns model variables, the random-number generator, training schedule, and optimizer update. The agent owns local rollout progression. Environments own reward verification and their terminal state. `dabble::train` owns group validation and scalar objective definitions. `dabble-types` has no dependency on training algorithms or any concrete tensor or model implementation.

`dabble` is the main framework crate. Its `train` and `backends` modules are peers: learning rules define how scored attempts should influence parameters, while compute implementations execute models for both training and inference. For example, an environment returns a `dabble_types::Reward`, `dabble::train` compares it with other rewards, and `dabble::backends::candle` computes the corresponding tensor loss and gradients. The backend's clipped loss uses `dabble::train::ClipRange` to share validated bounds with the scalar calculation.

The small shared-contract crate gives those definitions one owner while keeping environments independent of training implementation. Optional features already keep Candle out of default builds; the reason for the separate `dabble-types` crate is that shared ownership and dependency direction. A new compute implementation can start as another backend module. Split it into a crate only when actual dependency, ownership, or build needs justify that boundary.

The `candle` feature exposes `dabble::backends::candle`; without it, library consumers use `dabble::train` without loading Candle dependencies. The backend loads the published SmolLM2 Llama configuration and safetensors into trainable variables. Its token batch preserves IDs and right-pads sequences. Scoring shifts targets by one token, while response masks exclude prompts and padding. Per-token losses and response-mean reduction are separate operations, so normalization is applied in one visible place.

The independent pretrained-model comparisons live under `crates/dabble/tests/backends`, and the Transformers reference generator lives under `crates/dabble/tests/reference`. The sampled training recipe lives under `crates/dabble/examples`. These exercise the production backend; they are not an alternative implementation of it. There is no separate vendor-named training package or service layer.

`LlamaModel` has no persistent KV state; sampling and scoring execute the same differentiable forward implementation. The CPU example evaluates each prompt once before sampling its group, then scores the resulting batch with gradients. This keeps the initial probability contract inspectable. A production decoder, fused training kernels, and distributed execution still require profiling and validation.

## Contracts that already matter

- A sampled action carries its actual behavior log probability and policy version. Recomputing a log probability after changing the model would change the estimator.
- Rewards and sampled-action log probabilities are finite. Log probabilities are nonpositive. Invalid values return typed errors.
- A trajectory is nonempty, records only policy decisions, and distinguishes completion from a step budget being exhausted. Tool/environment observations are not independent policy actions.
- The synchronous reference update accepts only complete groups with equal initial observations and the expected version at every decision. It rejects mixed-policy trajectories, including a version change within a trajectory.
- The arithmetic environment has explicit reset/active/completed behavior and an exact reward. An execution failure is an error, not a fabricated negative reward.
- The finite tabular reference checks its candidate update before replacing parameters. The pretrained example validates all intended gradients before calling Candle's optimizer and advances the policy version only after success. A backend/optimizer failure is fatal to that run: the caller must discard the model or recover a checkpoint, not continue from possibly partial state. No distributed atomic-update guarantee is claimed.

The present synchronous traits are for owned local computations. A step bound does not bound the duration of an arbitrary blocking function. They must not be called with remote HTTP/tool implementations on an async executor. Worker adapters will introduce asynchronous operations with enforceable deadlines.

There is no training-checkpoint/resume or worker wire format yet. Hugging Face files are read as the published model contract; verification artifacts are test data, not a training checkpoint. There are also no external worker identities or exactly-once guarantees. The local examples group tasks by their observation value. Real data ingestion will require explicit dataset/task/trajectory IDs and provenance before asynchronous execution is added.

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

The first compute adapter uses [Candle](https://github.com/huggingface/candle), pinned to 0.11.1. It reuses tensor/autograd, linear layers, differentiable normalization/rotary operations, and the native optimizer API. The loader implements the published Llama parameter layout without an initialization fallback. CPU verification uses the official model configuration, pretrained weights, tokenizer, and Transformers implementation. This evidence does not establish GPU performance or distributed-training parity. Do not recreate autograd, collectives, or model operators without a demonstrated need.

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
