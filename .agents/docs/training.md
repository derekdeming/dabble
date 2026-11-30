# Training

Dabble's target is a customizable training loop that runs both small local models and models distributed across NVIDIA GPUs. The learning contract should remain understandable independently of the compute framework. The existing Rust backend supports a sampled CPU update on official pretrained weights; finite experiments remain separate mathematical references. The distributed requirements below extend that local path.

## What a training step does

A policy assigns probabilities to possible actions. Training uses scored attempts to change those probabilities. In reinforcement learning with verifiable rewards (RLVR), a verifier checks the result: for example, whether a generated program passes tests. The verifier need not explain how to improve the program; the update connects its score to the model's sampled choices.

The distributed path should extend the local example's synchronous ordering:

1. Choose tasks and a published policy version. Sample groups of attempts while preserving the actual token IDs, sampling probabilities, and termination reasons.
2. Verify the attempts and validate the group contracts. Keep verifier failures distinct from incorrect answers.
3. Calculate advantages: scores expressing which attempts were better than their chosen comparison baseline.
4. Score those same sampled tokens under the trainable policy, compute the chosen loss, and accumulate gradients.
5. Validate and commit one optimizer update, then [publish the complete model version](weight_sync.md) to inference workers.

This ordering makes provenance easy to inspect. Overlapping generation and training can improve hardware utilization, but introduces older samples and ambiguous failure states. Add that overlap only with an explicit staleness policy, captured behavior probabilities, bounded queues, and measured benefit to time-to-quality.

## Existing entry points

The [`smollm2_rlvr` example](../../crates/dabble-train/examples/smollm2_rlvr.rs) loads official pretrained weights and performs one CPU RLVR update, with either the clipped loss or a user-written objective. Follow [the pretrained guide](../../docs/pretrained-backend.md) for checkpoint preparation and invocation. The caller owns model variables, optimizer, sampling, rewards, and policy version; new objectives are ordinary functions rather than registry entries.

`TokenBatch` preserves sampled token IDs, shifts targets for next-token scoring, and masks prompts and padding. `mean_response_loss` averages within each response and then across responses. `clipped_surrogate` and the scalar objective share validated `ClipRange` bounds. All intended gradients are checked before the optimizer runs. An optimizer failure during mutation does not roll back weights; the example stops rather than publish or reuse a possibly partial update.

The finite mathematical experiments remain independently runnable:

[`main.rs`](../../crates/dabble-lab/src/main.rs) exposes `compare` and `train`:

```sh
cargo run --locked -p dabble-lab -- compare
cargo run --locked -p dabble-lab -- train
cargo run --locked -p dabble-lab -- train --estimator rloo --seed 7
```

`train` also accepts `--updates`, `--group-size`, and `--learning-rate`. Its defaults are seed 7, 300 updates, eight samples per group, learning rate 10.0, and GRPO-style standardization. These settings belong to the finite categorical experiment; they are not LLM hyperparameter recommendations.

[`train_addition`](../../crates/dabble-lab/src/training.rs) samples all 100 arithmetic tasks before each update. [`TabularPolicy::update`](../../crates/dabble-lab/src/policy.rs) consumes complete groups at the current version and stages candidate parameters before committing them. Each task has separate parameters: this establishes memorization and update correctness, not language-model reasoning or generalization.

## Advantages and the learning incentive

The implemented estimators are REINFORCE, group centering, leave-one-out, and GRPO-style standardization. [RL foundations](../../docs/rl-foundations.md) owns their equations and derivations. For intuition, if one attempt scores 1 and three score 0, a relative baseline encourages the successful attempt and discourages the others. Standardizing additionally rescales the comparison by the group's spread; that changes the estimator, not merely its presentation.

Including an attempt in its own baseline changes the expected gradient. Leave-one-out avoids that particular bias under independent on-policy sampling, but does not eliminate sampling noise. Equal-reward groups have zero centered advantage. In the current experiment there is no separate entropy or KL term to provide another signal.

The scalar clipped objective uses a ratio between the probability assigned now and the probability that actually generated the action. If an action had probability 0.2 during sampling and now has probability 0.3, that ratio is 1.5. Clipping limits the extra incentive to move further in a favorable direction. It does not guarantee that the model's actual probability change stays inside an interval.

The lab performs one update per freshly generated batch, so the ratio is 1 when its gradient is evaluated. Clipping branches are checked separately in the numerical tests. Do not describe the learning run as evidence for multi-epoch PPO, off-policy correction, or asynchronous training.

## Distributed loss reduction is part of the algorithm

A **microbatch** is a smaller piece of a batch processed to fit memory. **Gradient accumulation** combines several such pieces before an optimizer step. Changing either must preserve the intended weighting of examples, rather than accidentally changing the learning rate or favoring short responses.

For a chosen token-average objective, let worker $r$ contribute a sum of valid token losses $S_r$ and a count of valid tokens $N_r$. The desired global loss is

```math
L = \frac{\sum_r S_r}{\sum_r N_r}.
```

This means add all counted token losses, then divide by the number of counted tokens. If one worker has 10 tokens and another has 90, averaging their local means equally gives a token on the first worker nine times the weight. The adapter must account for whether its gradient collective sums or averages, and for accumulation across microbatches. Replicas or context shards must not double-count tokens.

Token averaging is an example of a reduction contract, not the existing backend's reduction: `mean_response_loss` averages within each response first, giving responses equal total weight. Summing token contributions per response has different length effects. Preserve the selected objective across devices and document its tradeoff. Prompt tokens, padding, and tool observations are context, not sampled policy actions, so they need explicit loss masks. Truncated attempts need a declared scoring rule; the current group API rejects them.

## Optimizer and failure ownership

The trainer owns the optimizer state, accumulated gradients, update identity, and committed model version. The controller identifies the batch and schedules work; it should not reinterpret tensors or repeat an uncertain update. If a remote optimizer call times out, it may already have committed. Reconcile its update identity before continuing; automatic retries can apply the same learning step twice.

All participating ranks must agree on batch validity and update readiness. A warning is useful diagnostics, not permission to continue with one rank's missing gradients. GPU mutation is not automatically transactional: a failed distributed step may require stopping the worker group and recovering a consistent checkpoint. Checkpoint semantics must be designed and approved before introducing a persistent format.

Track accepted and discarded samples, zero-signal groups, reward, response length, ratios, gradient norms, update latency, and end-to-end quality at a fixed compute budget. Reuse this execution boundary for supervised fine-tuning and preference objectives, with their own explicit data and loss contracts. See [testing](testing.md) for existing evidence and [new model support](new_model_support.md) for GPU acceptance criteria.
