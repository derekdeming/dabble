# Research and implementation plan

## Objective

Build the most minimal, performant, and customizable post-training framework we can, with Python/PyTorch owning model computation and the training loop. Keep the training process understandable and make improvements measurable. Reliable training semantics and reproducible evidence on a specified workload are the foundation. Every new component should earn its place through an implemented workflow, a demonstrated extension need, or a measured bottleneck.

Assess the three goals separately: required concepts/dependencies and setup cost; framework overhead and time-to-quality at matched budgets; and the ability to change objectives, rewards, environments, and schedules through public APIs. No single benchmark or language choice establishes all three.

## Completed foundation

- Python token/provenance contracts, environment transitions, and local rollout ownership.
- REINFORCE, group-centered, leave-one-out, and GRPO-style advantages.
- Tensor clipped policy loss checked against scalar derivatives and finite differences.
- Exact expectation/variance comparison and an actual reward-driven finite training run.
- Tests for invalid-update rejection, uncertain optimizer outcomes, provenance, truncation, and environment lifecycle.
- Official SmolLM2 execution through PyTorch/Transformers, with an independently calculated full-logit, full-gradient, and one-update reference.
- Actual CPU process-group checks for data, tensor, pipeline, context, and expert operations.
- An end-to-end sampled update on pretrained weights, plus a user-written loss using the same public tensor operations.

## First real-model RLVR milestone

Use a small pretrained causal language model on one NVIDIA GPU and a fixed, verifiable task set. Select the exact model, dataset revisions, and GPU after confirming available hardware. Keep the first path in-process, with an inspectable training loop and only the dependencies that execution requires.

The CPU correctness slice is implemented with `HuggingFaceTB/SmolLM2-135M`. Published pretrained weights are required; the model is not replaced by a randomly initialized miniature. The remaining milestone is sustained training with longer generated responses, recovery, held-out evaluation, GPU validation, and measured execution overhead.

1. Implement a token-preserving backend path: prompt encoding, sampling, actual behavior log probabilities, EOS/length termination, and teacher-forced scoring of those same tokens.
2. Extend the official-model Python path to the chosen GPU and precision. Compare logits, gradients, optimizer updates, and memory against the independent reference before sustained training. Keep the complete update inside PyTorch.
3. Run synchronous RLVR with one explicit advantage/reduction definition, fixed decoding parameters, and no hidden reward substitution.
4. Track training and held-out reward, entropy, length, zero-signal groups, gradient/ratio diagnostics, sampled tokens, verifier calls, and wall time.
5. Verify checkpoint/resume consistency and failure behavior before distributed scheduling.
6. Demonstrate a user-supplied objective and reward/environment through public interfaces without modifying core dispatch. Reuse the numerical and evaluation checks for that extension.
7. Measure the same sampling/scoring/update workload directly through the backend and through Dabble, recording timing, synchronization, peak memory, transfers, and batching. Use the difference to identify framework overhead; retain identical training semantics in both measurements.

Acceptance requires a reproducible real-model run with correct token/logprob alignment and a held-out evaluation, a working customization example, and an initial overhead profile. It does not require every configuration to improve a benchmark. The implemented CPU update and customization check establish part of this evidence; they do not satisfy the full training/evaluation milestone.

## Research questions worth testing

| Question | Controlled comparison | What would count as improvement |
| --- | --- | --- |
| Where should rollout compute go? | Fixed sampling versus adaptive allocation, matched total tokens and verifier cost; count discarded/zero-signal work | Higher held-out quality at the same total budget across seeds and task difficulties |
| Can we assign credit more usefully? | Outcome reward versus verified intermediate/turn-level feedback with the same task split | Better long-horizon success after including additional verifier cost and checking for shortcuts |
| How much stale data is useful? | Synchronous baseline versus a measured staleness schedule with captured behavior probabilities | Less wall time to a fixed quality target without uncounted extra GPUs or tokens |
| Which objective changes actually matter? | Change only the baseline, normalization, clipping, or reduction at a time | Reproducible quality/compute improvement with gradient and distribution diagnostics |

These are research hypotheses, not claims of novelty. [DAPO](https://arxiv.org/abs/2503.14476), [GSPO](https://arxiv.org/abs/2507.18071), and [AReaL](https://arxiv.org/abs/2505.24298) already address related problems. Each proposed experiment needs a more specific literature comparison before we call its result new.

Start with sampling allocation after the synchronous model baseline. It connects directly to the zero-signal group behavior that the finite example exposes and has a clear cost-accounting test. Keep a fixed-sampling control; filtering groups can change the task distribution and hide substantial compute waste.

## Distributed execution and additional workflows

- **Distributed RLVR:** native PyTorch compute and torchrun supervision, followed by bounded rollout queues, leases, deduplication, versioned serving publication, and a validated transfer path when those services are needed. Start synchronous, then add explicitly measured overlap and stale-data handling.
- **Multi-turn agent/tool-use RL:** real isolated environments, tool/action masks, per-turn policy provenance, partial-episode semantics, cancellation, and independently bounded tool execution. Run long-horizon credit-assignment experiments here.
- **SFT and preference training:** reuse backend execution, model/checkpoint ownership, token handling, and evaluation. Add objective-specific data contracts without another orchestration stack.

For every performance claim, record hardware and GPU count, model/data revisions, precision, sampling parameters, task split, seeds, training/evaluation budgets, and failures. Compare against pinned, reproducible baseline configurations on the same workload. Report time-to-quality alongside throughput and sample efficiency.
