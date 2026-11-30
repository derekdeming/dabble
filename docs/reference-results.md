# Initial CPU reference results

Observed November 29, 2026, on the local Apple Silicon Mac using Rust 1.92.0 and the committed Cargo.lock. No GPU, model checkpoint, or external inference service was used. These numbers describe the finite experiment only.

## Exact estimator comparison

Command: `cargo run --locked -p dabble-lab -- compare`

Three actions have probabilities $\mathbf{p} = [0.15, 0.35, 0.50]$ and rewards $\mathbf{r} = [0.0, 0.25, 1.0]$. Groups have three independent samples. All 27 groups are enumerated, weighted by their exact sampling probabilities.

The exact gradient of expected reward with respect to the logits $\mathbf{z}$ is

```math
\nabla_{\mathbf{z}} J
= [-0.08812500,\,-0.11812500,\,0.20625000].
```

| Estimator | Expected gradient | Bias norm | Variance trace |
| --- | --- | --- | --- |
| REINFORCE | $`[-0.08812500,\,-0.11812500,\,0.20625000]`$ | 0.00000000 | 0.04948151 |
| Group centered | $`[-0.05875000,\,-0.07875000,\,0.13750000]`$ | 0.08449760 | 0.02064201 |
| Leave one out | $`[-0.08812500,\,-0.11812500,\,0.20625000]`$ | 0.00000000 | 0.04644453 |
| GRPO-style standardization | $`[-0.15754650,\,-0.19383335,\,0.35137985]`$ | 0.17780262 | 0.16497325 |

This checks the implementations against a known gradient. Variance is not directly a quality ranking: some estimators have different expectations/scales. These results cannot establish a best objective for LLM training.

## Finite RLVR training

Command: `cargo run --locked -p dabble-lab -- train`

- Task: $(a + b) \bmod 10$ for all 100 pairs of decimal digits $a$ and $b$.
- Policy: one independently trainable categorical distribution per task, initialized uniformly.
- Seed: 7; estimator: GRPO-style, population standard deviation, $\varepsilon_{\mathrm{adv}} = 10^{-8}$.
- Group size: 8; updates: 300; SGD learning rate: 10.0 after averaging over all 100 task groups. This is a finite-policy experiment setting, not an LLM learning-rate recommendation.
- Each rollout is consumed once, immediately, with a matching policy version. Clipping is inactive at the on-policy evaluation point.
- Total sampled actions: 240,000.
- Exact mean probability of a correct answer on the training tasks: **0.100000 → 0.982482**.

This demonstrates that the sampling, verification, advantage, gradient, and update path learns its finite training tasks. There is no pretrained model, learned arithmetic representation, held-out generalization result, or throughput comparison.

## Validation

Nine focused tests passed across the numerical, group-contract, rollout, and experiment test targets. They include finite differences for both clipping branches and advantage signs, exact baseline expectations, invalid numeric input, mixed/stale groups, multi-step provenance checks, terminal-versus-truncated behavior, environment errors, update atomicity, and learning progress. See README.md for the exact commands.
