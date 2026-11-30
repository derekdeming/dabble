# Learn RL by checking the estimator

Post-training changes a pretrained model through additional examples or feedback. SFT learns from selected target outputs. Preference training learns from comparisons. RL samples actions from the current policy and uses their consequences to update that policy. RLVR obtains its reward from a verifier, such as a math checker or a program's tests; it still faces exploration, credit assignment, reward validity, and generalization problems.

## The quantity we want to improve

For a prompt $x$, let a policy $\pi_\theta$ generate a trajectory $y$ and receive reward $R(x, y)$. With prompts drawn from the data distribution $\mathcal{D}$, the unregularized objective is

```math
J(\theta)
= \mathbb{E}_{\substack{x \sim \mathcal{D} \\ y \sim \pi_\theta(\cdot \mid x)}}
  \left[R(x, y)\right].
```

When the verifier has no direct dependence on the policy parameters, the score-function gradient is

```math
\nabla_\theta J(\theta)
= \mathbb{E}_{\substack{x \sim \mathcal{D} \\ y \sim \pi_\theta(\cdot \mid x)}}
  \left[
    R(x, y) \sum_{t=1}^{T(y)}
    \nabla_\theta \log \pi_\theta(a_t \mid h_t)
  \right].
```

Here $a_t$ is the action at step $t$, $h_t$ is its preceding history, and $T(y)$ is the number of policy actions in the trajectory.

The verifier supplies a scalar; it need not be differentiable. The model is differentiated through the log probabilities of its sampled actions. For an LLM, those actions are generated tokens. A successful program receives a higher probability through its generated-token gradients; execution of the program itself is outside autograd.

The finite arithmetic experiment has a one-action trajectory and an exact reward. It deliberately removes tokenization, long-horizon credit assignment, pretrained knowledge, and GPU execution so that we can check this update before adding those complications.

## Baselines, groups, and GRPO

A baseline independent of a sampled action can reduce variance without changing the expected on-policy gradient. For $G$ independent responses to the same prompt, define the group mean and population standard deviation as

```math
\bar{R} = \frac{1}{G} \sum_{j=1}^{G} R_j,
\qquad
\sigma_R = \sqrt{\frac{1}{G} \sum_{j=1}^{G} (R_j - \bar{R})^2}.
```

The outcome advantage estimates are

```math
\begin{aligned}
\text{REINFORCE:}\quad
  \widehat{A}_i &= R_i, \\
\text{Group centered:}\quad
  \widehat{A}_i &= R_i - \bar{R}, \\
\text{Leave one out:}\quad
  \widehat{A}_i &= R_i - \frac{1}{G-1} \sum_{\substack{j=1 \\ j \ne i}}^{G} R_j, \\
\text{GRPO-style:}\quad
  \widehat{A}_i &= \frac{R_i - \bar{R}}{\sigma_R + \varepsilon_{\mathrm{adv}}}.
\end{aligned}
```

The distinction between the second and third formulas is measurable: the baseline containing the sample's own reward scales the expected gradient by $\frac{G-1}{G}$, under the independent, on-policy assumptions of the finite experiment. Leaving that sample out recovers the expected reward gradient. Reward standardization generally changes the estimator further. A variance comparison alone does not establish a better algorithm when the expectation or gradient scale also changes.

This implementation explicitly uses population standard deviation and adds $\varepsilon_{\mathrm{adv}} > 0$ after the square root. Constant-reward groups produce zero centered advantages, so they provide no reward-based policy-gradient signal. That is the defined estimator behavior, not a fallback. There is no KL or entropy term in the current lab, so neither contributes an additional signal for those groups.

Run `cargo run --locked -p dabble-lab -- compare` and inspect `crates/dabble-lab/src/comparison.rs`. All 27 groups are enumerated. For categorical logits $z_i$, action probabilities $p_i$, and rewards $r_i$, the true gradient is independently calculated as

```math
\frac{\partial J}{\partial z_i}
= p_i \left(r_i - \sum_j p_j r_j\right).
```

This experiment shows estimator properties on one finite problem; it is not a ranking of algorithms for language models.

The foundational sources are [DeepSeekMath](https://arxiv.org/abs/2402.03300), which introduced GRPO in this setting, and [Back to Basics](https://arxiv.org/abs/2402.14740), which studies REINFORCE-style optimization and leave-one-out baselines for LLM feedback learning.

## Why sampling probabilities must be retained

For a sampled action, let $\ell_\theta$ be its current log probability, $\ell_b$ its fixed behavior log probability, and $\widehat{A}$ its advantage. With clipping parameter $0 < \epsilon < 1$, the probability ratio and clipped policy loss are

```math
\rho = \exp(\ell_\theta - \ell_b).
```

```math
\mathcal{L}(\theta)
= -\min\left(
    \rho\widehat{A},\,
    \operatorname{clip}(\rho, 1-\epsilon, 1+\epsilon)\widehat{A}
  \right).
```

The clipping parameter $\epsilon$ is separate from the advantage-normalization constant $\varepsilon_{\mathrm{adv}}$ above.

The implementation returns both the scalar loss and its derivative with respect to the current log probability. Finite-difference tests check positive and negative advantages on both sides of the clipping interval. This is a scalar mathematical reference, not a complete GPU loss implementation or an original-GRPO reproduction.

The default training lab consumes each rollout batch once, immediately, at its generating policy version. Thus $\rho = 1$ when the gradient is evaluated: clipping is inactive in that experiment. The tests exercise clipping separately. A zero centered scalar loss at that point can still have a nonzero gradient, because each action has a different derivative.

In a real system, the sampling distribution includes temperature, truncation/filtering, and the exact model execution. Raw logits scored by another backend need not represent the distribution that actually generated a token. A policy version is necessary provenance, but does not prove numerical equivalence or correct support. Dabble must validate that correspondence before using an inference backend's outputs for training.

## The next conceptual obstacles

**Length and aggregation.** Averaging the loss over tokens, responses, or a fixed horizon gives different weighting. Padding, prompt tokens, tool observations, and truncations must have explicit treatment. The current single-action experiment cannot reveal these length effects. [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) investigates biases in common GRPO formulations.

**Credit assignment.** A final pass/fail score does not identify which token or tool action caused the outcome. Compare terminal rewards with independently verified intermediate outcomes while accounting for the extra verifier cost and possible reward shortcuts.

**Exploration.** If every sampled answer fails, centered group rewards cannot distinguish better attempts. Changes to the base model, training prompts, group size, sampling, demonstrations, or reward resolution can all change the available learning signal.

**Asynchrony.** Faster generation may produce older data. The comparison must measure learning per wall time and compute, not only rollout tokens per second. [AReaL](https://arxiv.org/abs/2505.24298) is an existing example of jointly treating the systems and staleness problem; asynchronous execution by itself is not a new contribution.

**Evaluation.** Rising training reward can mean memorization or exploitation of the verifier. Hold out tasks, fix evaluation sampling/compute, test verifier robustness, and track capability at a fixed budget. The tabular lab intentionally makes no held-out generalization claim.
