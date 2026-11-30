# Learn RL by checking the estimator

Post-training changes a pretrained model through additional examples or feedback. SFT learns from selected target outputs. Preference training learns from comparisons. RL samples actions from the current policy and uses their consequences to update that policy. RLVR obtains its reward from a verifier, such as a math checker or a program's tests; it still faces exploration, credit assignment, reward validity, and generalization problems.

You can read the explanations and examples below without following the equations. The equations specify exactly what the implementation computes; the surrounding text explains what we are trying to achieve and the choices that affect the result.

For example, consider teaching a model to write a correct program. In **supervised fine-tuning (SFT)**, we provide a program we want it to imitate. In **preference training**, we provide information about which of two proposed programs is better. In **reinforcement learning (RL)**, the model proposes a program, receives feedback about the outcome, and changes how likely it is to make similar choices. **RL with verifiable rewards (RLVR)** uses a checkable outcome, such as passing tests, as that feedback. These approaches can be combined; they provide different kinds of learning signal.

Some terms used throughout the page:

| Term | Meaning here |
| --- | --- |
| Policy | The model's way of assigning probabilities to its next action. For a language model, the action is usually the next token. |
| Parameters or weights | The adjustable numbers inside the model. Training changes these numbers. |
| Trajectory or rollout | One sampled attempt at a task: the model's actions and the resulting interaction. |
| Reward and verifier | The reward is a score for the attempt. The verifier is the procedure that decides the score. |
| Gradient | A collection of local directions for changing the parameters to increase or decrease a quantity. |
| Estimator | A calculation using a limited set of samples to approximate something we cannot usually compute exactly. |
| Loss and optimizer | The loss expresses what the training step should minimize. The optimizer uses its gradients to adjust the parameters. |

## The quantity we want to improve

**The practical goal.** We want the model to succeed more often across the tasks we care about. A single correct answer is not enough: generation is random, and different tasks have different difficulty. We therefore optimize the average reward across both tasks and sampled attempts. If a verifier gives one point for success and zero for failure, this average is the probability of success under the chosen task and sampling distributions.

For a prompt $x$, let a policy $\pi_\theta$ generate a trajectory $y$ and receive reward $R(x, y)$. With prompts drawn from the data distribution $\mathcal{D}$, the unregularized objective is

```math
J(\theta)
= \mathbb{E}_{\substack{x \sim \mathcal{D} \\ y \sim \pi_\theta(\cdot \mid x)}}
  \left[R(x, y)\right].
```

Read this equation as: "Using the model's current weights, try tasks from our data, generate answers, and measure their average score." The expectation symbol means an average over possible outcomes, rather than just the examples in one batch. The parameters determine which answers are more likely. Changing the training task distribution also changes which successes the objective values most.

**Why use this objective?** A verifier can recognize a successful result even when we do not have a demonstration of how to produce it. That makes it possible to learn from generated attempts. The tradeoff is that generating and checking attempts costs compute, and a useful update requires informative feedback. The word *unregularized* means this particular objective contains only the reward: it does not separately penalize long answers, increased cost, or changes from an earlier model. Those would be additional design choices.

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

**How feedback changes the model.** A gradient tells us how small parameter changes affect the quantity we are optimizing. The equation above turns outcome feedback into a gradient by connecting each sampled choice to the probability the model assigned to it. Across many samples, choices associated with better outcomes can become more likely. A particular sampled update can still be noisy, and shared parameters mean changing one answer can affect many other answers.

The logarithm is a mathematical convenience: a sequence's probability is a product of its token probabilities, while its log probability is a sum. This lets us combine contributions from the choices made during a response. The sum does not tell us which choice actually caused success; with a final outcome reward, every sampled action initially receives feedback from that same outcome. That limitation leads to the credit-assignment problem discussed below.

The verifier supplies a scalar; it need not be differentiable. The model is differentiated through the log probabilities of its sampled actions. For an LLM, those actions are generated tokens. A successful program receives a higher probability through its generated-token gradients; execution of the program itself is outside autograd.

Here *differentiable* means that a calculation provides the local derivatives needed to trace how changing an input changes its output. A test runner that returns pass or fail usually does not provide such a path back to the model's weights. Policy gradients avoid needing that path: the verifier provides the score, and **automatic differentiation (autograd)** traces the model's own probability calculations back to its weights. The benefit is compatibility with ordinary test runners and other external checks. The cost is a less direct, potentially noisier learning signal than a known target answer.

The finite arithmetic experiment has a one-action trajectory and an exact reward. It deliberately removes tokenization, long-horizon credit assignment, pretrained knowledge, and GPU execution so that we can check this update before adding those complications.

This is why we start with a small experiment whose correct behavior we can calculate. If learning fails there, we can investigate the estimator or implementation without also debugging a large model, tokenizer, and GPU system. Passing that check is necessary evidence about the update, but it cannot demonstrate language-model reasoning or generalization.

## Baselines, groups, and GRPO

**Why compare attempts?** A raw score says how an answer performed, but not whether it was better than the model's other attempts at the same task. An **advantage** makes that comparison: positive means better than the chosen reference, negative means worse, and zero means the comparison offers no preference. A **baseline** is the reference score we subtract. Group methods obtain it by sampling several responses to the same prompt.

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

For a concrete example, suppose four answers receive scores of 0, 0, 1, and 1. Their average is 0.5, and their population standard deviation is also 0.5. Standard deviation measures how spread out the scores are. In this example, the methods assign the following advantages:

| Method | An answer scoring 0 | An answer scoring 1 | Why use it, and what is the tradeoff? |
| --- | --- | --- | --- |
| REINFORCE | 0 | 1 | The most direct reward weighting. It is simple, but its updates can vary substantially between sampled batches. A zero-reward sample contributes no direct gradient of its own. |
| Group centered | -0.5 | +0.5 | Makes relative success and failure explicit. Including an answer in its own baseline systematically scales the expected gradient in this setting. |
| Leave one out | About -0.67 | About +0.67 | Compares each answer with the other three. It preserves the expected reward gradient under the stated sampling assumptions, but still has sampling noise and requires multiple attempts. |
| GRPO-style | Nearly -1 | Nearly +1 | Also divides by the group's score spread, making the advantage scale less dependent on raw reward units. This changes the weighting of learning signals and can emphasize small reward differences. |

Sampling more responses can make a comparison more informative, but it spends more generation and verification compute on that prompt. Whether that is better than using the same budget on more prompts is an experimental question. The group-relative formulas above require at least two responses; the advantage API enforces that requirement.

The distinction between the second and third formulas is measurable: the baseline containing the sample's own reward scales the expected gradient by $\frac{G-1}{G}$, under the independent, on-policy assumptions of the finite experiment. Leaving that sample out recovers the expected reward gradient. Reward standardization generally changes the estimator further. A variance comparison alone does not establish a better algorithm when the expectation or gradient scale also changes.

Two different kinds of error matter here. **Variance** describes how much an estimated update changes when we draw another batch. **Bias** describes a systematic difference between the average estimated update and the exact update for our chosen objective. A smaller, more consistent update can still be systematically different. In the group-centered case, an answer pulls the group's average toward its own score, reducing its own advantage. Leaving that answer out removes this particular effect. An estimator being unbiased does not guarantee it has the lowest variance or gives the best training result at a finite compute budget.

This implementation explicitly uses population standard deviation and adds $\varepsilon_{\mathrm{adv}} > 0$ after the square root. Constant-reward groups produce zero centered advantages, so they provide no reward-based policy-gradient signal. That is the defined estimator behavior, not a fallback. There is no KL or entropy term in the current finite example, so neither contributes an additional signal for those groups.

The small positive constant in the denominator prevents division by zero; it cannot create useful feedback when every answer has the same score. If all four answers fail, we have learned that the task is difficult, but the group comparison has not identified a better answer to reinforce. If all four pass, there is likewise no preference among them from this reward. More detailed verification may distinguish the attempts, but it adds cost and may introduce new ways to earn a score without solving the intended task.

An **entropy term** would separately encourage or discourage how broadly the policy spreads its probabilities over possible choices. A **KL term** would penalize a specified kind of difference from a reference policy. These can help manage exploration or behavioral drift, but they change the objective, introduce choices about their strength, and can add computation. They are not part of the current experiment.

Run `uv run --locked --extra cpu pytest tests/test_learning.py -k exact_expected_policy_gradient` and inspect [the exact-enumeration check](../tests/test_learning.py). All 27 groups are enumerated. For categorical logits $z_i$, action probabilities $p_i$, and rewards $r_i$, the true gradient is independently calculated as

```math
\frac{\partial J}{\partial z_i}
= p_i \left(r_i - \sum_j p_j r_j\right).
```

This experiment shows estimator properties on one finite problem; it is not a ranking of algorithms for language models.

The categorical logits are adjustable scores that the policy converts into action probabilities. In the exact-gradient equation, each action's reward is compared with the policy's average reward. For this independent-logit model, an above-average action has a positive reward gradient for its logit, and a below-average action has a negative one. Enumerating all possible sample groups lets us check whether an estimator reproduces that known result. A real language model has too many possible responses to enumerate, so this small case serves as a correctness reference rather than a substitute for model evaluations.

The foundational sources are [DeepSeekMath](https://arxiv.org/abs/2402.03300), which introduced GRPO in this setting, and [Back to Basics](https://arxiv.org/abs/2402.14740), which studies REINFORCE-style optimization and leave-one-out baselines for LLM feedback learning.

## Why sampling probabilities must be retained

**Why remember the old probabilities?** Training changes the policy, but a saved attempt was generated by a particular earlier policy. If we reuse that attempt, we need to know how likely its choices were when it was produced. The **behavior policy** is the policy that generated the data; the **current policy** is the one we are updating. *On-policy* means the sampling policy matches the policy being evaluated for the update. Reused or asynchronously collected data may be *off-policy* because those policies differ.

For a sampled action, let $\ell_\theta$ be its current log probability, $\ell_b$ its fixed behavior log probability, and $\widehat{A}$ its advantage. With clipping parameter $0 < \epsilon < 1$, the probability ratio and clipped policy loss are

```math
\rho = \exp(\ell_\theta - \ell_b).
```

```math
\mathcal{L}(\theta)
= -\min\left(
    \rho\widehat{A},\,
    \mathrm{clip}(\rho, 1-\epsilon, 1+\epsilon)\widehat{A}
  \right).
```

The clipping parameter $\epsilon$ is separate from the advantage-normalization constant $\varepsilon_{\mathrm{adv}}$ above.

The ratio compares the probability of the same action in the same history under the two policies. If the behavior policy gave an action probability 0.20 and the current policy gives it 0.30, the ratio is 1.5: that action is now one and a half times as likely. Subtracting log probabilities and then exponentiating computes this ratio. Saving the original log probability preserves what actually happened during sampling.

**Why clip the learning incentive?** Reusing sampled data can push an update too far in a direction that the old data no longer supports well. With clipping set to 0.2, the clipping interval is 0.8 to 1.2. For a positive advantage, increasing the ratio above 1.2 stops earning more improvement from that sample's surrogate term. For a negative advantage, decreasing it below 0.8 similarly stops earning more improvement from that term. Movement in the unfavorable direction remains penalized. The leading minus sign expresses the objective as a loss to minimize.

This clipping bounds part of the incentive, not the actual probability change or the distance between whole policies. Shared parameters and other samples can still move a probability beyond the interval. A narrower interval can make learning more conservative; a wider interval permits larger incentives but can make data reuse less stable. Clipping also deliberately changes the estimator, and a token-wise ratio alone does not solve every mismatch in a long, off-policy trajectory.

The tensor implementation returns a loss for each token, and PyTorch autograd computes its derivative with respect to the current log probability. Independent scalar expressions and finite-difference tests check positive and negative advantages on both sides of the clipping interval. These checks establish the objective's local arithmetic; they do not reproduce the complete original GRPO training system or establish GPU performance.

A **finite-difference check** nudges an input slightly in each direction, observes how much the loss changes, and compares that measured slope with the autograd derivative. It is a small, independent check on the arithmetic, especially useful where clipping changes which expression supplies the gradient.

The finite training example consumes each rollout batch once, immediately, at its generating policy version. Thus $\rho = 1$ when the gradient is evaluated: clipping is inactive in that experiment. The tests exercise clipping separately. A zero centered scalar loss at that point can still have a nonzero gradient, because each action has a different derivative.

Starting this way keeps the first experiment easier to interpret: sampling and updating use the same parameters, so stale data is not another source of error. The tradeoff is less reuse and less overlap between generation and training. Also, a loss's current value is not the same thing as its slope. Positive and negative contributions can cancel numerically while still telling the optimizer to change different parameters.

In a real system, the sampling distribution includes temperature, truncation/filtering, and the exact model execution. Raw logits scored by another backend need not represent the distribution that actually generated a token. A policy version is necessary provenance, but does not prove numerical equivalence or correct support. Dabble must validate that correspondence before using an inference backend's outputs for training.

For example, **temperature** changes how concentrated token probabilities are, while top-k or top-p filtering removes some candidates and rescales the remaining probabilities. Training against probabilities from before those changes would describe a different sampler. We must retain the actual sampling rules and probabilities; matching a model's weight version alone is insufficient.

## The next conceptual obstacles

**Length and aggregation.** Averaging the loss over tokens, responses, or a fixed horizon gives different weighting. Padding, prompt tokens, tool observations, and truncations must have explicit treatment. The current single-action experiment cannot reveal these length effects. [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) investigates biases in common GRPO formulations.

Consider a ten-token answer and a hundred-token answer. Giving every generated token equal weight lets the longer answer contribute more terms. Averaging within each answer first gives each answer equal total weight, so each token in the longer answer contributes less. Either choice can change the behavior learned. A **loss mask** marks which positions count: padding is only for batching, and prompt or tool-result tokens were supplied to the model rather than sampled as its actions. A response cut off by a length limit also needs an explicit scoring rule because it may be incomplete.

**Credit assignment.** A final pass/fail score does not identify which token or tool action caused the outcome. Compare terminal rewards with independently verified intermediate outcomes while accounting for the extra verifier cost and possible reward shortcuts.

A coding agent might choose a useful file to inspect, make a correct edit, and then run the wrong command. A final failure score does not distinguish those decisions. Intermediate checks can provide more specific feedback, but a check such as "ran a test command" may reward superficial activity rather than progress. The benefit of finer feedback must be weighed against verification cost and how faithfully those intermediate scores represent the final goal.

**Exploration.** If every sampled answer fails, centered group rewards cannot distinguish better attempts. Changes to the base model, training prompts, group size, sampling, demonstrations, or reward resolution can all change the available learning signal.

Exploration means trying alternatives that may reveal a better solution. More varied sampling can discover useful attempts, but also spend more compute on implausible ones. Easier tasks or demonstrations can provide an initial foothold; they may also change what the model learns. Track the fraction of groups with differing rewards and evaluate whether extra sampling improves learning per unit of compute, rather than assuming more attempts are always better.

**Asynchrony.** Faster generation may produce older data. The comparison must measure learning per wall time and compute, not only rollout tokens per second. [AReaL](https://arxiv.org/abs/2505.24298) is an existing example of jointly treating the systems and staleness problem; asynchronous execution by itself is not a new contribution.

In synchronous training, a batch of attempts finishes before the corresponding update. In asynchronous training, generation and updates overlap, so workers can keep GPUs busy while some attempts are still running. The benefit is less idle time. The tradeoff is that an attempt may come from an older policy, or even span several policy versions. Producing more data per second is useful only if that data still helps the model reach the desired quality efficiently.

**Evaluation.** Rising training reward can mean memorization or exploitation of the verifier. Hold out tasks, fix evaluation sampling/compute, test verifier robustness, and track capability at a fixed budget. The finite categorical experiment intentionally makes no held-out generalization claim.

**Held-out tasks** are tasks that do not contribute to training updates. They help test whether a model can apply what it learned to new cases. Evaluation also needs a fixed opportunity to succeed: comparing one attempt from one model with ten attempts from another changes the question. Separate reward on training tasks, success on held-out tasks, and the compute spent obtaining those results. A verifier can still have blind spots on held-out tasks, so examine failures and use independent checks where practical.
