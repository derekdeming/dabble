# Trainable pretrained-model backend

Dabble's first model backend loads [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), published by Hugging Face's small-model research team. It uses the actual pretrained weights, model configuration, and tokenizer at revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. The checkpoint contains **134,515,008 parameters in 272 tensors**. Its weight file is about 269 MB; training additionally needs F32 parameter storage, gradients, activations, and temporary buffers.

The training path is Rust. Python runs the official Transformers model independently to check the Rust results. Model weights and generated verification tensors stay outside Git. The loader returns an error for missing or unsupported weights/configuration; it does not generate replacement parameters.

## Where the implementation belongs

`dabble` is the framework library. Its `train` module owns learning rules, and its peer `backends` module owns model execution for training and sampling. `dabble-types` owns the shared samples, rewards, and policy contracts. Candle is a tensor/autograd dependency: it performs tensor operations and differentiates them. Dabble adds the published-model loading contract, trainable model forward pass, token alignment, sampling provenance, masking, and objective composition. Those are reusable production capabilities, not an evaluation script.

| Location | Responsibility |
| --- | --- |
| `crates/dabble/src/train/advantages.rs` and `objective.rs` | Tensor-independent algorithm primitives and validated clipping bounds |
| `crates/dabble/src/backends/candle/` | The concrete tensor-execution backend and its batch/loss/sampling operations |
| `crates/dabble/src/backends/candle/models/llama.rs` | Published model configuration, pretrained-weight loading, and differentiable Llama execution |
| `crates/dabble/tests/backends/` | Checks that the production implementation agrees with independent evidence |
| `crates/dabble/tests/reference/` | Tooling that runs official Transformers to generate comparison artifacts |
| `crates/dabble/examples/` | User-facing examples composing a training loop from the public API |

The backend is explicitly enabled with `--features candle`. Library users import its operations from `dabble::backends::candle` and learning rules from `dabble::train`. Keeping this dependency optional preserves a small default framework crate and leaves the implementation boundary visible without adding a generic service or plugin system.

## What this backend does

A **checkpoint** is a saved set of model parameters. Loading pretrained parameters lets us start with a model that has already learned language. This is different from inventing a small network just to exercise a training loop.

SmolLM2 uses the published Llama architecture. The Rust adapter implements that parameter layout with Candle's differentiable operations:

| Component | Purpose and implementation choice |
| --- | --- |
| Causal attention | Each position can use earlier tokens, so the answer cannot leak into the scores used to predict it. |
| Grouped-query attention | Several query heads share key/value heads. The adapter preserves the checkpoint's exact grouping. |
| Rotary position embeddings | Position-dependent rotations let attention use token order. The differentiable operation preserves gradients through those rotations. |
| RMS normalization | Rescales activations to keep their magnitude controlled. The training path explicitly uses the differentiable implementation. |
| Gated feed-forward layers | A learned gate controls which intermediate features contribute to each token representation. The configured SiLU activation is preserved. |
| Tied embeddings | Input lookup and output scoring share one parameter table. Both uses contribute to the same gradient, and the optimizer updates it once. |

F32 computation is verified on CPU. The loader promotes the checkpoint's floating-point weights to that explicit training precision. It supports the unsharded configuration profile used by this checkpoint; it does not claim support for every Llama variant. The optional `cuda` feature is a build integration point and has not been validated on NVIDIA hardware.

## Prepare the official model and independent reference

Install rustup and uv, then run the following commands from the repository root. The pinned Rust 1.98.1 toolchain is used on Mac and Linux; Candle's x86 code requires newer intrinsic APIs than the repository's original Rust 1.92 toolchain provided.

```sh
uv run --python 3.12 crates/dabble/tests/reference/prepare_smollm2.py \
    --download --output-dir /tmp/dabble-smollm2-reference

export DABBLE_REFERENCE_DIR=/tmp/dabble-smollm2-reference
export DABBLE_MODEL_DIR="$(python3 - <<'PY'
import json, os, pathlib
reference = json.loads((pathlib.Path(os.environ['DABBLE_REFERENCE_DIR']) / 'reference.json').read_text())
print(reference['model_directory'])
PY
)"
```

Use an empty output directory. The script downloads the pinned public checkpoint to the Hugging Face cache, runs Transformers 4.57.1 with PyTorch 2.9.1 on CPU, and saves the reference outputs, every parameter gradient, and every parameter after one SGD update. Expect approximately another gigabyte of generated gradient/update files. If the checkpoint is already available, pass `--model-dir` instead of `--download`.

The reference uses fixed text completions, including different response lengths, to make numerical comparisons repeatable. Those are controlled inputs to an actual pretrained model. The separate example below samples its own responses from the model.

## Run a sampled RL update

```sh
cargo run --locked --release -p dabble --features candle --example smollm2_rlvr -- \
    --model-dir "$DABBLE_MODEL_DIR"

cargo run --locked --release -p dabble --features candle --example smollm2_rlvr -- \
    --model-dir "$DABBLE_MODEL_DIR" --objective reinforce
```

The example asks the model to complete two short capital-city prompts with one token. It samples several attempts per prompt, decodes them using the official tokenizer, and scores exact matches against the expected answer. A wrong completion receives zero reward; a tokenization or model error stops the run. This makes the verifier's role explicit.

Next it computes group-relative advantages, scores the sampled tokens again, checks agreement with the recorded sampling probabilities, and performs one update. It reports the objective before and after that update on the **same sampled responses**. Lowering this objective verifies the update path; it does not establish improved reasoning or performance on unseen questions. Groups with identical rewards supply no relative learning signal. If the entire sampled batch has no signal, the example reports an error and applies no update.

On the local Mac, the default clipped-objective example sampled 16 responses and lowered its fixed-rollout loss from approximately zero to **-0.04018**. This is a correctness smoke run, not a throughput or quality benchmark. Timing output is included for inspection, but a performance comparison needs matched workloads, repeated runs, and controlled thread settings.

On macOS, `--features accelerate` explicitly enables Candle's Apple Accelerate support. It is optional; device/backend selection is never an automatic fallback.

## Customize the training loop

The caller owns the model, optimizer, reward function, sampling parameters, and policy version. `TokenBatch` preserves token IDs and right-pads sequences. Its response mask determines which next-token predictions contribute to training; prompt tokens and padding do not contribute loss.

`TokenSampler::new(&logits, temperature, version)` prepares a distribution from one vocabulary row. Calling `sampler.sample(&mut rng)` repeatedly draws independent tokens without repeating normalization, host transfer, and distribution construction. This is useful when several attempts start from the same prompt. The sampler is an immutable snapshot: construct a new one after changing the context, temperature, or model weights. Otherwise it still draws from the previous distribution.

The core of an update, once its tensors and optimizer are prepared, is:

```rust
let logits = model.forward(batch.input_ids())?;
let current = batch.log_probabilities(&logits, temperature)?;
let per_token = clipped_surrogate(&current, &behavior, &advantages, clipping)?;
let loss = batch.mean_response_loss(&per_token)?;
let gradients = loss.backward()?;
validate_gradients(&variables, &gradients)?;
optimizer.step(&gradients)?;
```

A **logit** is a raw output score before conversion to probabilities. **Backward** uses automatic differentiation to compute how changing the weights affects the loss. The **optimizer** applies an update based on those gradients. These remain separate operations, so users can inspect or replace the objective without replacing model execution.

`clipped_surrogate` produces one loss value per predicted token and treats behavior probabilities and advantages as fixed data. `mean_response_loss` averages within each response and then across responses. Normalization occurs at this one visible step; advantages are not secretly pre-scaled elsewhere. A user-written REINFORCE loss in the example replaces the clipped loss with an ordinary tensor function. It does not register an algorithm or alter backend dispatch.

The scalar and tensor objectives share a validated `ClipRange`. The existing scalar reference remains independently useful for checking tensor loss values and derivatives.

Three numerical details preserve this learning contract:

- At an exact clipping boundary, the implementation retains the unclipped gradient, matching the scalar objective and [PyTorch's clamp convention](https://github.com/pytorch/pytorch/blob/v2.9.1/tools/autograd/derivatives.yaml#L398). A boundary has no unique mathematical slope. Choosing the same convention explicitly prevents switching tensor engines from quietly changing the update at that point.
- Equal-reward groups produce exactly zero centered, leave-one-out, and GRPO advantages. For example, seven attempts that all score 1 supply no evidence that one attempt was better. Rounded arithmetic must not invent a preference. This also means an entirely correct or entirely incorrect group supplies no relative learning signal; raw-reward REINFORCE still uses its original rewards.
- Finite-value checks inspect individual values rather than adding their magnitudes. Large valid values can overflow when added, even if their average is representable. The loss reduction divides each response's contributions by its response length and the batch size before summing, preserving equal total weight per response. It checks the final loss as well; NaN or infinite values remain errors.

## Verify the full pretrained model

```sh
cargo test --locked --release -p dabble --features candle --test pretrained -- --ignored --nocapture
```

The explicit test requires the two environment variables above. CI prepares the official checkpoint and independent reference, then runs this test; the test's `ignore` attribute prevents ordinary offline test commands from unexpectedly requiring a model download.

Verification checks the pinned checkpoint/configuration hashes, token alignment, response masks, all logits, all 272 gradient tensors, every updated parameter, updated logits, and the post-update objective. Scoring a prompt alone must also agree with the official full-batch reference, demonstrating that future response tokens and right padding do not change its predictions. Separate tensor tests check clipping signs and exact boundaries in F32/F64, frozen behavior/advantage data, mask gradients, temperature, large finite values, invalid input, and missing or nonfinite gradients.

Observed with the default CPU backend on the local Apple Silicon Mac:

| Comparison against official Transformers | Observed maximum error |
| --- | --- |
| Logits | 0.00006056 |
| Token log probabilities | 0.00007343 |
| Gradient components | 0.0008287 |
| Full-gradient relative L2 error | 0.007908% |
| Updated parameter values | 0.0000001192 |

The controlled reference loss decreased from zero to **-0.13298** in both implementations, within the test's stated tolerance. This reference batch differs from the sampled example above.

F32 computations on different libraries and CPU architectures can accumulate rounding differences. Gradient components near zero can have a misleadingly large percentage difference. The gradient checks therefore bound each tensor's RMS error by an absolute floor of 0.0000001 plus 0.1% of its reference RMS, and its largest component error by 0.00001 plus 0.1% of its reference peak. Checking both prevents an average from hiding a large outlier. Updated parameters are additionally compared element by element with an absolute-plus-relative tolerance of 0.000001.

Logits and token log probabilities use a per-value absolute bound of 0.0005 plus 0.01% of the reference magnitude. Full logits must also meet a relative L2 error limit of 0.003%, before and after the update. Loss values must agree within 0.0001. The whole-output check prevents the per-value allowance near zero from concealing a widespread discrepancy. These are numerical agreement checks, not a claim of bitwise equality; checkpoint hashes, shapes, parameter inventory, and masks are checked separately and exactly.

## Current limits and failure behavior

- The example runs one synchronous, single-token-action RLVR update. Sustained training, EOS-based generation, tool-use episodes, and held-out evaluation are subsequent work.
- The model uses differentiable dense attention and has no persistent KV cache. This avoids stale-cache state across updates but is not an optimized generation engine. The example reuses a prompt's distribution across its sampled group.
- CPU sampling transfers one vocabulary row to the host per `TokenSampler` construction, then reuses it for draws from the same context and policy version. GPU sampling, mixed-precision training, fused backward kernels, and distributed execution require separate implementation and measurement.
- Tensor validation reduces values on the compute device and reads scalars. These checks and synchronization costs are explicit; they have not been profiled on a GPU.
- The caller must not mutate weights during a rollout or publish a new policy version before an optimizer step succeeds. All intended gradients are checked before an update. If the optimizer/backend fails during mutation, stop the run and discard or recover the model; the native optimizer does not provide a transactional rollback.
- Training checkpoint/resume is not implemented. The original downloaded checkpoint is read-only input; generated reference tensors are verification artifacts, not resumable training state.
