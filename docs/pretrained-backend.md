# Official pretrained model execution

Dabble loads published weights through Transformers and executes them with PyTorch. The implemented reference model is `HuggingFaceTB/SmolLM2-135M`, revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. Its 134,515,008 parameters occupy 272 distinct trainable tensors. There is no custom transformer or randomly initialized replacement model.

## Prepare the independent reference

From the repository root:

```sh
uv sync --locked --extra cpu
export DABBLE_REFERENCE_DIR=/tmp/dabble-reference
uv run --locked --extra cpu python tests/reference/prepare_smollm2.py \
    --download --output-dir "$DABBLE_REFERENCE_DIR"
export DABBLE_MODEL_DIR="$(uv run --locked --extra cpu python -c \
    'import json, os, pathlib; print(json.loads((pathlib.Path(os.environ["DABBLE_REFERENCE_DIR"]) / "reference.json").read_text())["model_directory"])')"
```

Use an empty output directory. The script downloads the pinned public model, independently constructs fixed token sequences and an RL objective, and writes logits, all parameter gradients, and updated weights as test artifacts. It does not import Dabble. The script and production path use the pinned PyTorch 2.10.0 / Transformers 4.57.1 environment, while calculating batching and loss separately.

For an already downloaded model, replace `--download` with `--model-dir /absolute/path/to/model`. The loader uses local safetensors, rejects missing/unexpected/mismatched parameters, disables remote model code, and rejects nonfinite weights. It does not initialize missing weights or select another device after failure.

Checkpoint SHA-256: `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1`.
Configuration SHA-256: `1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843`.

## Run the model checks

```sh
uv run --locked --extra cpu pytest tests/test_pretrained.py -s
uv run --locked --extra cpu pytest tests/test_distributed_pretrained.py -s
```

The first target compares logits, selected-token probabilities, all gradients, and one update with uneven microbatches of three and one responses. It also checks sampled/scored probability agreement at non-unit temperature. The distributed target checks equivalent updates using two data ranks, three tensor ranks, and two pipeline stages. SmolLM2 has nine attention heads and three key/value heads, so a two-way attention tensor split is invalid.

Both paths use the official model implementation. The independence is in the reference batching/loss/update calculation, not a second transformer implementation. Model tests require published weights; synthetic tensors are used only for isolated numerical/collective contracts.

Declared tolerances are in the owning tests. Local logits/probabilities use absolute and relative tolerances of `2e-5`; distributed tensor reductions allow `5e-4` absolute / `1e-4` relative forward error. All-gradient checks use `1e-5` absolute / `1e-3` relative tolerance, and updated parameters use `1e-6` / `1e-5`. Sampling/scoring allows `2e-4`. These bounds account for floating-point reduction order and are not claims of bitwise agreement.

## Run a sampled RLVR update

```sh
uv run --locked --extra cpu python examples/smollm2_rlvr.py \
    --model-dir "$DABBLE_MODEL_DIR" --device cpu
uv run --locked --extra cpu python examples/smollm2_rlvr.py \
    --model-dir "$DABBLE_MODEL_DIR" --device cpu --objective reinforce
```

The task is explicitly a one-token answer after a prompt. Each prompt's distribution is computed once and reused for its group. Exact token IDs, behavior log probabilities, and the policy version are retained. The example verifies capital-city answers, calculates advantages, and applies an update with either the clipped objective or a plain user-defined function.

A group with no reward variation carries no relative learning signal. The example reports that condition without changing the seed, inventing rewards, or silently drawing another group. Explicitly choose a different seed or sample count when exploring this behavior.

## Customize the local training loop

Import `TokenBatch` from `dabble.data`, model functions from `dabble.models`, sampling from `dabble.generation`, and learning operations from `dabble.train`. A `Trainer` owns one optimizer and version; it does not own an opaque end-to-end experiment. A custom objective accepts current log probabilities, fixed behavior log probabilities, and fixed advantages, then returns per-token losses. Response masking and normalization remain in `TokenBatch`.

Evaluation mode disables dropout while gradients remain enabled. The same policy distribution is used for sampling and scoring. All intended gradients are validated before `optimizer.step()`. If the native optimizer fails during mutation, the trainer is poisoned and cannot publish or reuse an uncertain policy version.

The local `Trainer` does not automatically wrap distributed models. Distributed recipes own collective normalization and native schedule execution explicitly; see [distributed execution](distributed.md).

## Evidence boundaries

The tests establish CPU numerical and multi-process Gloo behavior for this checkpoint and these layouts. They do not establish CUDA/FSDP2 correctness, multi-node operation, resumed training, held-out quality improvement, or comparative speed. The sampled task and fixed-batch improvement are correctness checks. Long responses, a serving engine, sustained learning, and recovery need separate validation.
