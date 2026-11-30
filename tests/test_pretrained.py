"""Adapter, loss, all-gradient, and update parity against an independent reference script.

Both paths use the official Transformers model. This verifies Dabble's contracts,
not an independently implemented transformer or a GPU performance claim.
"""

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from dabble.data import TokenBatch
from dabble.generation import sample_next_tokens
from dabble.models import load_model, score_tokens
from dabble.train import (
    ClipRange,
    Estimator,
    Trainer,
    TrainingBatch,
    clipped_surrogate,
    estimate_advantages,
)

pytestmark = pytest.mark.pretrained


def test_official_model_logits_all_gradients_and_accumulated_update():
    if not os.environ.get("DABBLE_MODEL_DIR") or not os.environ.get("DABBLE_REFERENCE_DIR"):
        pytest.skip("explicitly supply the official model and independent reference directories")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    directory, reference_dir = (
        Path(os.environ["DABBLE_MODEL_DIR"]),
        Path(os.environ["DABBLE_REFERENCE_DIR"]),
    )
    report = json.loads((reference_dir / "reference.json").read_text())
    assert (
        report["version"] == 1 and report["revision"] == "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
    )
    for name, key in (("model.safetensors", "weights_sha256"), ("config.json", "config_sha256")):
        with (directory / name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == report[key]
    model = load_model(directory, device=torch.device("cpu"))
    parameters = dict(model.named_parameters())
    assert len(parameters) == report["parameter_tensors"]
    assert sum(p.numel() for p in parameters.values()) == report["parameters"]
    tokens = TokenBatch.from_sequences(
        report["sequences"],
        report["response_starts"],
        vocabulary_size=model.config.vocab_size,
        device=torch.device("cpu"),
    )
    outputs = load_file(reference_dir / "outputs.safetensors")
    with torch.no_grad():
        logits = model(tokens.input_ids, use_cache=False).logits
    torch.testing.assert_close(logits, outputs["logits"], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(tokens.response_mask.float(), outputs["mask"], atol=0, rtol=0)
    torch.testing.assert_close(
        tokens.log_probabilities(logits, 1.0), outputs["behavior"], atol=2e-5, rtol=2e-5
    )
    rewards = torch.tensor(report["rewards"], dtype=torch.float32).reshape(-1, 2)
    advantages = estimate_advantages(rewards, Estimator.GRPO).flatten()
    torch.testing.assert_close(advantages, torch.tensor(report["advantages"]))
    batch = TrainingBatch(tokens, outputs["behavior"], advantages, 0)

    class ReferenceSGD(torch.optim.SGD):
        def step(self, closure=None):
            with safe_open(reference_dir / "gradients.safetensors", framework="pt") as expected:
                for name, parameter in parameters.items():
                    torch.testing.assert_close(
                        parameter.grad, expected.get_tensor(name), atol=1e-5, rtol=1e-3, msg=name
                    )
            return super().step(closure)

    trainer = Trainer(
        model,
        ReferenceSGD(model.parameters(), lr=report["learning_rate"]),
        temperature=report["temperature"],
    )

    def objective(current, behavior, advantage):
        return clipped_surrogate(current, behavior, advantage, ClipRange(report["clip_epsilon"]))

    result = trainer.update(batch, objective, microbatch_size=3)
    assert result.policy_version == 1
    assert result.loss == pytest.approx(report["loss"], abs=1e-6)
    with safe_open(reference_dir / "updated-parameters.safetensors", framework="pt") as expected:
        for name, parameter in parameters.items():
            torch.testing.assert_close(
                parameter, expected.get_tensor(name), atol=1e-6, rtol=1e-5, msg=name
            )
    with torch.no_grad():
        updated = score_tokens(model, tokens, temperature=1.0)
        loss = tokens.mean_response_loss(
            objective(
                updated, batch.behavior_log_probabilities, advantages[:, None].expand_as(updated)
            )
        )
    assert loss.item() == pytest.approx(report["updated_loss"], abs=1e-4)
    assert loss.item() < result.loss
    prompt = torch.tensor(report["sequences"][0][:5], dtype=torch.int64)
    samples = sample_next_tokens(
        model,
        prompt,
        count=8,
        temperature=0.7,
        policy_version=1,
        generator=torch.Generator().manual_seed(7),
    )
    sampled_batch = TokenBatch.from_sequences(
        [prompt.tolist() + [token] for token in samples.tokens.tolist()],
        [5] * 8,
        vocabulary_size=model.config.vocab_size,
        device=torch.device("cpu"),
    )
    with torch.no_grad():
        scored = score_tokens(model, sampled_batch, temperature=0.7)[:, -1]
    torch.testing.assert_close(scored, samples.behavior_log_probabilities, atol=2e-4, rtol=2e-4)
    print(
        f"verified {len(parameters)} parameter gradients and updates; loss {result.loss:.8f} -> {loss.item():.8f}"
    )
