# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.10.0", "transformers==4.57.1", "huggingface-hub==0.36.0", "safetensors==0.7.0", "numpy==2.3.5"]
# ///
"""Independent reference using an official pretrained model and Transformers.

Model weights and generated tensors belong outside the repository's tracked files.
No model architecture or random parameter initialization is defined in this script.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(model_directory, output_directory):
    if output_directory.exists() and any(output_directory.iterdir()):
        raise ValueError("choose an empty output directory for the reference artifacts")
    output_directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        model_directory, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_directory,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    prompts = ["The capital of France is", "The capital of Germany is"]
    responses = [[" Paris", " London, England"], [" Berlin", " Paris, France"]]
    expected_answers = ["Paris", "Berlin"]
    sequences, starts, rewards = [], [], []
    for prompt, candidates, answer in zip(prompts, responses, expected_answers, strict=True):
        prefix = tokenizer.encode(prompt, add_special_tokens=True)
        for candidate in candidates:
            tokens = tokenizer.encode(prompt + candidate, add_special_tokens=True)
            assert tokens[: len(prefix)] == prefix, "tokenization changed the prompt boundary"
            sequences.append(tokens)
            starts.append(len(prefix))
            rewards.append(float(candidate.strip() == answer))
    length = max(map(len, sequences))
    inputs = torch.zeros((len(sequences), length), dtype=torch.int64)
    response_mask = torch.zeros((len(sequences), length - 1), dtype=torch.float32)
    for row, (sequence, start) in enumerate(zip(sequences, starts, strict=True)):
        inputs[row, : len(sequence)] = torch.tensor(sequence)
        response_mask[row, start - 1 : len(sequence) - 1] = 1.0
    # All valid tokens precede right padding. Causality prevents them attending to padding.
    temperature, epsilon, learning_rate = 1.0, 0.2, 1e-4
    grouped_rewards = torch.tensor(rewards, dtype=torch.float64).reshape(-1, 2)
    advantages = (
        (
            (grouped_rewards - grouped_rewards.mean(1, keepdim=True))
            / (grouped_rewards.std(1, correction=0, keepdim=True) + 1e-8)
        )
        .flatten()
        .float()
    )

    def score(logits):
        return (
            (logits[:, :-1] / temperature)
            .log_softmax(-1)
            .gather(-1, inputs[:, 1:, None])
            .squeeze(-1)
        )

    def objective(current, behavior):
        ratio = (current - behavior).exp()
        terms = -torch.minimum(
            ratio * advantages[:, None], ratio.clamp(1 - epsilon, 1 + epsilon) * advantages[:, None]
        )
        return ((terms * response_mask).sum(1) / response_mask.sum(1)).mean()

    logits = model(inputs, use_cache=False).logits
    current = score(logits)
    behavior = current.detach().clone()
    loss = objective(current, behavior)
    print(
        f"Loaded {MODEL_ID}: {sum(p.numel() for p in model.parameters()):,} pretrained parameters",
        flush=True,
    )
    loss.backward()
    parameters = dict(model.named_parameters())
    gradients = {}
    for name, parameter in parameters.items():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise ValueError(f"missing/nonfinite gradient: {name}")
        gradients[name] = parameter.grad.detach().contiguous()
    save_file(gradients, output_directory / "gradients.safetensors")
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    optimizer.step()
    save_file(
        {name: value.detach().contiguous() for name, value in parameters.items()},
        output_directory / "updated-parameters.safetensors",
    )
    with torch.no_grad():
        updated_logits = model(inputs, use_cache=False).logits
        updated_loss = objective(score(updated_logits), behavior)
    if not updated_loss < loss.detach():
        raise ValueError("the controlled reference update did not lower its objective")
    save_file(
        {
            "logits": logits.detach().contiguous(),
            "behavior": behavior,
            "mask": response_mask,
            "updated_logits": updated_logits.contiguous(),
        },
        output_directory / "outputs.safetensors",
    )
    report = {
        "version": 1,
        "model_id": MODEL_ID,
        "revision": REVISION,
        "model_directory": str(model_directory.resolve()),
        "weights_sha256": checksum(model_directory / "model.safetensors"),
        "config_sha256": checksum(model_directory / "config.json"),
        "torch_version": torch.__version__,
        "transformers_version": "4.57.1",
        "parameters": sum(p.numel() for p in parameters.values()),
        "parameter_tensors": len(parameters),
        "sequences": sequences,
        "response_starts": starts,
        "rewards": rewards,
        "advantages": advantages.tolist(),
        "temperature": temperature,
        "clip_epsilon": epsilon,
        "learning_rate": learning_rate,
        "loss": loss.detach().item(),
        "updated_loss": updated_loss.item(),
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output_directory / "reference.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model-dir", type=Path)
    model.add_argument(
        "--download", action="store_true", help="download the pinned official checkpoint"
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()
    model_directory = arguments.model_dir
    if arguments.download:
        model_directory = Path(
            snapshot_download(
                repo_id=MODEL_ID,
                revision=REVISION,
                allow_patterns=[
                    "config.json",
                    "model.safetensors",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "generation_config.json",
                ],
                max_workers=4,
            )
        )
    prepare(model_directory, arguments.output_dir)
