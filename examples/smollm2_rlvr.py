"""One sampled RLVR update on published weights; custom objectives are ordinary functions."""

import argparse
from functools import partial
from pathlib import Path

import torch
from transformers import AutoTokenizer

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--objective", choices=("clipped", "reinforce"), default="clipped")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("need at least two samples per task")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    model = load_model(args.model_dir, device=device)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, local_files_only=True, trust_remote_code=False
    )
    generator = torch.Generator(device=device).manual_seed(args.seed)
    sequences, starts, probabilities, rewards = [], [], [], []
    for prompt, answer in (
        ("The capital of France is", "Paris"),
        ("The capital of Germany is", "Berlin"),
    ):
        ids = tokenizer.encode(prompt, add_special_tokens=True)
        samples = sample_next_tokens(
            model,
            torch.tensor(ids, device=device),
            count=args.samples,
            temperature=1.0,
            policy_version=0,
            generator=generator,
        )
        actions = samples.tokens.tolist()
        group_rewards = [float(tokenizer.decode([token]).strip() == answer) for token in actions]
        rewards.append(group_rewards)
        probabilities.append(samples.behavior_log_probabilities)
        for token in actions:
            starts.append(len(ids))
            sequences.append(ids + [token])
        print(f"{prompt}: {sum(group_rewards):.0f}/{args.samples} verified answers")
    tokens = TokenBatch.from_sequences(
        sequences, starts, vocabulary_size=model.config.vocab_size, device=device
    )
    behavior = torch.zeros(tokens.response_mask.shape, device=device)
    behavior[tokens.response_mask] = torch.cat(probabilities)
    advantages = estimate_advantages(torch.tensor(rewards, device=device), Estimator.GRPO).flatten()
    if not advantages.any().item():
        raise ValueError(
            "sampled groups have no reward variation; choose another explicit sample budget or seed"
        )
    batch = TrainingBatch(tokens, behavior, advantages, 0)

    def reinforce(current, behavior, advantage):
        return -current * advantage.detach()

    objective = (
        partial(clipped_surrogate, clipping=ClipRange(0.2))
        if args.objective == "clipped"
        else reinforce
    )
    trainer = Trainer(model, torch.optim.SGD(model.parameters(), lr=1e-4), temperature=1.0)
    result = trainer.update(batch, objective, microbatch_size=4)
    with torch.no_grad():
        current = score_tokens(model, tokens, temperature=1.0)
        after = tokens.mean_response_loss(
            objective(current, behavior, advantages[:, None].expand_as(current))
        ).item()
    if after >= result.loss:
        raise ValueError("the controlled one-step objective did not improve")
    print(
        f"policy 0 -> {result.policy_version}; fixed-rollout loss {result.loss:.8f} -> {after:.8f}"
    )
    print("CPU/local update evidence is not held-out quality or distributed GPU evidence.")


if __name__ == "__main__":
    main()
