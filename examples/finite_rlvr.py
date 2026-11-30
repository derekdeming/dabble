"""Finite mathematical experiment; this is not a language-model benchmark."""

import torch

from dabble.train import ClipRange, Estimator, clipped_surrogate, estimate_advantages


def main():
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(7)
    logits = torch.nn.Parameter(torch.zeros(100, 10, dtype=torch.float64))
    answers = (torch.arange(100) // 10 + torch.arange(100) % 10) % 10
    optimizer = torch.optim.SGD([logits], lr=10.0)
    initial = logits.softmax(-1)[torch.arange(100), answers].mean().item()
    for _ in range(300):
        log_probs = logits.log_softmax(-1)
        actions = torch.multinomial(
            log_probs.detach().exp(), 8, replacement=True, generator=generator
        )
        rewards = (actions == answers[:, None]).double()
        advantages = estimate_advantages(rewards, Estimator.GRPO)
        selected = log_probs.gather(1, actions)
        loss = clipped_surrogate(selected, selected.detach(), advantages, ClipRange(0.2)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not torch.isfinite(logits.grad).all().item():
            raise ValueError("invalid finite-policy gradient")
        optimizer.step()
        if not torch.isfinite(logits).all().item():
            raise ValueError("finite optimizer produced nonfinite parameters")
    final = logits.softmax(-1)[torch.arange(100), answers].mean().item()
    if final <= initial:
        raise ValueError("the finite training experiment did not improve its objective")
    print(f"finite training-task reward: {initial:.6f} -> {final:.6f}; 240000 sampled actions")


if __name__ == "__main__":
    main()
