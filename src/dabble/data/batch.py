"""Token identity and loss masks stay beside the PyTorch computation."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from dabble.errors import ContractError


def token_log_probabilities(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ContractError("sampling temperature must be positive and finite")
    if (
        logits.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        or logits.shape[-1] < 2
    ):
        raise ContractError("expected floating logits with at least two tokens")
    compute = logits.double() if logits.dtype == torch.float64 else logits.float()
    scaled = compute / temperature
    if not torch.isfinite(scaled).all().item():
        raise ContractError("temperature scaling produced nonfinite logits")
    result = scaled.log_softmax(-1)
    if not torch.isfinite(result).all().item():
        raise ContractError("log probabilities are nonfinite")
    return result


@dataclass(frozen=True)
class TokenBatch:
    """Right-padded prompt/response tokens. Treat tensors as owned read-only data."""

    input_ids: torch.Tensor
    response_mask: torch.Tensor

    def __post_init__(self) -> None:
        if (
            self.input_ids.ndim != 2
            or self.input_ids.dtype != torch.int64
            or self.input_ids.shape[0] == 0
            or self.input_ids.shape[1] < 2
            or self.response_mask.shape != (self.input_ids.shape[0], self.input_ids.shape[1] - 1)
            or self.response_mask.dtype != torch.bool
            or self.response_mask.device != self.input_ids.device
            or (self.input_ids < 0).any().item()
            or not self.response_mask.any(1).all().item()
        ):
            raise ContractError("invalid token batch or empty response")

    @classmethod
    def from_sequences(
        cls,
        sequences: Sequence[Sequence[int]],
        response_starts: Sequence[int],
        *,
        vocabulary_size: int,
        device: torch.device,
    ) -> "TokenBatch":
        if not sequences or len(sequences) != len(response_starts) or vocabulary_size < 2:
            raise ContractError("need aligned nonempty sequences and response boundaries")
        length = max(map(len, sequences))
        for sequence, start in zip(sequences, response_starts, strict=True):
            if (
                type(start) is not int
                or not 0 < start < len(sequence)
                or any(
                    type(token) is not int or not 0 <= token < vocabulary_size for token in sequence
                )
            ):
                raise ContractError("invalid token ID or empty prompt/response")
        ids = torch.zeros((len(sequences), length), dtype=torch.int64, device=device)
        mask = torch.zeros((len(sequences), length - 1), dtype=torch.bool, device=device)
        for row, (sequence, start) in enumerate(zip(sequences, response_starts, strict=True)):
            ids[row, : len(sequence)] = torch.tensor(sequence, dtype=torch.int64, device=device)
            mask[row, start - 1 : len(sequence) - 1] = True
        return cls(ids, mask)

    def select(self, start: int, end: int) -> "TokenBatch":
        return TokenBatch(self.input_ids[start:end], self.response_mask[start:end])

    def log_probabilities(self, logits: torch.Tensor, temperature: float) -> torch.Tensor:
        if (
            logits.ndim != 3
            or logits.shape[:2] != self.input_ids.shape
            or logits.device != self.input_ids.device
        ):
            raise ContractError("logits do not align with the token batch")
        if (self.input_ids >= logits.shape[-1]).any().item():
            raise ContractError("token ID is outside the model vocabulary")
        values = token_log_probabilities(logits[:, :-1], temperature)
        return values.gather(-1, self.input_ids[:, 1:, None]).squeeze(-1)

    def mean_response_loss(self, per_token_loss: torch.Tensor) -> torch.Tensor:
        if (
            per_token_loss.shape != self.response_mask.shape
            or per_token_loss.device != self.response_mask.device
            or not per_token_loss.is_floating_point()
            or not torch.isfinite(per_token_loss).all().item()
        ):
            raise ContractError("invalid per-token loss")
        denominator = self.response_mask.sum(1, keepdim=True) * self.input_ids.shape[0]
        weights = self.response_mask.to(per_token_loss.dtype) / denominator
        result = (per_token_loss * weights).sum()
        if not torch.isfinite(result).item():
            raise ContractError("response loss overflowed")
        return result
