"""Local generation; the caller owns scheduling and the policy version."""

from .sampling import TokenSamples, sample_next_tokens

__all__ = ["TokenSamples", "sample_next_tokens"]
