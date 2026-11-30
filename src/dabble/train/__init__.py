"""Learning rules and updates. Callers own the training loop and objective."""

from .advantages import Estimator, estimate_advantages
from .objectives import ClipRange, clipped_surrogate
from .update import Trainer, TrainingBatch, UpdateResult

__all__ = [
    "ClipRange",
    "Estimator",
    "Trainer",
    "TrainingBatch",
    "UpdateResult",
    "clipped_surrogate",
    "estimate_advantages",
]
