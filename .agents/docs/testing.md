# Testing Dabble

Select tests by the behavior that changed. Do not run an unrestricted backend suite. The following targets are independently runnable from the repository root with the CPU extra installed.

| Changed behavior | Focused command | Evidence |
| --- | --- | --- |
| Advantages, clipping, masks, temperature | `uv run --locked --extra cpu pytest tests/test_learning.py` | Exact expected gradients, finite differences, constant groups, invalid numerics, response normalization |
| Episode lifecycle or group provenance | `uv run --locked --extra cpu pytest tests/test_rollouts.py` | Completion at the budget boundary, truncation, stale/mixed versions, verifier failures |
| Accumulation or optimizer lifecycle | `uv run --locked --extra cpu pytest tests/test_update.py` | Accumulation equivalence, missing-gradient rejection, stale batches, poisoned optimizer outcomes |
| Layouts or collective operations | `uv run --locked --extra cpu pytest tests/test_distributed.py` | Real two-process Gloo attention/expert gradients, empty expert destinations, capacity rejection, worker failure and watchdog termination |
| Official model integration | `uv run --locked --extra cpu pytest tests/test_pretrained.py -s` | Published checkpoint identity, logits, every gradient, one update, sampled/scored agreement |
| Model partitioning | `uv run --locked --extra cpu pytest tests/test_distributed_pretrained.py -s` | DDP, tensor and pipeline updates against the independent single-device reference |

The last two targets require `DABBLE_MODEL_DIR` and `DABBLE_REFERENCE_DIR`; prepare them with [the pretrained guide](../../docs/pretrained-backend.md). Missing artifacts are reported as skipped tests, not passing model checks. Explicitly run and inspect these targets before claiming model validation.

For Python changes, run Ruff on affected files; CI checks the whole small source/test/example tree for consistent formatting. Do not broaden numerical/model tests after they pass unless a later change or unresolved concern justifies it.

## Independent evidence

The reference generator uses published SmolLM2 weights and the official Transformers model, with independently written batching and loss calculations. Dabble's tests verify its adapters, objectives, normalization, gradients, and update ownership. They do not provide a second implementation of the transformer itself.

Synthetic tensors test operators and failure paths. They must not replace pretrained-model validation. Scalar exact enumeration and finite differences are useful independent checks on learning mathematics. Preserve their assumptions and tolerances before inspecting results.

## Distributed lifecycle

Tests launch actual torchrun workers with fixed allocations and zero restarts. Local tests choose loopback explicitly, avoiding hostname-dependent rendezvous. Every runtime has collective and job deadlines. Failure and deadline cases must terminate siblings, return a failing process status, and finish within the outer test timeout. No background cluster job is created.

CPU/Gloo evidence does not validate CUDA/NCCL, FSDP2 device lifetimes, peak GPU memory, or multi-node execution. Run the documented GPU recipe on real NVIDIA hardware before advertising those combinations. A hardware test that was not run remains a validation gap.

## Future recovery and publication

Checkpoint/resume needs continuous-versus-resumed update comparisons, including RNG and data position. Weight publication needs complete inventory, version acknowledgement, cache invalidation, and incomplete-transfer tests. These protocols are not implemented by the current numerical tests.

Documentation changes need source/link verification and rendered math/table review. Do not add tests that merely assert prose wording.
