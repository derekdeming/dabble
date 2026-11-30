# Continuous integration

[The training workflow](../../.github/workflows/training.yml) runs on pull requests and pushes to `main`. It installs Python 3.12 with uv, uses the locked CPU environment, and runs focused targets for learning contracts, rollout/update lifecycle, and real CPU process groups. It then prepares the pinned official SmolLM2 checkpoint and independent artifacts for local and distributed model checks.

The workflow uses read-only repository permissions, pinned action commits, a job timeout, and concurrency cancellation for the same ref. `OMP_NUM_THREADS` bounds per-worker CPU work. Native torchrun tests use two workers for data/pipeline/context/expert paths and three for this model's attention tensor split. No Docker build or GPU job runs.

The sampled RLVR example is run with both the clipped and user-defined objectives. The finite experiment remains a separate mathematical demonstration. Ruff checks Python formatting and imports; the package is built to verify its source layout and metadata.

A green run establishes only the listed CPU checks. It does not establish CUDA/NCCL behavior, FSDP2 correctness, multi-node throughput, checkpoint recovery, or held-out quality improvement. Documentation rendering is reviewed separately.

Future GPU jobs need explicit hardware, dependency pins, workload, deadlines, and owned teardown on success/failure/cancellation. Cancelling a GitHub runner is not evidence that a remote GPU allocation stopped. Keep untrusted pull-request code away from privileged credentials. Respect the repository rule that Docker builds/tests require exactly eight configured jobs/workers.
