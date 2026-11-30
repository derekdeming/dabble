# Continuous integration

Continuous integration (CI) runs repeatable checks on a proposed change. Its value is catching regressions before merging; a green job proves only what the job actually exercises.

## Current workflow

[`Rust training checks`](../../.github/workflows/rust.yml) is the repository's workflow. It runs on pushes to `main` and on pull requests, including documentation changes: there is no path filter. It uses `ubuntu-latest`, installs Rust 1.98.1, and gives the `reference` job a 20-minute timeout. `CARGO_BUILD_JOBS=4` bounds Cargo compilation; these are native runner commands, not Dockerized tests.

| Check | What it covers |
| --- | --- |
| Formatting and Clippy | Rust formatting and compiler-backed lint checks for the five existing crates, including test targets with the Candle feature enabled |
| `dabble-train`: `numerics`, `groups` | Scalar numerical calculations and training group contracts |
| `dabble-agent`: `rollouts` | Local episode lifecycle and verifier behavior |
| `dabble-lab`: `experiments` | Exact estimator comparison, finite learning, and atomic policy updates |
| `dabble-train`: `tensor_contracts` | Tensor losses, masks, response normalization, sampling, and gradient validation |
| `dabble-train`: `pretrained` | Official checkpoint identity, logits, all parameter gradients, and one update against an independently prepared Transformers reference |
| `smollm2_rlvr` examples | Sampled CPU RLVR with the clipped objective and a user-supplied objective |

These are selected integration targets, not an unrestricted backend test sweep. See [testing](testing.md) for local commands and how to select the relevant target.

The workflow grants read-only repository contents permission and pins the checkout action to a commit. Its concurrency group includes the workflow and Git ref; a newer run for that same group cancels an older in-progress run. Push and pull-request refs can differ, so this does not guarantee one run total per source commit.

The pretrained checks download the pinned public checkpoint and prepare independent CPU reference artifacts using pinned Python dependencies. They are explicitly invoked rather than run by ordinary offline test commands. See [the pretrained guide](../../docs/pretrained-backend.md) for setup, numerical tolerances, and limits.

There are no GPU runners, external job submitters, hardware labels, or remote serving checks. A green result does not establish CUDA correctness, multi-node behavior, checkpoint recovery, or a performance improvement. The workflow also does not check Markdown links or rendered equations; review those explicitly for documentation changes.

## Extending coverage to GPU backends

Keep CPU contract checks runnable without GPU dependencies. Introduce a GPU job with the first capability that needs hardware evidence, rather than creating empty workflow scaffolding. Pin its software environment and record the model revision, precision, GPU type/count, interconnect, and command.

Choose the smallest hardware setup that exercises the changed behavior. A tensor mapping test might need one GPU; a sharding change needs the actual process group; cross-node transfer needs two nodes. Small tests reduce cost and make failure diagnosis easier, but cannot establish a property they never exercise.

Remote jobs need owned teardown on success, failure, timeout, and cancellation. Cancelling a GitHub runner is not proof that an externally submitted GPU job stopped. Upload diagnostic artifacts without secrets or sensitive training data, and distinguish an unavailable runner from a failed test.

Keep untrusted pull-request code away from privileged credentials. Any future privileged dispatch path must define which revision runs and which scripts are trusted. GitHub documents why checking out untrusted code in privileged workflows is dangerous in its [secure-use guidance](https://docs.github.com/en/actions/reference/security/secure-use).

YAML anchors are supported in GitHub Actions; they are not a reason to duplicate workflow configuration. Use them only when they improve readability, and check the syntax supported by the workflow engine. See [GitHub's announcement](https://github.blog/changelog/2025-09-18-actions-yaml-anchors-and-non-public-workflow-templates/).

Docker builds and Dockerized tests require exactly eight configured jobs/workers under repository policy. This is a command-execution constraint, not a claim that the optimal GPU topology uses eight devices. If a container command cannot enforce that concurrency, report the limitation instead of running it.
