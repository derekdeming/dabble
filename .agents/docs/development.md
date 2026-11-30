# Developing Dabble

Use Python 3.12 and the pinned uv environment. The production package is under `src/dabble`; recipes are under `examples`; independent numerical/model references are under `tests`. There is one production training implementation.

```sh
uv sync --locked --extra cpu
uv run --locked --extra cpu ruff check src tests examples
uv run --locked --extra cpu ruff format --check src tests examples
```

On a Linux NVIDIA host, explicitly select `--extra cuda`. Do not mix the CPU and CUDA extras or silently substitute a device. The lockfile pins PyTorch 2.10.0, including the corrected pipeline communicator startup handshake.

Read the owning implementation, its callers, and its focused tests before editing. State the invariant that changes, then modify that owner and its tests together. Use dataclasses, enums, protocols, ordinary functions, and readable names. Reuse public library APIs and preserve a small mandatory dependency surface. Do not introduce subclass registries, runtime monkey patches, or wrappers that merely rename an existing library operation.

Keep model computation, tensor losses, optimizer state, and sharding in Python/PyTorch. Keep environment interfaces independent of model and transport implementations. Introduce native code only for a real CPU workload or service requirement; no binding or Rust crate is reserved for hypothetical future use.

Invalid inputs raise explicit errors. Validate batches and gradients before mutation. A failed native optimizer may leave partial state; `Trainer` becomes unusable and must be discarded or explicitly recovered. Warnings never authorize missing probabilities, fabricated rewards, skipped parameter updates, or another backend.

Single-device work runs synchronously in-process. Do not put blocking model or environment operations onto an async event loop. New remote services need bounded work, deadlines, admission control, cancellation, tracing, and owned shutdown. The distributed runtime uses torchrun for process supervision and native collective timeouts; do not recreate its launcher.

Use clean cutovers. Persistent-format changes, destructive data operations, migrations, and history rewrites require confirmation. No Dabble checkpoint/resume format is implemented; Hugging Face files are read as the existing published-model contract. Do not turn verification artifacts into training checkpoints.

Choose the relevant commands from [testing](testing.md). Run only changed and closely adjacent targets. Tests should establish numerical or behavioral contracts, not implementation snapshots. Docker builds/tests still require exactly eight configured jobs/workers; local torchrun worker counts follow the layout being tested.

Documentation must explain the problem, mechanism, benefit, tradeoff, and evidence in plain language. Define mathematical symbols and keep intuition useful without the equations. Use GitHub-supported math and check rendered changes. Keep formulas in their owning guide rather than reproducing several versions.

Use `ddeming/<feature>` branches and descriptive pull request titles. Explain final behavior, meaningful validation, and material gaps. Refer to pull requests by title/link, never by sequential numbering. Do not present CPU checks as GPU evidence or throughput claims.
