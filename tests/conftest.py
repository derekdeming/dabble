import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def launch_workers():
    def launch(script: Path, *arguments: str, timeout: int = 120, workers: int = 2):
        environment = dict(
            os.environ,
            TORCHELASTIC_ENABLE_FILE_TIMER="1",
            OMP_NUM_THREADS="1",
            GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo",
        )
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--rdzv-backend=c10d",
                "--rdzv-endpoint=127.0.0.1:0",
                "--local-addr=127.0.0.1",
                "--nnodes=1",
                f"--nproc-per-node={workers}",
                "--max-restarts=0",
                "--monitor-interval=0.2",
                str(script),
                *arguments,
            ],
            env=environment,
            text=True,
            capture_output=True,
            timeout=timeout,
        )

    return launch
