import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.pretrained


@pytest.mark.parametrize("mode", ["data", "tensor", "pipeline", "expert_tensor"])
def test_distributed_update_matches_official_reference(mode, launch_workers):
    if not os.environ.get("DABBLE_MODEL_DIR") or not os.environ.get("DABBLE_REFERENCE_DIR"):
        pytest.skip("requires the pinned official model and independent reference")
    result = launch_workers(
        Path(__file__).parent / "distributed/pretrained.py",
        mode,
        workers=3 if mode == "tensor" else 2,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "update matched" in result.stdout
