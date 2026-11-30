"""Print observed local CUDA devices; no training or automatic placement occurs."""

import json
from dataclasses import asdict

from dabble.distributed.topology import inspect_cuda_topology

if __name__ == "__main__":
    print(json.dumps([asdict(device) for device in inspect_cuda_topology()], indent=2))
