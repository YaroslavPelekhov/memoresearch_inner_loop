"""Run the unmodified trainer and record each rank's CUDA high-water marks."""

import atexit
import json
import os
from pathlib import Path
import runpy
import sys
import time

import torch

entry = sys.argv.pop(1)
sys.argv[0] = entry
sys.path.insert(0, str(Path(entry).parent))


@atexit.register
def record_peak():
    if torch.cuda.is_initialized():
        rank = int(os.environ["LOCAL_RANK"])
        stats = {
            "rank": rank,
            "epoch_time": time.time(),
            "allocated_mib": torch.cuda.max_memory_allocated(rank) / 2**20,
            "reserved_mib": torch.cuda.max_memory_reserved(rank) / 2**20,
        }
        (Path(os.environ["AUTORESEARCH_RUN_ROOT"]) / f"peak-{rank}.json").write_text(
            json.dumps(stats)
        )


runpy.run_path(entry, run_name="__main__")
