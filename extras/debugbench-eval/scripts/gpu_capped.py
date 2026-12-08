#!/usr/bin/env python3
import os
import runpy
import sys

import torch

GIB = 1024**3

cap_gib = float(sys.argv[1])
total_bytes = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gib * GIB / total_bytes), 0)
print(
    f"[gpu_capped] CUDA memory cap {cap_gib:.1f} GiB of {total_bytes / GIB:.1f} GiB",
    flush=True,
)

script = os.path.abspath(sys.argv[2])
sys.argv = [script] + sys.argv[3:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name="__main__")
