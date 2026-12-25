"""Shared device selection. Call before importing torch in baseline runners."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def configure_gpu(gpu=None):
    if gpu is None:
        gpu = json.loads((ROOT / "run_baseline/runtime.json").read_text(encoding="utf-8"))["gpu"]
    gpu = str(gpu).strip().lower()
    if gpu != "cpu" and (not gpu.isdigit()):
        raise ValueError("gpu must be one physical GPU index or 'cpu'")
    # One visible GPU prevents upstream automatic multi-GPU DataParallel.
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if gpu == "cpu" else gpu
    print(f"[Device] physical GPU = {gpu}; visible device = {'cpu' if gpu == 'cpu' else 'cuda:0'}", flush=True)
    return gpu
