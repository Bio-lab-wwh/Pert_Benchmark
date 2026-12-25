"""Load the original model/loss without importing scouter's plotting API."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2] / "baseline_model/scouter-master/scouter"


def _load(filename, name):
    spec = importlib.util.spec_from_file_location(name, SOURCE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


@lru_cache(maxsize=1)
def load_model():
    return _load("_model.py", "_pert_benchmark_scouter_model")


@lru_cache(maxsize=1)
def load_loss():
    return _load("_utils.py", "_pert_benchmark_scouter_utils").gears_loss
