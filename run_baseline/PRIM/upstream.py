"""Load vendored PRIM files under unique names, without global path pollution."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys

UPSTREAM = Path(__file__).resolve().parents[2] / "baseline_model/PRIM-main"


def _load_module(filename, name):
    spec = importlib.util.spec_from_file_location(name, UPSTREAM / filename)
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


@lru_cache(maxsize=1)
def load_model():
    return _load_module("model.py", "_pert_benchmark_prim_model")


@lru_cache(maxsize=1)
def load_utils():
    return _load_module("utils.py", "_pert_benchmark_prim_utils")


@lru_cache(maxsize=1)
def load_data_utils():
    # The upstream file contains `from utils import ...`. Bind only while that
    # file imports, then restore any pre-existing model's utils module.
    utils = load_utils()
    previous = sys.modules.get("utils")
    sys.modules["utils"] = utils
    try:
        return _load_module("data_utils.py", "_pert_benchmark_prim_data_utils")
    finally:
        if previous is None:
            sys.modules.pop("utils", None)
        else:
            sys.modules["utils"] = previous
