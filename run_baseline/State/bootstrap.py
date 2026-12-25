"""Re-execute State entry points in their configured offline environment before third-party imports.

This module deliberately uses only Python 3.9-compatible standard-library APIs:
it must work when the IDE/SSH launcher still selects the old test environment.
"""
import os
from pathlib import Path
import sys


_REEXEC_MARKER = "PERT_BENCHMARK_STATE_REEXEC"


def environment_python(prefix):
    prefix = Path(prefix)
    if os.name == "nt":
        candidates = (prefix / "python.exe", prefix / "Scripts/python.exe")
    else:
        candidates = (prefix / "bin/python", prefix / "bin/python3")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SystemExit(
        "[State environment] Python was not found under {0}.\n"
        "Check the configured offline environment path and its Python executable.\n"
        "The current interpreter will not be used as a fallback.".format(prefix)
    )


def child_environment(prefix, previous_prefix, inherited):
    prefix, previous_prefix = Path(prefix).resolve(), Path(previous_prefix).resolve()
    env = dict(inherited)
    # An IDE or old activated environment can inject incompatible site-packages.
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env.pop("VIRTUAL_ENV", None)
    env["PYTHONNOUSERSITE"] = "1"

    def belongs_to_previous(value):
        try:
            Path(value).resolve().relative_to(previous_prefix)
            return True
        except (ValueError, OSError):
            return False

    entries = [value for value in env.get("PATH", "").split(os.pathsep)
               if value and not belongs_to_previous(value)]
    bins = ([prefix, prefix / "Library/bin", prefix / "Scripts"] if os.name == "nt"
            else [prefix / "bin"])
    env["PATH"] = os.pathsep.join([str(path) for path in bins] + entries)
    # Preserve system/CUDA driver paths while removing libraries of the old env.
    for name in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        if name in env:
            retained = [value for value in env[name].split(os.pathsep)
                        if value and not belongs_to_previous(value)]
            if retained:
                env[name] = os.pathsep.join(retained)
            else:
                env.pop(name)
    env["CONDA_PREFIX"] = str(prefix)
    env["CONDA_DEFAULT_ENV"] = prefix.name
    env[_REEXEC_MARKER] = str(prefix)
    return env


def ensure_environment(entry_script):
    """Keep script arguments/cwd, replacing the process rather than nesting it."""
    script = Path(entry_script).resolve()
    import argparse
    import json
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, default=script.parent / "config.json")
    options, _ = parser.parse_known_args()
    settings = json.loads(options.config.read_text(encoding="utf-8"))
    prefix = Path(settings["environment_prefix"]).expanduser().resolve()
    # Compare prefixes, not executable realpaths: a venv python can be a symlink
    # to the system binary even though it correctly uses its own site-packages.
    if Path(sys.prefix).resolve() == prefix.resolve():
        if not ((3, 11) <= sys.version_info[:2] < (3, 13)):
            raise SystemExit(
                "[State environment] {0} uses Python {1}; State requires Python 3.11 or 3.12."
                .format(prefix, sys.version.split()[0])
            )
        print("[State environment] Using {0}".format(sys.executable), flush=True)
        return
    marker = os.environ.get(_REEXEC_MARKER)
    if marker and Path(marker).resolve() == prefix.resolve():
        raise SystemExit(
            "[State environment] Restarted Python still has prefix {0}, expected {1}.\n"
            "Check that the configured prefix is a complete environment, not a copied Python executable."
            .format(sys.prefix, prefix)
        )
    python = environment_python(prefix)
    env = child_environment(prefix, sys.prefix, os.environ)
    command = [str(python), "-u", str(script)] + list(sys.argv[1:])
    print("[State environment] Switching {0} -> {1}".format(sys.executable, python), flush=True)
    try:
        os.execve(str(python), command, env)
    except OSError as exc:
        raise SystemExit("[State environment] Cannot start {0}: {1}".format(python, exc)) from exc
