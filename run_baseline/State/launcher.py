"""Linux session-independent State worker, with reconnectable IDE log output.

Only Python 3.9-compatible standard-library imports belong here. The worker runs
the same entry point/arguments, after bootstrap selected the local environment.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from run_baseline.artifacts import atomic_json

_WORKER = "PERT_BENCHMARK_STATE_WORKER"
_LOCK_FD = "PERT_BENCHMARK_STATE_LOCK_FD"


def supports_detach():
    return sys.platform.startswith("linux")


def worker_busy(lock):
    import fcntl
    with lock.open("a+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(stream, fcntl.LOCK_UN)
        return False


def follow_worker(folder, process=None, reconnect=False):
    """The viewing process may exit at any time without terminating the worker."""
    log = folder / "worker.log"
    try:
        stream = log.open("rb")
    except FileNotFoundError:
        state = json.loads((folder / "worker.json").read_text(encoding="utf-8"))
        if state.get("status") == "finished" and state.get("exit_code") == 0:
            return 0  # Successful worker already cleaned its temporary log.
        raise
    with stream:
        if reconnect:
            stream.seek(max(0, os.fstat(stream.fileno()).st_size - 16384))
        while True:
            data = stream.read(65536)
            if data:
                sys.stdout.write(data.decode("utf-8", errors="replace"))
                sys.stdout.flush()
                continue
            if not worker_busy(folder / "worker.lock"):
                # Drain the last output after the worker released its lock.
                sys.stdout.write(stream.read().decode("utf-8", errors="replace"))
                sys.stdout.flush()
                state = json.loads((folder / "worker.json").read_text(encoding="utf-8"))
                code = state.get("exit_code")
                if code is None and process is not None:
                    code = process.poll()
                if code is None:
                    print("[State worker] Worker exited without a completion record; recovery files retained", flush=True)
                    code = 1
                return int(code)
            time.sleep(0.5)


def run_entry(entry_script, task):
    script = Path(entry_script).resolve()
    if os.environ.get(_WORKER) == str(script):
        _run_worker(task)
        return
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, default=script.parent / "config.json")
    parser.add_argument("--output-dir", type=Path, default=script.parent / "result")
    options, _ = parser.parse_known_args()
    config = json.loads(options.config.read_text(encoding="utf-8"))
    if not supports_detach() or not config.get("detach_on_disconnect", True) or any(
            value in sys.argv[1:] for value in ("-h", "--help")):
        from run_baseline.State.runner import main
        main()
        return
    import fcntl
    folder = options.output_dir.resolve() / task / ".launcher"
    folder.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(str(folder / "worker.lock"), os.O_CREAT | os.O_RDWR, 0o600)
    command = [str(script)] + list(sys.argv[1:])
    identity = {"command": command, "cwd": str(Path.cwd()), "config": config}
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(lock_fd)
        state = json.loads((folder / "worker.json").read_text(encoding="utf-8"))
        if state["identity"]["command"][0] != command[0]:
            raise SystemExit(f"[State worker] Another entry owns this worker: {folder / 'worker.json'}")
        if state["identity"] != identity:
            print("[State worker] Viewing the already running invocation. Edited arguments/config "
                  "do not change that worker; Stop.py can stop it before a restart.", flush=True)
        print(f"[State worker] Reconnecting to PID {state.get('pid')}; no second training process will be started", flush=True)
        raise SystemExit(follow_worker(folder, reconnect=True))
    try:
        state = {"identity": identity, "status": "starting", "pid": None, "exit_code": None}
        atomic_json(folder / "worker.json", state)
        env = dict(os.environ)
        env.update({_WORKER: str(script), _LOCK_FD: str(lock_fd), "PERT_BENCHMARK_STATE_WORKER_DIR": str(folder),
                    "PYTHONIOENCODING": "utf-8"})
        with (folder / "worker.log").open("wb") as log:
            process = subprocess.Popen([sys.executable, "-u"] + command, cwd=Path.cwd(), env=env,
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, pass_fds=(lock_fd,))
    finally:
        # Do not LOCK_UN: the inherited descriptor keeps the SAME lock held by
        # the worker until its process finishes, including a viewer disconnect.
        os.close(lock_fd)
    print(f"[State worker] Started PID {process.pid}; IDE/SSH disconnect will not stop this worker", flush=True)
    print(f"[State worker] Log: {folder / 'worker.log'}; rerun this entry to reconnect", flush=True)
    try:
        code = follow_worker(folder, process)
    except KeyboardInterrupt:
        print("\n[State worker] Log viewer detached; worker is still running. Run Stop.py to stop it.", flush=True)
        code = 0
    raise SystemExit(code)


def _run_worker(task):
    folder = Path(os.environ["PERT_BENCHMARK_STATE_WORKER_DIR"])
    state = json.loads((folder / "worker.json").read_text(encoding="utf-8"))
    state.update(pid=os.getpid(), status="running")
    atomic_json(folder / "worker.json", state)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    code = 1
    try:
        from run_baseline.State.runner import main
        main()
        code = 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 0 if exc.code is None else 1
        raise
    except KeyboardInterrupt:
        code = 130
        raise
    finally:
        state.update(status="finished", exit_code=code)
        atomic_json(folder / "worker.json", state)
        if code == 0:
            # Existing Linux viewers can drain their open descriptor after unlink.
            (folder / "worker.log").unlink(missing_ok=True)
        # Keep the descriptor locked through interpreter shutdown, so the viewer
        # drains the traceback and final prints before returning to the IDE.


def stop_worker(output_dir, task):
    if not supports_detach():
        raise SystemExit("Stop.py controls the Linux server worker; run it through the server interpreter")
    folder = Path(output_dir).resolve() / task / ".launcher"
    if not (folder / "worker.json").is_file() or not worker_busy(folder / "worker.lock"):
        print(f"[State worker] No active worker for {task}", flush=True)
        return
    state = json.loads((folder / "worker.json").read_text(encoding="utf-8"))
    pid = state.get("pid")
    if not pid:
        raise SystemExit("Worker is still starting; retry Stop.py shortly")
    # A worker is its own session/process-group leader. Also verify its entry
    # path against /proc before sending a signal, rather than trusting PID alone.
    cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    expected = os.fsencode(state["identity"]["command"][0])
    if expected not in cmdline or os.getpgid(pid) != pid or os.getsid(pid) != pid:
        raise SystemExit("Worker identity check failed; no process was signalled")
    os.killpg(pid, signal.SIGINT)
    print(f"[State worker] Requested graceful stop of {task}, PID {pid}; recovery files retained", flush=True)
