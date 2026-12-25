"""Train/evaluate State ST from scratch on all four fixed cross-cell folds."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if __name__ == "__main__":
    from run_baseline.State.bootstrap import ensure_environment
    ensure_environment(__file__)
    from run_baseline.State.launcher import run_entry
    run_entry(__file__, "unseen_cell")
