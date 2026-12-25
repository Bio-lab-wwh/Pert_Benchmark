"""PIE with constituent-token extension on the fixed Norman combination split."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if __name__ == "__main__":
    from run_baseline.PIE.bootstrap import ensure_environment
    ensure_environment(__file__)
    from run_baseline.PIE.launcher import run_entry
    run_entry(__file__, "double_pert")
