"""Click/run to stop the PIE unseen-cell worker without a terminal command."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if __name__ == "__main__":
    from run_baseline.PIE.launcher import stop_worker
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("unseen_cell", "unseen_pert", "double_pert"), default="unseen_cell")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "result")
    args = parser.parse_args()
    stop_worker(args.output_dir, args.task)
