"""Train/evaluate all four leave-one-cell-line-out folds sequentially."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from run_baseline.TxPert.runner import main

if __name__ == "__main__":
    main("unseen_cell")
