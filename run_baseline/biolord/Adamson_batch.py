"""Run all four Adamson library folds with biolord and save prediction NPZs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from run_baseline.adamson_batch import TASK
from run_baseline.biolord.runner import main

if __name__ == "__main__":
    main(TASK)
