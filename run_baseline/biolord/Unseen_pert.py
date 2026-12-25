"""biolord on all six prepared unseen single-perturbation datasets."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from run_baseline.biolord.runner import main

if __name__ == "__main__":
    main("unseen_pert")
