"""Large Perturbation Model on the prepared Norman combination benchmark."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from run_baseline.LPM.runner import main

if __name__ == "__main__":
    main("double_pert")
