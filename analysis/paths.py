"""Common paths. Raw simulation outputs are read from $VSI_RUNS (default: <repo>/runs), with the
main experiments in runs/main and the supplementary ones in runs/supp/{rep1,rep2,rep3,ablate}.
Summary JSON files are written to <repo>/results."""
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
RUNS = os.environ.get("VSI_RUNS", os.path.join(ROOT, "runs"))
MAIN = os.path.join(RUNS, "main")
SUPP = os.path.join(RUNS, "supp")
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)
