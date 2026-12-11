"""Reuse the matched evaluator for the frozen round-018 intervention."""
from pathlib import Path
import sys

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parent / "round-017-cloud-heating-lookahead"))

from evaluate import main

if __name__ == "__main__":
    main(FOLDER)
