"""Write a submission from preds/<name>/test.npy, with the format checks of src/blend.py.

    python -m src.models.submit <preds name> <output csv>
"""
import sys
from pathlib import Path

from src import cv
from src.blend import write_submission

if __name__ == "__main__":
    name, path = sys.argv[1], Path(sys.argv[2])
    if not path.is_absolute():
        path = cv.ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    write_submission(name, path)
