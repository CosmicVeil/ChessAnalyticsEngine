"""Score sides with the per-side NNUE in a process that never loads XGBoost.

PyTorch next to XGBoost crashes here. ``multiprocessing`` is not enough to keep
them apart: its children import the caller's main module again, and with it
XGBoost. A plain script imports only what stands in this file.

Not meant to be run by hand; ``player_verdict.py`` calls ``score_sides``.
"""

import io
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

from side_examples import SideExamples


def score_sides(examples: SideExamples, folder: Path) -> np.ndarray:
    """Scores from the NNUE stored in ``folder``."""
    done = subprocess.run(
        [sys.executable, __file__, str(folder)],
        input=pickle.dumps(examples), capture_output=True, check=False,
    )
    if done.returncode:
        raise RuntimeError(f"the per-side NNUE failed ({done.returncode}): "
                           f"{done.stderr.decode(errors='replace')[-2000:]}")
    return np.load(io.BytesIO(done.stdout))


def main() -> None:
    from train_side_nnue import SideNNUE

    examples = pickle.load(sys.stdin.buffer)
    scores = SideNNUE.load(Path(sys.argv[1])).score(examples)
    # NumPy cannot write straight to a pipe.
    stored = io.BytesIO()
    np.save(stored, scores)
    sys.stdout.buffer.write(stored.getvalue())


if __name__ == "__main__":
    main()
