"""
Common definitions and loading of evaluation results.
"""

from __future__ import annotations

__all__ = [
    "EvalResults",
    "Key",
    "hospital_ids",
    "labels",
    "load_eval_results",
]

import glob
import os

import numpy as np
import torch

from flbench._types import Sequence
from flbench.data import hospital_name, n_hospitals

# hospital id or fixes names such as "all" or "pooled"
Key = int | str

hospital_ids = list(range(n_hospitals))
labels: dict[Key, str] = {
    **{h: hospital_name(h) for h in range(n_hospitals)},
    "all": "All",
    "pooled": "Pooled",
}

# per-patch arrays per seed and training data
EvalResults = dict[int, dict[Key, dict[str, np.ndarray]]]


def load_eval_results(model_paths: Sequence[str], eval_dir: str) -> EvalResults:
    """
    Load the per-patch test results per seed and training data.
    """
    paths = sorted(
        p
        for pattern in model_paths
        for p in glob.glob(os.path.expandvars(os.path.expanduser(pattern)))
    )
    if not paths:
        raise FileNotFoundError(f"no checkpoints found matching {model_paths}")

    results: EvalResults = {}
    for path in paths:
        checkpoint = torch.load(path, map_location="cpu")
        hospitals = checkpoint["config"]["data"]["hospitals"]
        row: Key = "all" if len(hospitals) == n_hospitals else hospitals[0]
        stem = os.path.splitext(os.path.basename(path))[0]
        with np.load(os.path.join(os.path.expandvars(eval_dir), "cnn", f"{stem}__test.npz")) as npz:
            arrays = {key: npz[key] for key in ("index", "hospital", "label", "score")}
        if set(np.unique(arrays["hospital"]).tolist()) != set(range(n_hospitals)):
            raise ValueError(f"{stem} is not evaluated on all hospitals, use flbench eval with --all-hospitals")
        results.setdefault(checkpoint["config"]["general"]["seed"], {})[row] = arrays

    # models of the same seed must be evaluated on the same test patches
    # (which should be the case with the new deterministic seeding)
    for seed, by_row in results.items():
        ref = next(iter(by_row.values()))["index"]
        if any(not np.array_equal(arrays["index"], ref) for arrays in by_row.values()):
            raise ValueError(f"models of seed {seed} are evaluated on different test patches")

    return results
