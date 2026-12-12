"""
Cross-hospital matrix of test accuracies of models trained on data of different or all hospitals.
"""

from __future__ import annotations

__all__ = [
    "create_cross_matrix",
]

import argparse

import numpy as np

from flbench._types import Sequence
from flbench.evaluation.base import Key, hospital_ids, labels, load_eval_results
from flbench.plotting.base import get_plot_paths
from flbench.plotting.training import plot_cross_matrix

# rows are the training data (single hospital ids and all hospitals),
# columns the test data (hospital ids and pooled over all test patches)
rows: list[Key] = [*hospital_ids, "all"]
columns: list[Key] = [*hospital_ids, "pooled"]

# (accuracy, statistical uncertainty) per column
Values = dict[Key, tuple[float, float]]
# (mean over seeds, spread over seeds, rms of the statistical uncertainty, number of seeds) per row and column
Summary = dict[Key, dict[Key, tuple[float, float, float, int]]]


def _acc_with_error(correct: np.ndarray) -> tuple[float, float]:
    # binomial counting error
    a = float(correct.mean())
    return a, float(np.sqrt(a * (1.0 - a) / len(correct)))


def _compute_values(arrays: dict[str, np.ndarray]) -> Values:
    # accuracy per test hospital and pooled
    correct = (arrays["score"] > 0.5) == arrays["label"]
    values: Values = {h: _acc_with_error(correct[arrays["hospital"] == h]) for h in hospital_ids}
    values["pooled"] = _acc_with_error(correct)
    return values


def create_cross_matrix(
    model_paths: Sequence[str],
    eval_dir: str = "$FLB_OUTPUT_DIR/eval",
    plot_dir: str | None = "$FLB_OUTPUT_DIR/plots",
    plot_name: str = "cross_matrix_acc",
    plot_stat_unc: bool = False,
) -> Summary:
    """
    Compute the cross-hospital accuracy matrix and plot it.
    """
    results = load_eval_results(model_paths, eval_dir)

    # per row and column: mean and spread over seeds, rms of the statistical uncertainty, and the number of seeds
    collected: dict[Key, dict[Key, list[tuple[float, float]]]] = {}
    for seed in sorted(results):
        values = {row: _compute_values(arrays) for row, arrays in results[seed].items()}
        for row, by_col in values.items():
            for c, entry in by_col.items():
                collected.setdefault(row, {}).setdefault(c, []).append(entry)

    summary: Summary = {}
    for row, collected_by_col in collected.items():
        for c, entries in collected_by_col.items():
            v = np.array([value for value, _ in entries], dtype=float)
            s = np.array([error for _, error in entries], dtype=float)
            n = int(np.isfinite(v).sum())
            summary.setdefault(row, {})[c] = (
                float(np.nanmean(v)) if n else float("nan"),
                float(np.nanstd(v, ddof=1)) if n > 1 else float("nan"),
                float(np.sqrt(np.nanmean(s**2))) if np.isfinite(s).any() else float("nan"),
                n,
            )

    if plot_paths := get_plot_paths(plot_dir, plot_name, ("pdf", "png")):
        plot_rows = [r for r in rows if r in summary]
        cells = np.array([[summary[row][c][:3] for c in columns] for row in plot_rows], dtype=float)
        plot_cross_matrix(
            cells[..., 0],
            cells[..., 1],
            [labels[row] for row in plot_rows],
            [labels[c] for c in columns],
            stat_unc=cells[..., 2] if plot_stat_unc else None,
            row_separators=[len(plot_rows) - 1.5],
            col_separators=[len(hospital_ids) - 0.5],
            plot_path=plot_paths,
        )

    return summary


def _setup_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("matrix", help="create the cross-hospital matrix", description=__doc__)
    _add_arguments(parser)
    parser.set_defaults(func=_run)


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model_paths",
        nargs="+",
        help="path(s) or glob pattern(s) of model checkpoints",
    )
    parser.add_argument(
        "--eval-dir",
        "-e",
        default="$FLB_OUTPUT_DIR/eval",
        help="output directory of flbench eval; default: %(default)s",
    )
    parser.add_argument(
        "--plot-dir",
        "-p",
        default="$FLB_OUTPUT_DIR/plots",
        help="directory to save the plot to, empty to skip plotting; default: %(default)s",
    )
    parser.add_argument(
        "--plot-name",
        default="cross_matrix_acc",
        help="file name of the plot without extension; default: %(default)s",
    )
    parser.add_argument(
        "--plot-stat-unc",
        action="store_true",
        help="show the statistical uncertainty in the plot",
    )


def _run(args: argparse.Namespace) -> None:
    create_cross_matrix(
        model_paths=args.model_paths,
        eval_dir=args.eval_dir,
        plot_dir=args.plot_dir,
        plot_name=args.plot_name,
        plot_stat_unc=args.plot_stat_unc,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    _add_arguments(parser)
    _run(parser.parse_args())
