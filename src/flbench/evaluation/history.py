"""
Accuracies per round of federated trainings.
"""

from __future__ import annotations

__all__ = [
    "create_fl_history",
]

import argparse
import glob
import math
import os

import torch

from flbench._types import Any, Sequence
from flbench.data import n_hospitals
from flbench.ml.history import load_history
from flbench.plotting.base import get_plot_paths
from flbench.plotting.training import plot_fl_accs


def _load(path: str) -> dict[str, Any]:
    return torch.load(os.path.expandvars(os.path.expanduser(path)), map_location="cpu")


def _load_references(patterns: Sequence[str], seed: int) -> dict[str, dict[int, float]]:
    # test accuracies per hospital of the local trainings with the same seed, on all ("all") or one hospital ("own")
    refs: dict[str, dict[int, float]] = {"all": {}, "own": {}}
    paths = sorted(p for pattern in patterns for p in glob.glob(os.path.expandvars(os.path.expanduser(pattern))))
    for path in paths:
        checkpoint = _load(path)
        if checkpoint["config"]["general"]["seed"] != seed or "history" in checkpoint:
            continue
        hospitals = checkpoint["config"]["data"]["hospitals"]
        if len(hospitals) == n_hospitals:
            refs["all"] = {h: checkpoint["test_accs"][f"hospital_{h}"] for h in hospitals}
        elif len(hospitals) == 1:
            refs["own"][hospitals[0]] = checkpoint["test_accs"][f"hospital_{hospitals[0]}"]
    return refs


def _strategy_label(cfg: dict[str, Any]) -> str:
    # name of the federation strategy with method-specific parameters
    federation = cfg["federation"]
    strategy = federation.get("strategy", "fedavg")
    params = []

    if strategy == "fedprox":
        name = "FedProx"
        params.append(rf"$\mu$ = {federation['fedprox_mu']:g}")

    elif strategy == "fedadam":
        name = "FedAdam"
        params.append(rf"$\eta$ = {federation['fedadam_lr']:g}")
        default = 0.9
        if abs(federation["fedadam_beta1"] - default) > 1e-7:
            params.append(rf"$\beta_1$ = {federation['fedadam_beta1']:g}")

    elif strategy == "scaffold":
        name = "SCAFFOLD"
        default = 1.0
        if abs(federation["scaffold_lr"] - default) > 1e-7:
            params.append(rf"$\eta_g$ = {federation['scaffold_lr']:g}")
        if federation["scaffold_batches"] != 10:
            params.append(f"{federation['scaffold_batches']} batches")

    else:
        name = "FedAvg"

    # additionl info when adamw was used
    if cfg["optimizer"].get("type", "adamw") != "adamw":
        params.append(f"{cfg['optimizer']['type'].upper()}, lr = {cfg['optimizer']['learning_rate']:g}")

    label = name
    if params:
        label += f" ({', '.join(params)})"

    return label


def create_fl_history(
    model_path: str,
    references: Sequence[str] = (),
    plot_dir: str = "$FLB_OUTPUT_DIR/plots",
    plot_name: str | None = None,
    show_local: bool = True,
) -> None:
    """
    Print the accuracy gaps between local and global models at the best round.
    """
    checkpoint = _load(model_path)
    if "history" not in checkpoint:
        raise ValueError(f"{model_path} has no round history, not a federated training?")

    history = load_history(checkpoint["history"])
    stem = os.path.splitext(os.path.basename(model_path))[0]

    # accuracy gaps between local and global models per hospital
    best = next(entry for entry in history if entry.round == checkpoint["step"])
    hospitals = sorted(best.hospitals.items())
    print(f"validation accuracies at the best round {checkpoint['step']}:")
    print(f"  {'hospital':<8}  {'global':>6}  {'local':>6}  {'gap':>6}")
    for h, m in hospitals:
        gap = m.local_valid_acc - m.valid_acc
        print(f"  {h:<8}  {m.valid_acc:>6.3f}  {m.local_valid_acc:>6.3f}  {gap:>+6.3f}")

    # same on the test patients, with the global model from the final test round
    if not math.isnan(hospitals[0][1].local_test_acc):
        refs = _load_references(references, checkpoint["config"]["general"]["seed"])
        ref_header = "".join(f"  {name:>6}" for name, accs in refs.items() if accs)
        print(f"test accuracies at the best round {checkpoint['step']}:")
        print(f"  {'hospital':<8}  {'global':>6}  {'local':>6}  {'gap':>6}{ref_header}")
        for h, m in hospitals:
            acc = checkpoint["test_accs"][f"hospital_{h}"]
            gap = m.local_test_acc - acc
            ref_values = "".join(f"  {accs.get(h, float('nan')):>6.3f}" for accs in refs.values() if accs)
            print(f"  {h:<8}  {acc:>6.3f}  {m.local_test_acc:>6.3f}  {gap:>+6.3f}{ref_values}")

    if plot_paths := get_plot_paths(plot_dir, plot_name or f"fl_accs__{stem}", ("pdf", "png")):
        plot_fl_accs(
            history,
            show_local=show_local,
            best_round=checkpoint["step"],
            title=_strategy_label(checkpoint["config"]),
            plot_path=plot_paths,
        )


def _setup_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("history", help="plot the accuracies per federated round", description=__doc__)
    _add_arguments(parser)
    parser.set_defaults(func=_run)


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model_path",
        help="path of the checkpoint of a federated training",
    )
    parser.add_argument(
        "--references",
        "-r",
        nargs="+",
        default=[],
        help="path(s) or pattern(s) of local trainings to show their test accuracies for the same seed",
    )
    parser.add_argument(
        "--plot-dir",
        "-p",
        default="$FLB_OUTPUT_DIR/plots",
        help="directory to save the plot to; default: %(default)s",
    )
    parser.add_argument(
        "--plot-name",
        help="file name of the plot without extension; default: fl_accs__<checkpoint name>",
    )
    parser.add_argument(
        "--no-local",
        dest="show_local",
        action="store_false",
        help="do not show the accuracies of the local models",
    )


def _run(args: argparse.Namespace) -> None:
    create_fl_history(
        model_path=args.model_path,
        references=args.references,
        plot_dir=args.plot_dir,
        plot_name=args.plot_name,
        show_local=args.show_local,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    _add_arguments(parser)
    _run(parser.parse_args())
