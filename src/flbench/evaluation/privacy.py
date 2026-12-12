"""
Accuracies of federated trainings with DP-SGD and CKKS against the privacy budget.
For CKKS, also evaluate overhead of data size and transfer time.

TODOs:
- cleanup after final rush
- revisit global_ckks_bytes, values seem off
"""

from __future__ import annotations

__all__ = [
    "create_privacy_plots",
]

import argparse
import dataclasses
import glob
import os

import numpy as np
import tenseal as ts
import torch

from flbench._types import Literal, Sequence
from flbench.ml.history import Round, load_history
from flbench.ml.privacy import CKKS_COEFF_MOD_BIT_SIZES, CKKS_POLY_MODULUS_DEGREE, CKKS_SCALE
from flbench.plotting.base import get_plot_paths, privacy_colors
from flbench.plotting.training import PrivacyCurve, plot_ckks_overhead, plot_privacy_accs

# methods as (strategy, fedprox mu) with label, marker, line style and filled markers
methods: dict[tuple[str, float | None], tuple[str, str, Literal["-", "--", "-.", ":"], bool]] = {
    ("fedavg", None): ("FedAvg", "o", "-", True),
    ("fedprox", 1.0): (r"FedProx ($\mu$ = 1)", "s", "--", False),
    ("fedprox", 0.01): (r"FedProx ($\mu$ = 0.01)", "D", ":", False),
}

# hypothetical network bandwidths in bit/s
networks: dict[str, float] = {"100 Mbit/s": 100e6, "1 Gbit/s": 1e9}

# overhead times with labels
time_labels: dict[str, str] = {
    "train_s": "Local training",
    "encrypt_s": "Encryption",
    "decrypt_s": "Decryption",
    "aggregate_s": "Aggregation",
    **{f"transfer_s {net}": f"Transfer at {net}" for net in networks},
}


@dataclasses.dataclass
class Run:
    """
    Settings and results of one federated training.
    """

    name: str
    strategy: str
    mu: float
    seed: int
    # target epsilon, 0 without DP
    eps: float
    clip: float
    ckks: bool
    # largest epsilon spent across hospitals, nan without DP
    eps_spent: float
    # pooled and per-hospital test accuracies
    acc: float
    accs: list[float]
    best_round: int
    history: list[Round] = dataclasses.field(repr=False)
    n_params: int

    @property
    def n_hospitals(self) -> int:
        return len(self.accs)

    @property
    def n_rounds(self) -> int:
        return len(self.history)

    @property
    def method_key(self) -> tuple[str, float | None]:
        # TODO: separate parameters
        return (self.strategy, round(self.mu, 6) if self.strategy == "fedprox" else None)


def _load_runs(model_paths: Sequence[str]) -> list[Run]:
    paths = sorted(p for pattern in model_paths for p in glob.glob(os.path.expandvars(os.path.expanduser(pattern))))
    if not paths:
        raise FileNotFoundError(f"no checkpoints found matching {model_paths}")

    runs = []
    for path in paths:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        cfg = checkpoint["config"]
        if "history" not in checkpoint:
            raise ValueError(f"{path} has no round history, not a federated training?")
        history = load_history(checkpoint["history"])
        privacy = cfg.get("privacy", {})
        hospitals = sorted(history[-1].hospitals)
        eps_spent = np.array([history[-1].hospitals[h].dp_epsilon for h in hospitals], dtype=float)

        # build the run
        runs.append(
            Run(
                name=os.path.basename(path),
                strategy=cfg["federation"]["strategy"],
                mu=cfg["federation"]["fedprox_mu"],
                seed=cfg["general"]["seed"],
                eps=float(privacy.get("dp_epsilon", 0.0)),
                clip=float(privacy.get("dp_clip", 1.0)),
                ckks=bool(privacy.get("ckks", False)),
                eps_spent=float(np.nanmax(eps_spent)) if np.isfinite(eps_spent).any() else np.nan,
                acc=float(checkpoint["test_accs"]["all"]),
                accs=[float(checkpoint["test_accs"][f"hospital_{h}"]) for h in hospitals],
                best_round=int(checkpoint["step"]),
                history=history,
                n_params=sum(v.numel() for v in checkpoint["model_state"].values() if v.is_floating_point()),
            ),
        )

    return runs


def _mean_hospitals(run: Run, key: str) -> float:
    # mean over rounds and hospitals of a per-hospital history entry
    return float(np.mean(
        [
            [getattr(m, key) for m in entry.hospitals.values()]
            for entry in run.history
        ],
        dtype=float,
    ))


def _mean_rounds(run: Run, key: str) -> float:
    values = np.array([getattr(entry, key) for entry in run.history], dtype=float)
    return float(np.nanmean(values)) if np.isfinite(values).any() else np.nan


def _global_ckks_bytes(n_params: int) -> int:
    # estimate size of the aggregated global model sent to the clients after encryption
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=CKKS_POLY_MODULUS_DEGREE,
        coeff_mod_bit_sizes=CKKS_COEFF_MOD_BIT_SIZES,
    )
    ctx.global_scale = CKKS_SCALE
    rng = np.random.default_rng(0)
    vecs = [ts.ckks_vector(ctx, rng.normal(0, 0.05, n_params).tolist()) for _ in range(2)]
    return len((vecs[0] * 0.5 + vecs[1] * 0.5).serialize())


def _ckks_overhead(plain: Run, enc: Run) -> dict[str, dict[str, float]]:
    # per client and round: data sizes, transfer and compute times
    overhead = {}
    for name, run in (("plain", plain), ("ckks", enc)):
        up = _mean_hospitals(run, "update_bytes")
        down = up if name == "plain" else float(_global_ckks_bytes(run.n_params))
        overhead[name] = {
            "upload_mb": up / 1e6,
            "download_mb": down / 1e6,
            "train_s": _mean_hospitals(run, "train_time"),
            "encrypt_s": _mean_hospitals(run, "ckks_encrypt_time"),
            "decrypt_s": _mean_hospitals(run, "ckks_decrypt_time"),
            "aggregate_s": _mean_rounds(run, "aggregate_time"),
            "round_s": _mean_rounds(run, "round_time"),
            "ckks_error": _mean_rounds(run, "ckks_error"),
            **{f"transfer_s {net}": (up + down) * 8 / bw for net, bw in networks.items()},
        }
    return overhead


def create_privacy_plots(
    model_paths: Sequence[str],
    plot_dir: str | None = "$FLB_OUTPUT_DIR/plots",
    acc_plot_name: str = "privacy_acc_vs_eps",
    overhead_plot_name: str = "privacy_ckks_overhead",
) -> tuple[list[Run], dict[str, dict[str, float]] | None]:
    """
    Print the results of the privacy runs, the ckks overhead of fedavg without dp, and plot both.
    """
    runs = [run for run in _load_runs(model_paths) if run.method_key in methods]
    runs.sort(key=lambda r: (list(methods).index(r.method_key), r.eps <= 0, r.eps, r.ckks))

    print(
        f"{'method':<8}  {'mu':>5}  {'eps':>4}  {'spent':>6}  {'ckks':>4}  {'best':>4}  {'rounds':>6}  {'test':>5}  "
        "hospitals",
    )
    for r in runs:
        print(
            f"{r.strategy:<8}  {r.mu:>5g}  {r.eps:>4g}  {r.eps_spent:>6.2f}  {r.ckks!s:>4}  "
            f"{r.best_round:>4}  {r.n_rounds:>6}  {r.acc:>5.3f}  {' '.join(f'{a:.3f}' for a in r.accs)}",
        )

    # accuracies against the privacy budget
    if plot_paths := get_plot_paths(plot_dir, acc_plot_name, ("pdf", "png")):
        curves: list[PrivacyCurve] = []
        for key, (label, marker, linestyle, filled) in methods.items():
            sel = [r for r in runs if r.method_key == key]
            no_dp = [r.acc for r in sel if r.eps <= 0 and not r.ckks]
            curves.append(
                PrivacyCurve(
                    label=label,
                    marker=marker,
                    linestyle=linestyle,
                    filled=filled,
                    dp=[(r.eps, r.acc) for r in sel if r.eps > 0 and not r.ckks],
                    no_dp=no_dp[0] if no_dp else None,
                    ckks=[(r.eps if r.eps > 0 else None, r.acc) for r in sel if r.ckks],
                ),
            )
        plot_privacy_accs(
            curves,
            xlabel=r"Privacy budget $\varepsilon$ ($\delta = 1/N_k$)",
            plot_path=plot_paths,
        )

    # ckks overhead, from fedavg without dp with and without ckks
    fedavg = [r for r in runs if r.strategy == "fedavg" and r.eps <= 0]
    plain = next((r for r in fedavg if not r.ckks), None)
    enc = next((r for r in fedavg if r.ckks), None)
    if plain is None or enc is None:
        print("no fedavg runs without dp with and without ckks, skipping the ckks overhead")
        return runs, None
    overhead = _ckks_overhead(plain, enc)
    print("ckks overhead per client and round:")
    print(f"  {'quantity':<22}  {'plain':>9}  {'ckks':>9}")
    for quantity in overhead["plain"]:
        print(f"  {quantity:<22}  {overhead['plain'][quantity]:>9.4g}  {overhead['ckks'][quantity]:>9.4g}")

    if plot_paths := get_plot_paths(plot_dir, overhead_plot_name, ("pdf", "png")):
        variants = {"plain": "Plain FedAvg", "ckks": "CKKS FedAvg"}
        plot_ckks_overhead(
            {variants[v]: [overhead[v]["upload_mb"], overhead[v]["download_mb"]] for v in variants},
            ["Upload", "Download"],
            {variants[v]: [overhead[v][quantity] for quantity in time_labels] for v in variants},
            list(time_labels.values()),
            [privacy_colors["plain"], privacy_colors["ckks"]],
            plot_path=plot_paths,
        )

    return runs, overhead


def _setup_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "privacy",
        help="plot the accuracies against the privacy budget and the ckks overhead",
        description=__doc__,
    )
    _add_arguments(parser)
    parser.set_defaults(func=_run)


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model_paths",
        nargs="+",
        help="path(s) or glob pattern(s) of checkpoints of federated trainings with and without dp and ckks",
    )
    parser.add_argument(
        "--plot-dir",
        "-p",
        default="$FLB_OUTPUT_DIR/plots",
        help="directory to save the plots to, empty to skip plotting; default: %(default)s",
    )
    parser.add_argument(
        "--acc-plot-name",
        default="privacy_acc_vs_eps",
        help="file name of the accuracy plot without extension; default: %(default)s",
    )
    parser.add_argument(
        "--overhead-plot-name",
        default="privacy_ckks_overhead",
        help="file name of the ckks overhead plot without extension; default: %(default)s",
    )


def _run(args: argparse.Namespace) -> None:
    create_privacy_plots(
        model_paths=args.model_paths,
        plot_dir=args.plot_dir,
        acc_plot_name=args.acc_plot_name,
        overhead_plot_name=args.overhead_plot_name,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    _add_arguments(parser)
    _run(parser.parse_args())
