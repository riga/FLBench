"""
Plots of training histories and results.
"""

from __future__ import annotations

__all__ = [
    "PrivacyCurve",
    "plot_ckks_overhead",
    "plot_cross_matrix",
    "plot_fl_accs",
    "plot_privacy_accs",
]

import dataclasses

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from flbench._types import Literal, Mapping, Sequence
from flbench.data import hospital_name
from flbench.ml.history import Round
from flbench.plotting.base import hospital_colors, privacy_colors, save_figure


def plot_fl_accs(
    history: Sequence[Round],
    show_local: bool = True,
    best_round: int | None = None,
    title: str | None = None,
    plot_path: str | Sequence[str] | None = None,
) -> tuple[plt.Figure, list[plt.Axes]]:
    """
    Plot metrics per federated round:
        - validation accuracies per hospital (local models and after global update), and the pooled accuracy across
          hospitals (global model, stats-weighted)
        - if stored, the cosine similarities of client updates w.r.t. the pool global update
        - learning rate
    """
    rounds = np.array([entry.round for entry in history])
    hospital_ids = sorted(history[0].hospitals)
    show_cos = any(
        np.isfinite(m.update_cos)
        for entry in history
        for m in entry.hospitals.values()
    )

    # helper to get a metric as an array (rounds, hospitals)
    def get(key: Literal["valid_acc", "valid_n", "local_valid_acc", "update_cos"]) -> np.ndarray:
        return np.array(
            [
                [getattr(entry.hospitals[h], key) for h in hospital_ids]
                for entry in history
            ],
            dtype=float,
        )

    acc = get("valid_acc")
    n = get("valid_n")

    height_ratios = [0.45, *([0.35] if show_cos else []), 0.2]
    fig, axes = plt.subplots(
        len(height_ratios),
        1,
        figsize=(12, 7 + 2.5 * (len(height_ratios) - 1)),
        sharex=True,
        height_ratios=height_ratios,
        gridspec_kw={"hspace": 0.08},
    )
    ax = axes[0]

    # accuracies
    for i, h in enumerate(hospital_ids):
        ax.plot(rounds, acc[:, i], color=hospital_colors[h], linewidth=1.5, label=hospital_name(h))
        if show_local:
            ax.plot(rounds, get("local_valid_acc")[:, i], color=hospital_colors[h], linewidth=1.5, linestyle="--")
    ax.plot(rounds, (acc * n).sum(axis=1) / n.sum(axis=1), color="black", linewidth=2.5, label="Pooled")

    # build legend
    handles, labels = ax.get_legend_handles_labels()
    if show_local:
        handles.append(Line2D([], [], color="grey", linewidth=1.5, linestyle="--"))
        labels.append("Local models")
    n_pad = 2 * len(hospital_ids) - len(handles)
    handles.extend(Line2D([], [], alpha=0.0) for _ in range(n_pad))
    labels.extend([""] * n_pad)
    ax.legend(handles, labels, loc="lower right", ncols=2, fontsize=16)

    # additional styles
    ax.set_ylabel("Validation accuracy")
    ax.set_ylim(0.0, 1.0)
    if title:
        ax.set_title(title, loc="right")

    # cosine similarity of the client updates to the aggregated update
    if show_cos:
        cos = get("update_cos")
        for i, h in enumerate(hospital_ids):
            axes[1].plot(rounds, cos[:, i], color=hospital_colors[h], linewidth=1.5)
        axes[1].set_ylabel("Update similarity")
        axes[1].set_ylim(-0.5, 1.0)
        axes[1].axhline(0.0, color="grey", linewidth=0.8)

    # learning rate
    axes[-1].plot(rounds, [entry.lr for entry in history], color="black", linewidth=1.5)
    axes[-1].set_yscale("log")
    axes[-1].set_ylabel("LR")
    axes[-1].set_xlabel("Round")
    axes[-1].set_xlim(rounds[0] - 0.5, rounds[-1] + 0.5)

    # vertical line at best round when givn
    if best_round is not None:
        for a in axes:
            a.axvline(best_round, color="grey", linewidth=1.0, linestyle="-.")

    save_figure(fig, plot_path)

    return fig, list(axes)


def plot_cross_matrix(
    values: np.ndarray,
    seed_spread: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    stat_unc: np.ndarray | None = None,
    metric_label: str = "Accuracy",
    row_separators: Sequence[float] = (),
    col_separators: Sequence[float] = (),
    vmin: float = 0.5,
    vmax: float = 1.0,
    plot_path: str | Sequence[str] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot a matrix of a metric (train vs test) with its uncertainties in cell texst.
    """
    n_rows, n_cols = values.shape
    fig, ax = plt.subplots(figsize=(2.0 * n_cols + 3.0, 1.2 * n_rows + 2.0))
    image = ax.imshow(np.ma.masked_invalid(values), cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
    fig.colorbar(image, ax=ax, label=metric_label, fraction=0.04, pad=0.02)

    # values with
    # - seed spread
    # - statistical uncertainty if given
    for i in range(n_rows):
        for j in range(n_cols):
            if not np.isfinite(values[i, j]):
                continue
            text = f"{values[i, j]:.3f}\n± {seed_spread[i, j]:.3f}"
            if stat_unc is not None:
                text += f"\n± {stat_unc[i, j]:.3f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=13, color="black", linespacing=1.2)

    # lines between groups of rows and columns
    for y in row_separators:
        ax.axhline(y, color="white", linewidth=4)
    for x in col_separators:
        ax.axvline(x, color="white", linewidth=4)

    ax.set_xticks(range(n_cols), col_labels, rotation=30, ha="right", fontsize=18)
    ax.set_yticks(range(n_rows), row_labels, fontsize=18)
    ax.tick_params(which="both", top=False, bottom=False, left=False, right=False)
    ax.set_xlabel("Tested")
    ax.set_ylabel("Trained")

    save_figure(fig, plot_path)

    return fig, ax


@dataclasses.dataclass
class PrivacyCurve:
    """
    Container to describe accuracies against a privacy budget.

    # TODO: structure extended over time and scattered, needs alignment, but old training checkpoints might break
    """

    label: str
    marker: str
    linestyle: Literal["-", "--", "-.", ":"]
    # solid or only outlined markers
    filled: bool = True
    # (epsilon, accuracy) of the DP runs
    dp: list[tuple[float, float]] = dataclasses.field(default_factory=list)
    # accuracy without DP
    no_dp: float | None = None
    # (epsilon or None without DP, accuracy) of the ckks runs
    ckks: list[tuple[float | None, float]] = dataclasses.field(default_factory=list)


def plot_privacy_accs(
    curves: Sequence[PrivacyCurve],
    chance: float | None = 0.5,
    xlabel: str = r"Privacy budget $\varepsilon$",
    ylabel: str = "Pooled test accuracy",
    plot_path: str | Sequence[str] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot accuracies against the privacy budget per method, with equidistant budgets and the runs without dp last.
    """
    # equidistant x positions of all epsilon values, followed by the runs without dp
    eps = sorted({e for c in curves for e, _ in c.dp} | {e for c in curves for e, _ in c.ckks if e is not None})
    x_pos = {e: float(i) for i, e in enumerate(eps)}
    x_no_dp = float(len(eps))

    markersize = 11
    fig, ax = plt.subplots(figsize=(10, 7))
    for i, c in enumerate(curves):
        # marker face and edge width, None for the defaults
        face = None if c.filled else "none"
        edge = None if c.filled else 2.0
        # shifted per method to keep overlapping markers visible
        shift = 0.06 * (i - (len(curves) - 1) / 2)
        if c.dp:
            dp = sorted(c.dp)
            ax.plot(
                [x_pos[e] + shift for e, _ in dp],
                [a for _, a in dp],
                color=privacy_colors["dp"],
                marker=c.marker,
                linestyle=c.linestyle,
                linewidth=2,
                markersize=markersize,
                markerfacecolor=face,
                markeredgewidth=edge,
            )
        if c.no_dp is not None:
            ax.plot(
                x_no_dp + shift,
                c.no_dp,
                color=privacy_colors["plain"],
                marker=c.marker,
                markersize=markersize,
                markerfacecolor=face,
                markeredgewidth=edge,
            )
        # ckks shifted further to stay visible next to the runs without ckks
        dp_ckks = sorted((e, a) for e, a in c.ckks if e is not None)
        if dp_ckks:
            ax.plot(
                [x_pos[e] + shift + 0.2 for e, _ in dp_ckks],
                [a for _, a in dp_ckks],
                color=privacy_colors["dp_ckks"],
                marker=c.marker,
                linestyle=c.linestyle,
                linewidth=2,
                markersize=markersize,
                markerfacecolor=face,
                markeredgewidth=edge,
            )
        for _, a in (entry for entry in c.ckks if entry[0] is None):
            ax.plot(
                x_no_dp + shift + 0.2,
                a,
                color=privacy_colors["ckks"],
                marker=c.marker,
                markersize=markersize,
                markerfacecolor=face,
                markeredgewidth=edge,
            )

    if chance is not None:
        ax.axhline(chance, color="#9c9ca1", linewidth=1, linestyle="--")

    ax.set_xticks([*x_pos.values(), x_no_dp], [*(f"{e:g}" for e in eps), "no DP"])
    ax.minorticks_off()
    ax.set_xlim(-0.5, x_no_dp + 0.6)
    ax.set_ylim(0.4, 1.1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)

    # separate legends for methods (marker and line style) and for combinations of dp and ckks (color)
    method_handles = [
        Line2D(
            [],
            [],
            color="black",
            marker=c.marker,
            linestyle=c.linestyle,
            linewidth=2,
            markersize=10,
            markerfacecolor="black" if c.filled else "none",
            markeredgewidth=1 if c.filled else 2,
        )
        for c in curves
    ]
    method_legend = ax.legend(
        method_handles,
        [c.label for c in curves],
        loc="upper left",
        fontsize=14,
        handlelength=3.5,
    )
    ax.add_artist(method_legend)
    variants = {"plain": "No DP", "dp": "DP-SGD", "dp_ckks": "DP-SGD + CKKS", "ckks": "CKKS"}
    variant_handles = [
        Line2D([], [], color=privacy_colors[v], marker="o", linestyle="none", markersize=10)
        for v in variants
    ]
    ax.legend(variant_handles, list(variants.values()), loc="upper right", fontsize=14)

    save_figure(fig, plot_path)

    return fig, ax


def plot_ckks_overhead(
    sizes: Mapping[str, Sequence[float]],
    size_labels: Sequence[str],
    times: Mapping[str, Sequence[float]],
    time_labels: Sequence[str],
    colors: Sequence[str],
    plot_path: str | Sequence[str] | None = None,
) -> tuple[plt.Figure, list[plt.Axes]]:
    """
    Plot data sizes and times per client and round as horizontal bars.
    """
    height = 0.75 / len(sizes)
    offset = lambda i: (i - (len(sizes) - 1) / 2) * height
    x_max = max(max(values) for values in times.values()) * 20
    fontsize = 12

    fig, (ax_data, ax_time) = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw={"width_ratios": [1, 2]})

    # data sizes
    y = np.arange(len(size_labels))
    for i, (variant, values) in enumerate(sizes.items()):
        bars = ax_data.barh(y + offset(i), values, height=0.95 * height, color=colors[i], label=variant)
        ax_data.bar_label(bars, labels=[f"{v:.2f} MB" for v in values], padding=4, fontsize=13)

    ax_data.set_yticks(y, size_labels)
    ax_data.invert_yaxis()
    ax_data.tick_params(axis="y", which="both", left=False, right=False)
    ax_data.set_xlabel("Data per round / MB")
    ax_data.set_xlim(0, max(max(values) for values in sizes.values()) * 1.45)

    # times
    y = np.arange(len(time_labels))
    for i, (variant, values) in enumerate(times.items()):
        bars = ax_time.barh(
            y + offset(i),
            [max(v, 1e-4) for v in values],
            height=0.9 * height,
            color=colors[i],
            label=variant,
        )
        ax_time.bar_label(
            bars,
            labels=["" if v == 0 else f"{v:.3g} s" for v in values],
            padding=4,
            fontsize=fontsize,
        )

    ax_time.set_xscale("log")
    ax_time.set_xlim(1e-4, x_max)
    ax_time.set_yticks(y, time_labels)
    ax_time.invert_yaxis()
    ax_time.tick_params(axis="y", which="both", left=False, right=False)
    ax_time.set_xlabel("Timing per round / s")

    # shared legend above both panels
    fig.legend(*ax_data.get_legend_handles_labels(), loc="upper center", ncol=len(sizes))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save_figure(fig, plot_path)

    return fig, [ax_data, ax_time]
