"""
Plots of the Camelyon17 data.
"""

from __future__ import annotations

__all__ = [
    "plot_blue_vs_red",
    "plot_channel_means",
    "plot_labels_per_hospital",
    "plot_patient_patches",
    "plot_patients",
]

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from flbench._types import Sequence
from flbench.data import CamelyonData, Patient, channel_names, class_names
from flbench.plotting.base import class_colors, hospital_colors, save_figure


def _hospital_legend(ax: plt.Axes, hospital_ids: Sequence[int], **kwargs) -> None:
    # helper to draw a legend for participating hospitals into ax
    ax.legend(
        handles=[Patch(color=hospital_colors[h]) for h in hospital_ids],
        labels=[f"Hospital {h}" for h in hospital_ids],
        **kwargs,
    )


def plot_labels_per_hospital(
    data: CamelyonData,
    plot_path: str | Sequence[str] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot the absolute number of normal and tumor patches per hospital.
    """
    bar_width = 0.3
    alpha = 0.4
    y_max = 1.25 * max(max(h.n_tumor, h.n_patches - h.n_tumor) for h in data.hospitals)

    fig, ax = plt.subplots(figsize=(10, 6))
    for h in data.hospitals:
        color = hospital_colors[h.id]
        ax.bar(h.id - bar_width / 2, h.n_patches - h.n_tumor, bar_width, color=color, alpha=alpha)
        ax.bar(h.id + bar_width / 2, h.n_tumor, bar_width, color=color)

    ax.set_xticks([h.id for h in data.hospitals], [h.name for h in data.hospitals])
    ax.tick_params(axis="x", which="both", top=False, bottom=False)
    ax.set_ylabel("Patches")
    ax.set_ylim(0, y_max)
    ax.legend(
        handles=[Patch(color="grey", alpha=alpha), Patch(color="grey")],
        labels=class_names,
        loc="upper left",
    )

    save_figure(fig, plot_path)

    return fig, ax


def plot_patients(
    data: CamelyonData,
    plot_path: str | Sequence[str] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot the number of patches against the tumor fraction of each patient, colored by hospital.
    """
    x_max = 1.05 * max(p.n_patches for p in data.patients)

    fig, ax = plt.subplots(figsize=(10, 6))
    for h in data.hospitals:
        ax.scatter(
            [p.n_patches for p in h.patients],
            [p.tumor_fraction for p in h.patients],
            s=80,
            color=hospital_colors[h.id],
            edgecolors="black",
            linewidths=0.5,
        )

    ax.set_xlim(0, x_max)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Patches of patient")
    ax.set_ylabel("Tumor fraction")
    _hospital_legend(ax, [h.id for h in data.hospitals], loc="lower right")

    save_figure(fig, plot_path)

    return fig, ax


def plot_patient_patches(
    data: CamelyonData,
    patients: Sequence[Patient],
    n_patches: int = 4,
    seed: int = 0,
    plot_path: str | Sequence[str] | None = None,
) -> plt.Figure:
    """
    Plot random tumor and normal patches of *patients* into a two-column grid.
    """
    if not patients:
        raise ValueError("no patients given")

    # pad dimensions
    n_cols = 1 if len(patients) == 1 else 2
    n_rows = math.ceil(len(patients) / n_cols)

    # some style values
    stretch = 1.75
    padding = 0.06
    fontsize = 16

    rng = np.random.default_rng(seed)
    fig = plt.figure(figsize=(stretch * n_patches * n_cols, stretch * 2 * n_rows))

    subfigs = np.asarray(fig.subfigures(n_rows, n_cols, wspace=padding, hspace=padding))
    for subfig, p in zip(subfigs.flat, patients):
        axes = subfig.subplots(2, n_patches, gridspec_kw={"wspace": padding * 2, "hspace": padding})
        for row, label in enumerate((1, 0)):
            candidates = p.indices[data.labels[p.indices] == label]
            chosen = np.sort(rng.choice(candidates, min(n_patches, len(candidates)), replace=False))

            for col, ax in enumerate(axes[row]):
                ax.set_xticks([])
                ax.set_yticks([])
                ax.imshow(data.images[chosen[col]])
                for spine in ax.spines.values():
                    spine.set_edgecolor(class_colors[label])
                    spine.set_linewidth(3)

            axes[row, 0].set_ylabel(class_names[label], fontsize=fontsize)

        subfig.suptitle(f"Hospital {p.hospital_id}, Patient {p.id}", fontsize=fontsize)

    save_figure(fig, plot_path)

    return fig


def plot_channel_means(
    means: np.ndarray,
    hospital_ids: np.ndarray,
    plot_path: str | Sequence[str] | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """
    Plot distributions of the per-patch mean pixel intensity.
    """
    hospitals = np.unique(hospital_ids).tolist()
    edges = np.linspace(0, 255, 52)

    fig, axes = plt.subplots(1, 3, figsize=(30, 10), sharey=True)
    for c, ax in enumerate(axes):
        for h in hospitals:
            ax.hist(
                means[hospital_ids == h, c],
                bins=edges,
                density=True,
                histtype="step",
                linewidth=2,
                color=hospital_colors[h],
            )

        ax.set_xlim(edges[0], edges[-1])
        ax.set_xlabel(f"Mean {channel_names[c]} intensity of patch")

    axes[0].set_ylabel("Normalized entries")
    _hospital_legend(axes[0], hospitals, loc="upper left")

    save_figure(fig, plot_path)

    return fig, axes


def plot_blue_vs_red(
    means: np.ndarray,
    hospital_ids: np.ndarray,
    labels: np.ndarray,
    plot_path: str | Sequence[str] | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """
    Mean blue against mean red intensity per patch, for tumor (left) and normal (right) patches.
    """
    hospitals = np.unique(hospital_ids).tolist()

    # common ranges for both panels
    red = means[:, 0]
    blue = means[:, 2]
    x_pad = 0.03 * np.ptp(red)
    y_pad = 0.03 * np.ptp(blue)
    x_min = red.min() - x_pad
    x_max = red.max() + x_pad
    y_min = blue.min() - y_pad
    y_max = blue.max() + y_pad

    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    for label, (ax, class_name) in enumerate(zip(axes, class_names)):
        for h in hospitals:
            mask = (hospital_ids == h) & (labels == label)
            ax.scatter(
                red[mask],
                blue[mask],
                s=4,
                alpha=0.3,
                color=hospital_colors[h],
                rasterized=True,
            ),

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel("Mean red intensity of patch")
        ax.set_ylabel("Mean blue intensity of patch")
        ax.set_title(class_name, loc="right")

    _hospital_legend(axes[0], hospitals, loc="upper left")

    save_figure(fig, plot_path)

    return fig, axes
