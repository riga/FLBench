"""
Generic plotting tools and styles.
"""

from __future__ import annotations

__all__ = [
    "class_colors",
    "get_plot_paths",
    "hospital_colors",
    "privacy_colors",
    "save_figure",
]

import os

import matplotlib.pyplot as plt

from flbench._types import Sequence

# one color per hospital
hospital_colors: list[str] = ["#5790fc", "#f89c20", "#e42536", "#964a8b", "#9c9ca1"]

# colors per combination of dp and ckks
privacy_colors: dict[str, str] = {
    "plain": "#5790fc",
    "dp": "#f89c20",
    "ckks": "#964a8b",
    "dp_ckks": "#e42536",
}

# class colors for plotting, in the order of class_names in flbench.data
class_colors: list[str] = ["#3f90da", "#bd1f01"]


def get_plot_paths(output_dir: str | None, file_name: str, extensions: Sequence[str]) -> list[str] | None:
    if not output_dir:
        return None
    output_dir = os.path.expandvars(os.path.expanduser(output_dir))
    os.makedirs(output_dir, exist_ok=True)
    return [os.path.join(output_dir, f"{file_name}.{ext}") for ext in extensions]


def save_figure(fig: plt.Figure, plot_path: str | Sequence[str] | None) -> None:
    if not plot_path:
        return
    if isinstance(plot_path, str):
        plot_path = [plot_path]
    for path in plot_path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    print(f"written {', '.join(plot_path)}")
