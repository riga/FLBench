"""
Evaluation studies across trained models.
"""

from __future__ import annotations

__all__: list[str] = []

import argparse


def _setup_parser(subparsers: argparse._SubParsersAction) -> None:
    # import lazily
    from flbench.evaluation import history, matrix, privacy

    matrix._setup_parser(subparsers)
    history._setup_parser(subparsers)
    privacy._setup_parser(subparsers)
