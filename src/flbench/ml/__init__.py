"""
Machine learning models and tools for their training and testing.
"""

from __future__ import annotations

__all__: list[str] = []

import argparse


def _setup_parser(subparsers: argparse._SubParsersAction) -> None:
    # import lazily
    from flbench.ml import evaluation, local

    parser = subparsers.add_parser("train", help="train models", description="Train models.")
    model_subparsers = parser.add_subparsers(dest="model", required=True)
    local._setup_parser(model_subparsers)

    evaluation._setup_parser(subparsers)
