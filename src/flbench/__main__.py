"""
Command line entry point that dispatches to subprograms.
"""

from __future__ import annotations

import argparse

from flbench._types import Sequence


def main(argv: Sequence[str] | None = None) -> None:
    from flbench import evaluation, ml

    parser = argparse.ArgumentParser(prog="flbench", description="FLBench cli")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for module in (ml, evaluation):
        module._setup_parser(subparsers)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
