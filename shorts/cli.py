"""The command line: every module in shorts/commands adds one subcommand."""
from __future__ import annotations

import argparse
import importlib
import pkgutil

from shorts import commands


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shorts.py", description="Make, check, fix and deliver short-form video.")
    sub = parser.add_subparsers(dest="command", required=True)
    for module in sorted(m.name for m in pkgutil.iter_modules(commands.__path__) if not m.name.startswith("_")):
        importlib.import_module(f"shorts.commands.{module}").register(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"error: {error.args[0] if error.args else error}")
        return 2
