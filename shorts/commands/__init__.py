"""Command line subcommands, one module each:

    def register(sub):                       # sub: argparse subparsers
        p = sub.add_parser("check", help="test a finished video")
        p.set_defaults(run=run)

    def run(args) -> int:                    # the exit code
"""
