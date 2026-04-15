import argparse
import importlib
import sys


COMMANDS = {
    "train": {
        "target": "liver_predict.cli.train:main",
        "help": "Train the main model and optionally run final evaluation.",
    },
    "eval": {
        "target": "liver_predict.cli.eval:main",
        "help": "Evaluate a trained checkpoint.",
    },
    "diagnose": {
        "target": "liver_predict.analysis.confidence_diagnostics:main",
        "help": "Run confidence diagnostics on a checkpoint.",
    },
    "calibrate": {
        "target": "liver_predict.analysis.temperature_scaling:main",
        "help": "Fit temperature scaling on the validation split.",
    },
    "segment": {
        "target": "liver_predict.preprocess.segment:main",
        "help": "Segment WSI slides into tissue-aware tiles.",
    },
}

ALIASES = {
    "diag": "diagnose",
    "confidence": "diagnose",
    "temperature": "calibrate",
}


def _load_callable(target):
    module_name, func_name = target.split(":", 1)
    module = importlib.import_module(module_name)
    return getattr(module, func_name)


def _resolve_command(command):
    if command in COMMANDS:
        return command
    return ALIASES.get(command)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m liver_predict",
        description="Unified command entrypoint for training, evaluation, diagnostics, and preprocessing.",
        epilog="Example: python -m liver_predict train --skip-eval",
    )
    parser.add_argument(
        "command",
        nargs="?",
        help="Subcommand to run: " + ", ".join(sorted(COMMANDS.keys())),
    )
    parser.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to the selected subcommand.",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        return 1

    command = _resolve_command(args.command)
    if command is None:
        parser.error(f"Unknown command: {args.command}")

    forwarded_args = list(args.args)
    entrypoint = _load_callable(COMMANDS[command]["target"])
    return entrypoint(forwarded_args)


if __name__ == "__main__":
    raise SystemExit(main())
