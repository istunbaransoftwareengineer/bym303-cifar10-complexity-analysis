"""
YAML configuration support for the experiment drivers.

A config file only sets argparse *defaults*; anything given on the command line
still wins. Unknown keys are rejected so that a typo cannot silently fall back
to a default value.

    python src/run_experiments.py --config configs/main.yaml
    python src/run_experiments.py --config configs/main.yaml --seeds 0 1   # override
"""
import argparse

import yaml


def parse_with_config(parser: argparse.ArgumentParser, argv=None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    known, _ = pre.parse_known_args(argv)
    parser.add_argument("--config", help="YAML file with default values for the options below")
    if known.config:
        with open(known.config, encoding="utf-8") as f:
            values = yaml.safe_load(f) or {}
        dests = {a.dest for a in parser._actions}
        cleaned = {}
        for key, value in values.items():
            dest = key.replace("-", "_")
            if dest not in dests:
                raise SystemExit(f"Unknown key '{key}' in {known.config}")
            cleaned[dest] = value
        parser.set_defaults(**cleaned)
    return parser.parse_args(argv)
