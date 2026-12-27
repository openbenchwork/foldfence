"""Command line interface for FoldFence."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .arrangements import ARRANGEMENTS
from .cases import ExperimentConfig, default_encoder_spec
from .datasets import DATASET_NAMES, DATASET_SPECS
from .encoders import LIBRARIES
from .splits import SPLIT_STRATEGIES
from .study import evaluate_config


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="foldfence", description="Detect validation-label leakage into out-of-fold training features")
    parser.add_argument("--version", action="version", version=f"foldfence {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list-datasets", help="List deterministic synthetic datasets")

    audit = sub.add_parser("audit", help="Run a held-out-label intervention audit for one configuration")
    audit.add_argument("--library", choices=LIBRARIES, required=True)
    audit.add_argument("--dataset", choices=DATASET_NAMES, required=True)
    audit.add_argument("--split", choices=SPLIT_STRATEGIES, default="stratified_kfold")
    audit.add_argument("--arrangement", choices=ARRANGEMENTS, default="global_oof_kfold")
    audit.add_argument("--seed", type=int, default=4000)
    audit.add_argument("--outer-splits", type=int, default=4)
    audit.add_argument("--inner-splits", type=int, default=3)
    audit.add_argument("--fail-on-leak", action="store_true", help="Exit with status 2 when leakage is detected")
    return parser


def _cmd_list_datasets() -> int:
    rows = []
    for name in DATASET_NAMES:
        spec = DATASET_SPECS[name]
        rows.append(
            {
                "name": name,
                "n_rows": int(spec["n_rows"]),
                "n_groups": int(spec["n_groups"]),
                "target_type": spec["target_type"],
                "n_features": 2,
                "seed": int(spec["seed"]),
            }
        )
    print(json.dumps({"datasets": rows}, indent=2, sort_keys=True))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    target_type = str(DATASET_SPECS[args.dataset]["target_type"])
    config = ExperimentConfig(
        library=args.library,
        split_strategy=args.split,
        arrangement=args.arrangement,
        dataset_id=args.dataset,
        target_type=target_type,
        seed=int(args.seed),
        encoder=default_encoder_spec(args.library, target_type),
        outer_n_splits=int(args.outer_splits),
        inner_n_splits=int(args.inner_splits),
    )
    result = evaluate_config(config)
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.fail_on_leak and result["leak_detected"]:
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "list-datasets":
        return _cmd_list_datasets()
    if args.command == "audit":
        return _cmd_audit(args)
    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
