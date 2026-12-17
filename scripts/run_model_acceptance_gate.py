"""Run the read-only Chapter 45 acceptance gate over a recovery report.

This script never trains, re-evaluates a test split, registers, promotes,
deploys, or serves a model. It also supplies no business approvals: to obtain a
positive decision a caller must provide explicit, authorized metric minimums
and approvals through the library API.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from mlops.evaluation.model_acceptance import BusinessAcceptanceCriteria  # noqa: E402
from mlops.evaluation.model_acceptance_gate import (  # noqa: E402
    GatePolicy,
    generate_acceptance_report,
    load_candidates_from_recovery_report,
)

DEFAULT_RECOVERY_REPORT = REPOSITORY_ROOT / "docs/mlops/chapter44_model_recovery_report.json"


def _parse_pairs(values: list[str] | None) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for value in values or []:
        if "=" not in value:
            raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got {value!r}")
        name, item = value.split("=", 1)
        if not name.strip() or not item.strip():
            raise argparse.ArgumentTypeError(f"expected non-empty NAME=VALUE, got {value!r}")
        parsed[name.strip()] = item.strip()
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recovery-report",
        type=Path,
        default=DEFAULT_RECOVERY_REPORT,
        help="read-only recovery report JSON (default: Chapter 44 report)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="write the structured report here instead of stdout",
    )
    parser.add_argument(
        "--minimum-metric",
        action="append",
        dest="minimum_metrics",
        metavar="NAME=VALUE",
        help="explicitly approved metric floor; repeatable; no defaults",
    )
    parser.add_argument(
        "--expected-preprocessing-contract",
        help="expected preprocessing contract; compatibility is not checked when omitted",
    )
    parser.add_argument(
        "--expected-dependency",
        action="append",
        dest="expected_dependencies",
        metavar="NAME=VERSION",
        help="expected dependency version; repeatable",
    )
    parser.add_argument(
        "--verify-artifact-files",
        action="store_true",
        help="recompute artifact SHA-256 from local files instead of trusting recorded digests",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    minimums = {
        name: float(value) for name, value in _parse_pairs(args.minimum_metrics).items()
    }
    criteria = BusinessAcceptanceCriteria(metric_minimums=minimums)
    policy = GatePolicy(
        expected_preprocessing_contract=args.expected_preprocessing_contract,
        expected_dependency_versions=_parse_pairs(args.expected_dependencies),
        verify_artifact_files=args.verify_artifact_files,
    )
    candidates = load_candidates_from_recovery_report(args.recovery_report)
    collection = generate_acceptance_report(candidates, policy, criteria)
    payload = json.dumps(collection.to_dict(), indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
