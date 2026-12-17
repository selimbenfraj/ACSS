"""Create reproducible classification splits without exposing row contents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from ai_engine.classification.splitting import (  # noqa: E402
    SplitConfig,
    generate_classification_splits,
    validate_output_target,
    write_split_generation,
)
from ai_engine.classification.data import read_classification_csv  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input CSV path")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dataset-name", default="classification-dataset")
    parser.add_argument("--dataset-source")
    parser.add_argument("--dataset-version")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratify-by", choices=("type", "none"), default="type")
    parser.add_argument(
        "--duplicate-policy", choices=("reject", "remove", "report"), default="reject"
    )
    parser.add_argument(
        "--on-stratification-failure",
        choices=("error", "unstratified"),
        default="error",
    )
    parser.add_argument(
        "--allowed-language",
        action="append",
        help="Allowed BCP47-style language code; repeat for multiple values",
    )
    parser.add_argument(
        "--minimum-metadata-count",
        type=int,
        default=5,
        help="Suppress manifest categories with a smaller count",
    )
    parser.add_argument(
        "--allow-repository-output",
        action="store_true",
        help="Explicitly allow writing generated dataset files inside the Git repository",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    try:
        output_dir = validate_output_target(
            args.output_dir,
            input_path=args.input,
            allow_repository_output=args.allow_repository_output,
        )
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        raise SystemExit("Input CSV does not exist or is not a file")
    try:
        frame = read_classification_csv(input_path)
    except Exception:
        raise SystemExit("Input CSV could not be read using the ACSS CSV contract") from None

    config = SplitConfig(
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed,
        stratify_by=args.stratify_by,
        duplicate_policy=args.duplicate_policy,
        on_stratification_failure=args.on_stratification_failure,
        allowed_languages=tuple(args.allowed_language) if args.allowed_language else None,
        minimum_metadata_count=args.minimum_metadata_count,
    )
    try:
        result = generate_classification_splits(
            frame,
            config=config,
            dataset_name=args.dataset_name,
            dataset_source=args.dataset_source,
            dataset_version=args.dataset_version,
        )
        write_split_generation(
            result,
            output_dir,
            input_path=input_path,
            allow_repository_output=args.allow_repository_output,
        )
    except (TypeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None

    print(json.dumps({
        "status": "dataset splits generated successfully",
        "row_counts": result.validation.row_counts,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
