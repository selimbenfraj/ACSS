"""Train and validate the multilingual TF-IDF + Linear SVM baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

DEFAULT_MODEL_PATH = (
    REPOSITORY_ROOT / "models" / "classification" / "multilingual_type" / "tfidf_linear_svm.joblib"
)


def main() -> None:
    from ai_engine.classification.data import (
        DEFAULT_DATA_DIR,
        load_classification_splits,
    )
    from ai_engine.classification.evaluate import (
        REQUIRED_METRICS,
        evaluate_classifier,
    )
    from ai_engine.classification.predict import save_classifier
    from ai_engine.classification.preprocessing import TfidfSvmConfig
    from ai_engine.classification.train import train_classifier

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing train.csv, validation.csv, and test.csv",
    )
    parser.add_argument(
        "--data-format",
        choices=("legacy", "generated"),
        required=True,
        help=(
            "Required: explicitly select legacy CSV loading or 'generated' "
            "to require and verify the split publication manifest"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output path for the complete scikit-learn pipeline",
    )
    arguments = parser.parse_args()

    if arguments.data_format == "generated":
        from ai_engine.classification.data import load_generated_classification_splits

        splits = load_generated_classification_splits(arguments.data_dir)
    else:
        splits = load_classification_splits(arguments.data_dir)
    config = TfidfSvmConfig()
    training = train_classifier(splits.train.texts, splits.train.labels, config)
    evaluation = evaluate_classifier(
        training.model,
        splits.validation.texts,
        splits.validation.labels,
    )
    artifact_path = save_classifier(training.model, arguments.output)

    print("Validation metrics:")
    for name in REQUIRED_METRICS:
        print(f"  {name}: {evaluation[name]:.6f}")
    print(f"Training duration (seconds): {training.duration_seconds:.6f}")
    print(f"Training samples: {training.sample_count}")
    print(f"Model artifact: {artifact_path}")
    print("Effective configuration:")
    print(json.dumps(training.config.to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
