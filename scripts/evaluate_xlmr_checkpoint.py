"""Finish Chapter 29 evaluation/export from a saved Colab checkpoint, no training."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def latest_trainer_checkpoint(checkpoint_dir: Path) -> tuple[Path, dict[str, Any]]:
    candidates = []
    for path in checkpoint_dir.glob("checkpoint-*"):
        state_path = path / "trainer_state.json"
        args_path = path / "training_args.bin"
        if state_path.is_file() and args_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            candidates.append((int(state.get("global_step", -1)), path, state))
    if not candidates:
        raise FileNotFoundError("No complete Chapter 29 Trainer checkpoint was found")
    _, path, state = max(candidates, key=lambda item: item[0])
    if not state.get("best_model_checkpoint") or state.get("best_metric") is None:
        raise ValueError("Trainer checkpoint does not record a selected best model")
    return path, state


def evaluate_saved_checkpoint(
    *,
    split_dir: Path,
    language_metadata_path: Path,
    output_dir: Path,
    baseline_reference_path: Path,
    bundle_metadata_path: Path,
    max_sequence_length: int = 256,
) -> dict[str, Any]:
    """Evaluate the already selected saved model; never constructs a Trainer/train loop."""
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

    from ai_engine.classification.data import (
        load_generated_classification_splits,
        read_classification_csv,
    )
    from ai_engine.classification.pii import PIIAnonymizer
    from ai_engine.classification.transformer import (
        ID2LABEL,
        LABEL2ID,
        MODEL_IDENTIFIER,
        TransformerTrainingConfig,
        assert_prediction_equivalence,
        best_validation_checkpoint,
        calculate_language_metrics,
        calculate_transformer_metrics,
        directory_size_bytes,
        prediction_records,
        tokenize_texts,
        valid_resume_checkpoint,
        validate_labels,
        validate_language_alignment,
    )

    split_dir = split_dir.expanduser().resolve()
    language_metadata_path = language_metadata_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    baseline_reference_path = baseline_reference_path.expanduser().resolve()
    bundle_metadata_path = bundle_metadata_path.expanduser().resolve()
    model_dir = output_dir / "best_model"
    marker = output_dir / "test_evaluation_started.json"
    final_outputs = (output_dir / "results.json", output_dir / "test_results.json")
    if not output_dir.is_dir() or not model_dir.is_dir():
        raise FileNotFoundError("Saved Chapter 29 output or best_model is missing")
    if marker.exists() or any(path.exists() for path in final_outputs):
        raise FileExistsError(
            "Test evaluation was already started or results exist; refusing a second test pass"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Chapter 29 evaluation")
    checkpoint, trainer_state = latest_trainer_checkpoint(output_dir / "checkpoints")
    if not valid_resume_checkpoint(checkpoint):
        raise ValueError("Latest Trainer checkpoint is incomplete")

    # This pickle is produced by this run's Hugging Face Trainer. Do not use this
    # recovery command on checkpoints downloaded from an untrusted source.
    saved_args = torch.load(
        checkpoint / "training_args.bin", map_location="cpu", weights_only=False
    )
    expected_checkpoint_dir = (output_dir / "checkpoints").resolve()
    if Path(saved_args.output_dir).expanduser().resolve() != expected_checkpoint_dir:
        raise ValueError(
            "Saved training arguments do not belong to this Chapter 29 output"
        )
    config = TransformerTrainingConfig(
        batch_size=int(saved_args.per_device_train_batch_size),
        gradient_accumulation_steps=int(saved_args.gradient_accumulation_steps),
        max_epochs=int(saved_args.num_train_epochs),
        learning_rate=float(saved_args.learning_rate),
        weight_decay=float(saved_args.weight_decay),
        max_sequence_length=max_sequence_length,
        seed=int(saved_args.seed),
        early_stopping_patience=2,
        optimizer=str(getattr(saved_args.optim, "value", saved_args.optim)),
        scheduler=str(
            getattr(saved_args.lr_scheduler_type, "value", saved_args.lr_scheduler_type)
        ),
        gradient_checkpointing=bool(saved_args.gradient_checkpointing),
        dataloader_num_workers=int(saved_args.dataloader_num_workers),
    )
    set_seed(config.seed)
    splits = load_generated_classification_splits(split_dir)
    if (
        len(splits.train.texts),
        len(splits.validation.texts),
        len(splits.test.texts),
    ) != (2800, 600, 600):
        raise ValueError("Chapter 29 requires the existing 2800/600/600 split files")
    validate_labels(splits.train.labels)
    validate_labels(splits.validation.labels)
    validate_labels(splits.test.labels)

    language_frame = pd.read_csv(
        language_metadata_path,
        usecols=["split", "row_index", "type", "language"],
        dtype="string",
        keep_default_na=False,
        encoding="utf-8",
    )
    if language_frame["language"].eq("").any():
        raise ValueError("Language sidecar has empty language values")
    language_by_split = {}
    for split_name in ("train", "validation", "test"):
        rows = read_classification_csv(split_dir / f"{split_name}.csv")
        sidecar = language_frame.loc[
            language_frame["split"].eq(split_name)
        ].reset_index(drop=True)
        language_by_split[split_name] = validate_language_alignment(rows, sidecar)
    if set(language_frame["split"]) != {"train", "validation", "test"}:
        raise ValueError("Language sidecar contains unsupported split names")

    anonymizer = PIIAnonymizer(default_phone_region="TN").fit(splits.train.texts)
    validation_texts = anonymizer.transform(splits.validation.texts)
    test_texts = anonymizer.transform(splits.test.texts)
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, use_fast=True, local_files_only=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True
    )
    if model.config.label2id != LABEL2ID or model.config.id2label != ID2LABEL:
        raise ValueError("Saved model label mapping does not match Chapter 29 contract")
    model.to("cuda")
    model.eval()
    device = torch.device("cuda")

    def predict(
        texts: tuple[str, ...] | list[str], *, batch_size: int
    ) -> tuple[list[str], float]:
        encoded = tokenize_texts(
            tokenizer, texts, max_sequence_length=config.max_sequence_length
        )
        predicted_ids = []
        torch.cuda.synchronize()
        started = time.perf_counter()
        for start in range(0, len(encoded), batch_size):
            batch = tokenizer.pad(
                encoded[start : start + batch_size], padding=True, return_tensors="pt"
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.inference_mode():
                logits = model(**batch).logits
            predicted_ids.extend(np.asarray(logits.argmax(dim=-1).cpu()).tolist())
        torch.cuda.synchronize()
        return [
            ID2LABEL[int(value)] for value in predicted_ids
        ], time.perf_counter() - started

    # Verify the saved export can be loaded and gives stable predictions before
    # consuming the test split. Validation is the only data used for this check.
    validation_subset = validation_texts[: min(16, len(validation_texts))]
    first_reload_predictions, _ = predict(
        validation_subset, batch_size=config.batch_size
    )
    del model
    torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True
    )
    model.to(device)
    model.eval()
    second_reload_predictions, _ = predict(
        validation_subset, batch_size=config.batch_size
    )
    assert_prediction_equivalence(
        [LABEL2ID[label] for label in first_reload_predictions],
        [LABEL2ID[label] for label in second_reload_predictions],
    )

    validation_predictions, _ = predict(validation_texts, batch_size=config.batch_size)
    validation_labels = list(splits.validation.labels)
    validation_metrics = calculate_transformer_metrics(
        validation_labels, validation_predictions
    )
    validation_languages = language_by_split["validation"]
    validation_per_language = calculate_language_metrics(
        validation_labels, validation_predictions, validation_languages
    )

    # Persist a one-way marker before the sole test prediction. If execution is
    # interrupted here, require manual review instead of silently reusing test.
    marker.write_text(
        json.dumps(
            {
                "started_at_utc": datetime.now(UTC).isoformat(),
                "test_rows": len(test_texts),
            }
        ),
        encoding="utf-8",
    )
    test_predictions, inference_seconds = predict(
        test_texts, batch_size=config.batch_size
    )
    test_labels = list(splits.test.labels)
    test_metrics = calculate_transformer_metrics(test_labels, test_predictions)
    test_languages = language_by_split["test"]
    per_language = calculate_language_metrics(
        test_labels, test_predictions, test_languages
    )
    records = prediction_records(test_labels, test_predictions, test_languages)

    history = trainer_state.get("log_history", [])
    best_epoch_row = best_validation_checkpoint(history)
    baseline = json.loads(baseline_reference_path.read_text(encoding="utf-8"))
    bundle = json.loads(bundle_metadata_path.read_text(encoding="utf-8"))
    reference_metrics = baseline["test_metrics"]
    language_comparison = {}
    for language, values in validation_per_language.items():
        reference = baseline.get("validation_language_metrics", {}).get(language, {})
        old_f1 = reference.get("selected_f1_macro")
        language_comparison[language] = {
            "support": values["support"],
            "chapter28_validation_f1_macro": old_f1,
            "xlmr_validation_f1_macro": values["macro_f1"],
            "validation_f1_macro_delta": (
                float(values["macro_f1"]) - float(old_f1)
                if old_f1 is not None and values["macro_f1"] is not None
                else None
            ),
            "chapter28_validation_accuracy": reference.get("selected_accuracy"),
            "xlmr_validation_accuracy": values["accuracy"],
        }
    split_hashes = {
        f"{name}.csv": _sha256(split_dir / f"{name}.csv")
        for name in ("train", "validation", "test")
    }
    hardware = {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_vram_bytes": int(torch.cuda.get_device_properties(0).total_memory),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "mixed_precision": "bf16"
        if saved_args.bf16
        else "fp16"
        if saved_args.fp16
        else "none",
    }
    validation_result = {
        "metrics": {
            name: float(validation_metrics[name])
            for name in (
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "f1_weighted",
            )
        },
        "classification_report": validation_metrics["classification_report"],
        "confusion_matrix": validation_metrics["confusion_matrix"],
        "labels": validation_metrics["labels"],
        "per_language": validation_per_language,
    }
    test_result = {
        "metrics": {
            name: float(test_metrics[name])
            for name in (
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro",
                "f1_weighted",
            )
        },
        "classification_report": test_metrics["classification_report"],
        "confusion_matrix": test_metrics["confusion_matrix"],
        "labels": test_metrics["labels"],
        "per_language": per_language,
        "predictions_file": "test_predictions.csv",
    }
    results = {
        "model_identifier": MODEL_IDENTIFIER,
        "label_mapping": {
            "label2id": LABEL2ID,
            "id2label": {str(k): v for k, v in ID2LABEL.items()},
        },
        "configuration": config.to_dict(),
        "dataset": {
            "provenance": bundle["dataset_provenance"],
            "version": bundle["dataset_version"],
            "source_sha256": bundle.get("source_sha256"),
            "split_manifest_sha256": _sha256(split_dir / "manifest.json"),
            "split_csv_sha256": split_hashes,
            "split_sizes": {
                "train": len(splits.train.texts),
                "validation": len(validation_labels),
                "test": len(test_labels),
            },
        },
        "hardware": hardware,
        "reproducibility": {
            "seed": config.seed,
            "code_version": bundle.get("code_version"),
            "code_state": bundle.get("code_state"),
            "source_bundle_sha256": bundle.get("source_bundle_sha256"),
            "source_files_sha256": bundle.get("source_files_sha256"),
            "python_version": platform.python_version(),
            "generated_at_utc": datetime.now(UTC).isoformat(),
        },
        "training": {
            "duration_seconds": None,
            "duration_limitation": "Not persisted in Trainer checkpoint; no training was rerun.",
            "epochs_completed": int(round(float(trainer_state.get("epoch") or 0))),
            "best_epoch": int(round(float(best_epoch_row["epoch"])))
            if best_epoch_row.get("epoch") is not None
            else None,
            "best_validation_macro_f1": float(trainer_state["best_metric"]),
            "best_checkpoint": Path(trainer_state["best_model_checkpoint"]).name,
            "history": history,
            "final_train_loss": None,
        },
        "validation": validation_result,
        "test": test_result,
        "artifact_metrics": {
            "model_size_bytes": directory_size_bytes(model_dir),
            "test_inference_runtime_seconds": inference_seconds,
            "test_inference_latency_ms_per_sample": inference_seconds
            * 1000
            / len(test_texts),
            "latency_scope": "tokenized prediction; PII anonymization and tokenization excluded",
        },
        "chapter28_comparison": {
            "test_f1_macro": float(reference_metrics["f1_macro"]),
            "test_accuracy": float(reference_metrics["accuracy"]),
            "test_f1_macro_delta": float(test_metrics["f1_macro"])
            - float(reference_metrics["f1_macro"]),
            "validation_language_comparison": language_comparison,
            "test_language_metrics_available_for_chapter28": baseline.get(
                "test_language_metrics"
            )
            is not None,
            "problem_f1": {
                "chapter28": float(baseline["per_class"]["Problem"]["f1_score"]),
                "xlmr": float(
                    test_metrics["classification_report"]["Problem"]["f1-score"]
                ),
            },
            "change_f1": {
                "chapter28": float(baseline["per_class"]["Change"]["f1_score"]),
                "xlmr": float(
                    test_metrics["classification_report"]["Change"]["f1-score"]
                ),
            },
        },
        "privacy": "Reports contain aggregate metrics and row-indexed labels/language only; no text or ticket IDs.",
    }
    _write_json(output_dir / "label_mapping.json", results["label_mapping"])
    _write_json(output_dir / "training_configuration.json", config.to_dict())
    _write_json(output_dir / "training_history.json", history)
    _write_json(output_dir / "validation_results.json", validation_result)
    _write_json(output_dir / "test_results.json", test_result)
    _write_json(
        output_dir / "reproducibility_metadata.json",
        results["reproducibility"]
        | {"dataset": results["dataset"], "hardware": hardware},
    )
    _write_json(
        output_dir / "chapter28_comparison.json", results["chapter28_comparison"]
    )
    _write_json(output_dir / "results.json", results)
    pd.DataFrame(records).to_csv(
        output_dir / "test_predictions.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame(
        test_metrics["confusion_matrix"],
        index=test_metrics["labels"],
        columns=test_metrics["labels"],
    ).to_csv(output_dir / "test_confusion_matrix.csv", encoding="utf-8")
    marker.unlink()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--language-metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-reference", type=Path, required=True)
    parser.add_argument("--bundle-metadata", type=Path, required=True)
    parser.add_argument("--max-sequence-length", type=int, default=256)
    args = parser.parse_args()
    results = evaluate_saved_checkpoint(
        split_dir=args.split_dir,
        language_metadata_path=args.language_metadata,
        output_dir=args.output_dir,
        baseline_reference_path=args.baseline_reference,
        bundle_metadata_path=args.bundle_metadata,
        max_sequence_length=args.max_sequence_length,
    )
    print(f"Validation Macro-F1: {results['validation']['metrics']['f1_macro']:.6f}")
    print(f"Final test Macro-F1: {results['test']['metrics']['f1_macro']:.6f}")
    print("Evaluation and artifact export completed without model training.")


if __name__ == "__main__":
    main()
