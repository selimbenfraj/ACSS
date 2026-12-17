"""Fine-tune xlm-roberta-base on validated Chapter 29 Colab inputs.

This entry point is intended for a CUDA Google Colab runtime. It deliberately
refuses CPU-only execution so the base model is never silently trained under
an impractical fallback configuration.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
from typing import Any

import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _load_language_metadata(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        usecols=["split", "row_index", "type", "language"],
        dtype="string",
        keep_default_na=False,
        encoding="utf-8",
    )
    if frame["language"].eq("").any() or frame["split"].eq("").any():
        raise ValueError("Language metadata contains empty language codes")
    return frame


def _build_trainer_callback(patience: int):
    """Create a Transformers callback while keeping Transformers optional at import time."""
    from transformers import TrainerCallback

    from ai_engine.classification.transformer import (
        EarlyStoppingState,
        early_stopping_state_from_history,
        update_early_stopping_state,
    )

    state = EarlyStoppingState()

    class MacroF1EarlyStoppingCallback(TrainerCallback):
        def on_train_begin(self, args, state_obj, control, **kwargs):
            nonlocal state
            state = early_stopping_state_from_history(
                state_obj.log_history, patience=patience
            )
            if state.epochs_without_improvement >= patience:
                control.should_training_stop = True
            return control

        def on_evaluate(self, args, state_obj, control, metrics=None, **kwargs):
            nonlocal state
            metrics = metrics or {}
            score = metrics.get("eval_f1_macro")
            if score is None:
                raise ValueError("Validation did not return eval_f1_macro")
            epoch = max(1, int(round(float(state_obj.epoch or 1))))
            state, should_stop = update_early_stopping_state(
                state, float(score), epoch=epoch, patience=patience
            )
            if should_stop:
                control.should_training_stop = True
            return control

    return MacroF1EarlyStoppingCallback()


def run_training(
    *,
    split_dir: Path,
    language_metadata_path: Path,
    output_dir: Path,
    baseline_reference_path: Path,
    bundle_metadata_path: Path,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 8,
    max_epochs: int = 5,
    max_sequence_length: int = 256,
    resume_from_checkpoint: Path | None = None,
) -> dict[str, Any]:
    import numpy as np
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    from ai_engine.classification.data import (
        load_generated_classification_splits,
        read_classification_csv,
    )
    from ai_engine.classification.pii import PIIAnonymizer
    from ai_engine.classification.transformer import (
        EncodedClassificationDataset,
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
        trainer_metric_scalars,
        save_pretrained_artifacts,
        valid_resume_checkpoint,
        validate_labels,
        validate_language_alignment,
    )

    config = TransformerTrainingConfig(
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_epochs=max_epochs,
        max_sequence_length=max_sequence_length,
    )
    split_dir = split_dir.expanduser().resolve()
    language_metadata_path = language_metadata_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    baseline_reference_path = baseline_reference_path.expanduser().resolve()
    bundle_metadata_path = bundle_metadata_path.expanduser().resolve()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for Chapter 29; CPU fallback is disabled"
        )
    if not split_dir.is_dir() or not language_metadata_path.is_file():
        raise FileNotFoundError("Colab input splits or language metadata are missing")
    if not baseline_reference_path.is_file() or not bundle_metadata_path.is_file():
        raise FileNotFoundError(
            "Chapter 28 reference or bundle provenance metadata is missing"
        )
    if output_dir.exists():
        if resume_from_checkpoint is None or not valid_resume_checkpoint(
            resume_from_checkpoint
        ):
            raise FileExistsError(
                "Output already exists; provide a valid Trainer checkpoint to resume"
            )
        if (output_dir / "best_model").exists():
            raise FileExistsError(
                "A finalized best_model already exists; refusing to overwrite it"
            )
    else:
        output_dir.mkdir(parents=True)

    set_seed(config.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.cuda.get_device_properties(0)
    cuda_capability = torch.cuda.get_device_capability(0)
    use_bf16 = cuda_capability[0] >= 8 and torch.cuda.is_bf16_supported()
    use_fp16 = not use_bf16

    # Strict v3 validation checks hashes, manifest, schemas, rows, class coverage,
    # and cross-split ID/text overlap before fitting begins.
    splits = load_generated_classification_splits(split_dir)
    if (
        len(splits.train.texts),
        len(splits.validation.texts),
        len(splits.test.texts),
    ) != (
        2800,
        600,
        600,
    ):
        raise ValueError("Chapter 29 expects the already approved 2800/600/600 splits")
    train_label_ids = validate_labels(splits.train.labels)
    validation_label_ids = validate_labels(splits.validation.labels)
    metadata = _load_language_metadata(language_metadata_path)
    language_by_split = {}
    for split_name in ("train", "validation", "test"):
        split_rows = read_classification_csv(split_dir / f"{split_name}.csv")
        sidecar_rows = metadata.loc[metadata["split"].eq(split_name)].reset_index(
            drop=True
        )
        language_by_split[split_name] = validate_language_alignment(
            split_rows, sidecar_rows
        )
    if set(metadata["split"]) != {"train", "validation", "test"}:
        raise ValueError("Language metadata contains unsupported split names")
    validation_languages = language_by_split["validation"]

    # The stateless anonymizer is initialized from train only; its identical
    # deterministic transform is applied to validation and later to test.
    anonymizer = PIIAnonymizer(default_phone_region="TN").fit(splits.train.texts)
    train_texts = anonymizer.transform(splits.train.texts)
    validation_texts = anonymizer.transform(splits.validation.texts)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_IDENTIFIER, use_fast=True)
    train_encoded = tokenize_texts(
        tokenizer, train_texts, max_sequence_length=config.max_sequence_length
    )
    validation_encoded = tokenize_texts(
        tokenizer, validation_texts, max_sequence_length=config.max_sequence_length
    )
    train_dataset = EncodedClassificationDataset(train_encoded, train_label_ids)
    validation_dataset = EncodedClassificationDataset(
        validation_encoded, validation_label_ids
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_IDENTIFIER,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    def compute_metrics(eval_prediction):
        logits, label_ids = eval_prediction
        predicted_ids = np.asarray(logits).argmax(axis=-1).tolist()
        true_labels = [ID2LABEL[int(value)] for value in label_ids.tolist()]
        predicted_labels = [ID2LABEL[int(value)] for value in predicted_ids]
        metrics = calculate_transformer_metrics(true_labels, predicted_labels)
        return trainer_metric_scalars(metrics)

    checkpoint_dir = output_dir / "checkpoints"
    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=config.max_epochs,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        optim=config.optimizer,
        lr_scheduler_type=config.scheduler,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        load_best_model_at_end=True,
        save_total_limit=2,
        fp16=use_fp16,
        bf16=use_bf16,
        gradient_checkpointing=config.gradient_checkpointing,
        dataloader_num_workers=config.dataloader_num_workers,
        seed=config.seed,
        data_seed=config.seed,
        report_to="none",
        save_safetensors=True,
        disable_tqdm=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[_build_trainer_callback(config.early_stopping_patience)],
    )
    resume_path = None
    if resume_from_checkpoint is not None:
        resume_from_checkpoint = resume_from_checkpoint.expanduser().resolve()
        if not valid_resume_checkpoint(resume_from_checkpoint):
            raise ValueError("Resume path is not a complete Trainer checkpoint")
        try:
            resume_from_checkpoint.relative_to((output_dir / "checkpoints").resolve())
        except ValueError:
            raise ValueError(
                "Resume checkpoint must be under this run's checkpoints directory"
            ) from None
        resume_path = str(resume_from_checkpoint)
    started = __import__("time").perf_counter()
    train_output = trainer.train(resume_from_checkpoint=resume_path)
    training_duration = __import__("time").perf_counter() - started
    if not trainer.state.best_model_checkpoint or trainer.state.best_metric is None:
        raise RuntimeError("Trainer did not select a validation Macro-F1 checkpoint")
    best_model_dir = output_dir / "best_model"
    save_pretrained_artifacts(trainer.model, tokenizer, best_model_dir)
    shutil.copy2(
        REPOSITORY_ROOT / "ai_engine" / "classification" / "transformer_inference.py",
        output_dir / "inference_pipeline.py",
    )

    # Reload from the export and compare predictions on validation only.
    reloaded_tokenizer = AutoTokenizer.from_pretrained(best_model_dir, use_fast=True)
    reloaded_model = AutoModelForSequenceClassification.from_pretrained(best_model_dir)
    reloaded_model.to(torch.device("cuda"))
    reloaded_model.eval()
    validation_reload_encoded = tokenize_texts(
        reloaded_tokenizer,
        validation_texts[: min(16, len(validation_texts))],
        max_sequence_length=config.max_sequence_length,
    )
    small_batch = reloaded_tokenizer.pad(
        validation_reload_encoded, padding=True, return_tensors="pt"
    )
    small_batch = {key: value.to("cuda") for key, value in small_batch.items()}
    with torch.inference_mode():
        reload_predictions = (
            reloaded_model(**small_batch).logits.argmax(dim=-1).cpu().tolist()
        )
    reference_logits = trainer.predict(
        EncodedClassificationDataset(
            validation_encoded[: len(reload_predictions)],
            validation_label_ids[: len(reload_predictions)],
        )
    ).predictions
    reference_predictions = np.asarray(reference_logits).argmax(axis=-1).tolist()
    assert_prediction_equivalence(reference_predictions, reload_predictions)
    del reloaded_model, small_batch
    torch.cuda.empty_cache()

    # Test PII preprocessing, tokenization, and predictions happen only after
    # validation selected and reloaded the best checkpoint.
    test_label_ids = validate_labels(splits.test.labels)
    test_texts = anonymizer.transform(splits.test.texts)
    test_encoded = tokenize_texts(
        tokenizer, test_texts, max_sequence_length=config.max_sequence_length
    )
    test_dataset = EncodedClassificationDataset(test_encoded, test_label_ids)
    test_languages = language_by_split["test"]
    test_output = trainer.predict(test_dataset, metric_key_prefix="test")
    test_predicted_ids = np.asarray(test_output.predictions).argmax(axis=-1).tolist()
    test_true_labels = list(splits.test.labels)
    test_predicted_labels = [ID2LABEL[int(value)] for value in test_predicted_ids]
    test_metrics = calculate_transformer_metrics(
        test_true_labels, test_predicted_labels
    )
    language_metrics = calculate_language_metrics(
        test_true_labels, test_predicted_labels, test_languages
    )
    records = prediction_records(
        test_true_labels, test_predicted_labels, test_languages
    )

    validation_output = trainer.predict(
        validation_dataset, metric_key_prefix="validation_final"
    )
    validation_predicted_ids = (
        np.asarray(validation_output.predictions).argmax(axis=-1).tolist()
    )
    validation_predicted_labels = [
        ID2LABEL[int(value)] for value in validation_predicted_ids
    ]
    validation_metrics = calculate_transformer_metrics(
        list(splits.validation.labels), validation_predicted_labels
    )
    # This final validation prediction supports the language comparison and is
    # not involved in changing the already selected checkpoint.
    validation_per_language = calculate_language_metrics(
        list(splits.validation.labels),
        validation_predicted_labels,
        validation_languages,
    )

    baseline = json.loads(baseline_reference_path.read_text(encoding="utf-8"))
    bundle = json.loads(bundle_metadata_path.read_text(encoding="utf-8"))
    manifest_path = split_dir / "manifest.json"
    split_csv_hashes = {
        f"{name}.csv": _sha256(split_dir / f"{name}.csv")
        for name in ("train", "validation", "test")
    }
    inference_seconds = float(test_output.metrics.get("test_runtime", 0.0))
    inference_latency_ms = (
        inference_seconds * 1000.0 / len(test_texts) if test_texts else None
    )
    history = [
        {
            key: value
            for key, value in row.items()
            if isinstance(value, (str, int, float, bool)) or value is None
        }
        for row in trainer.state.log_history
    ]
    reference_metrics = baseline["test_metrics"]
    chapter28_validation_languages = baseline.get("validation_language_metrics", {})
    validation_language_comparison = {}
    for language, model_metrics in validation_per_language.items():
        reference = chapter28_validation_languages.get(language, {})
        chapter28_f1 = reference.get("selected_f1_macro")
        chapter28_accuracy = reference.get("selected_accuracy")
        validation_language_comparison[language] = {
            "support": model_metrics["support"],
            "chapter28_validation_f1_macro": chapter28_f1,
            "xlmr_validation_f1_macro": model_metrics["macro_f1"],
            "validation_f1_macro_delta": (
                float(model_metrics["macro_f1"]) - float(chapter28_f1)
                if chapter28_f1 is not None and model_metrics["macro_f1"] is not None
                else None
            ),
            "chapter28_validation_accuracy": chapter28_accuracy,
            "xlmr_validation_accuracy": model_metrics["accuracy"],
        }
    best_epoch_entry = best_validation_checkpoint(trainer.state.log_history)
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
            "split_manifest_sha256": _sha256(manifest_path),
            "split_csv_sha256": split_csv_hashes,
            "split_sizes": {
                "train": len(splits.train.texts),
                "validation": len(splits.validation.texts),
                "test": len(splits.test.texts),
            },
        },
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_vram_bytes": int(device.total_memory),
            "cuda_version": torch.version.cuda,
            "torch_version": torch.__version__,
            "transformers_version": __import__("transformers").__version__,
            "mixed_precision": "bf16" if use_bf16 else "fp16",
        },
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
            "duration_seconds": training_duration,
            "epochs_completed": int(round(float(trainer.state.epoch or 0))),
            "best_epoch": int(round(float(best_epoch_entry["epoch"])))
            if best_epoch_entry.get("epoch") is not None
            else None,
            "best_validation_macro_f1": float(trainer.state.best_metric),
            "best_checkpoint": Path(trainer.state.best_model_checkpoint).name,
            "history": history,
            "final_train_loss": float(train_output.training_loss),
        },
        "validation": {
            "metrics": {
                key: float(validation_metrics[key])
                for key in (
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
        },
        "test": {
            "metrics": {
                key: float(test_metrics[key])
                for key in (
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
            "per_language": language_metrics,
            "predictions_file": "test_predictions.csv",
        },
        "artifact_metrics": {
            "model_size_bytes": directory_size_bytes(best_model_dir),
            "test_inference_runtime_seconds": inference_seconds,
            "test_inference_latency_ms_per_sample": inference_latency_ms,
            "latency_scope": "tokenized test batch prediction; text anonymization/tokenization excluded",
        },
        "chapter28_comparison": {
            "test_f1_macro": float(reference_metrics["f1_macro"]),
            "test_accuracy": float(reference_metrics["accuracy"]),
            "test_f1_macro_delta": float(test_metrics["f1_macro"])
            - float(reference_metrics["f1_macro"]),
            "validation_language_comparison": validation_language_comparison,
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
        "privacy": "No raw text or ticket IDs are included in reports; test predictions are row-indexed aggregate labels and language only.",
    }

    _write_json(output_dir / "label_mapping.json", results["label_mapping"])
    _write_json(output_dir / "training_configuration.json", config.to_dict())
    _write_json(output_dir / "training_history.json", history)
    _write_json(output_dir / "validation_results.json", results["validation"])
    _write_json(output_dir / "test_results.json", results["test"])
    _write_json(
        output_dir / "reproducibility_metadata.json",
        results["reproducibility"]
        | {"dataset": results["dataset"], "hardware": results["hardware"]},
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
    print(
        f"XLM-R checkpoint selected by validation Macro-F1: {float(trainer.state.best_metric):.6f}"
    )
    print(f"Final test Macro-F1: {float(test_metrics['f1_macro']):.6f}")
    print(f"Artifacts saved to {output_dir}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--language-metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-reference", type=Path, required=True)
    parser.add_argument("--bundle-metadata", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-epochs", type=int, default=5)
    parser.add_argument("--max-sequence-length", type=int, default=256)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args()
    run_training(
        split_dir=args.split_dir,
        language_metadata_path=args.language_metadata,
        output_dir=args.output_dir,
        baseline_reference_path=args.baseline_reference,
        bundle_metadata_path=args.bundle_metadata,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_epochs=args.max_epochs,
        max_sequence_length=args.max_sequence_length,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )


if __name__ == "__main__":
    main()
