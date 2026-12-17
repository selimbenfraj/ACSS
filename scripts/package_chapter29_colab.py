"""Package validated Chapter 29 inputs and the minimum ACSS source for Colab.

The archive is created only when this command is run, outside the Git checkout.
It contains approved generated splits and a validated ID-free language sidecar,
but never includes the raw source dataset or processed text metadata file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

DEFAULT_BASE = Path(r"D:\acss\ACSS-local-experiments\multilingual_tickets_v8")
DEFAULT_SPLITS = DEFAULT_BASE / "splits"
DEFAULT_DATASET_METADATA = (
    REPOSITORY_ROOT / "data" / "processed" / "multilingual_tickets_model_ready.csv"
)
DEFAULT_PROVENANCE = DEFAULT_BASE / "dataset_provenance.json"
DEFAULT_CH28 = DEFAULT_BASE / "model_improvement" / "experiment_comparison.json"
DEFAULT_CH28_ERRORS = DEFAULT_BASE / "model_improvement" / "error_analysis.json"
DEFAULT_OUTPUT = DEFAULT_BASE / "transformer_ch29"

SOURCE_FILES = (
    "ai_engine/classification/data.py",
    "ai_engine/classification/splitting.py",
    "ai_engine/classification/provenance.py",
    "ai_engine/classification/transformer.py",
    "ai_engine/classification/transformer_inference.py",
    "ai_engine/classification/pii/__init__.py",
    "ai_engine/classification/pii/anonymizer.py",
    "ai_engine/classification/pii/patterns.py",
    "mlops/evaluation/classification_metrics.py",
    "scripts/train_xlmr_classification.py",
    "scripts/evaluate_xlmr_checkpoint.py",
    "scripts/package_chapter29_colab.py",
    "requirements-transformers-colab.txt",
)


def _bundle_destination(output_dir: Path, bundle_name: str) -> Path:
    candidate_name = Path(bundle_name)
    if (
        candidate_name.name != bundle_name
        or candidate_name.suffix.casefold() != ".zip"
        or bundle_name in {".", ".."}
    ):
        raise ValueError("Bundle name must be a simple .zip filename")
    destination = output_dir / candidate_name
    if destination.exists():
        raise FileExistsError("Colab bundle already exists; refusing to overwrite it")
    temporary = destination.with_suffix(".tmp")
    if temporary.exists():
        raise FileExistsError(
            "A previous temporary bundle exists; inspect it before retrying"
        )
    return destination


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def _git_provenance() -> dict[str, object]:
    def git(*args: str) -> str | None:
        result = subprocess.run(
            ["git", *args],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    revision = git("rev-parse", "HEAD")
    state = git("status", "--porcelain")
    return {
        "code_version": revision or "unavailable",
        "code_state": "dirty"
        if state
        else "clean"
        if state is not None
        else "unavailable",
    }


def _chapter28_reference(path: Path, error_path: Path) -> dict[str, object]:
    comparison = json.loads(path.read_text(encoding="utf-8"))
    errors = json.loads(error_path.read_text(encoding="utf-8"))
    selected_name = comparison["selection"]["name"]
    selected = comparison["validation_experiments"][selected_name]
    test = comparison["test_final_selected_model"]
    return {
        "model_name": "Chapter 28 LinearSVC + word/character TF-IDF champion",
        "selected_configuration": selected_name,
        "validation_metrics": selected["validation_metrics"],
        "validation_per_class": selected["per_class"],
        "test_metrics": test["metrics"],
        "per_class": test["per_class"],
        "test_macro_f1": test["metrics"]["f1_macro"],
        "test_accuracy": test["metrics"]["accuracy"],
        "validation_language_metrics": errors["per_language_comparison"],
        "test_language_metrics": None,
        "test_language_limitation": "Chapter 28 did not persist per-language test metrics; no test re-evaluation is performed by the packaging step.",
    }


def create_bundle(
    *,
    split_dir: Path = DEFAULT_SPLITS,
    dataset_metadata_path: Path = DEFAULT_DATASET_METADATA,
    provenance_path: Path = DEFAULT_PROVENANCE,
    chapter28_path: Path = DEFAULT_CH28,
    chapter28_error_path: Path = DEFAULT_CH28_ERRORS,
    output_dir: Path = DEFAULT_OUTPUT,
    bundle_name: str = "chapter29_colab_bundle.zip",
) -> Path:
    from ai_engine.classification.data import load_generated_classification_splits

    split_dir = split_dir.expanduser().resolve()
    dataset_metadata_path = dataset_metadata_path.expanduser().resolve()
    provenance_path = provenance_path.expanduser().resolve()
    chapter28_path = chapter28_path.expanduser().resolve()
    chapter28_error_path = chapter28_error_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if REPOSITORY_ROOT == output_dir or REPOSITORY_ROOT in output_dir.parents:
        raise ValueError("Colab input bundle must be outside the Git checkout")
    if not output_dir.exists():
        output_dir.mkdir(parents=True)
    bundle_path = _bundle_destination(output_dir, bundle_name)

    splits = load_generated_classification_splits(split_dir)
    if (
        len(splits.train.texts),
        len(splits.validation.texts),
        len(splits.test.texts),
    ) != (2800, 600, 600):
        raise ValueError("Chapter 29 requires the existing 2800/600/600 split files")
    for name in ("train.csv", "validation.csv", "test.csv", "manifest.json"):
        if not (split_dir / name).is_file():
            raise FileNotFoundError("Strict split publication is incomplete")

    metadata = pd.read_csv(
        dataset_metadata_path,
        usecols=["ticket_id", "type", "language"],
        dtype="string",
        keep_default_na=False,
        encoding="utf-8",
    )
    if metadata["ticket_id"].eq("").any() or metadata["ticket_id"].duplicated().any():
        raise ValueError("Prepared language metadata IDs are empty or duplicated")
    if metadata["language"].eq("").any():
        raise ValueError("Prepared language metadata contains empty language codes")
    split_frames = {
        name: pd.read_csv(
            split_dir / f"{name}.csv",
            usecols=["ticket_id", "type"],
            dtype="string",
            keep_default_na=False,
            encoding="utf-8",
        )
        for name in ("train", "validation", "test")
    }
    split_index = pd.concat(split_frames.values(), ignore_index=True)
    if (
        split_index["ticket_id"].eq("").any()
        or split_index["ticket_id"].duplicated().any()
    ):
        raise ValueError("Split identifiers are empty or not unique across partitions")
    join = split_index.merge(
        metadata,
        on="ticket_id",
        how="left",
        suffixes=("_split", "_metadata"),
        validate="one_to_one",
        indicator=True,
    )
    if (
        len(join) != len(split_index)
        or not join["_merge"].eq("both").all()
        or not join["type_split"].eq(join["type_metadata"]).all()
    ):
        raise ValueError(
            "Language metadata failed exact full-coverage ID/label validation"
        )
    mapped = (
        join[["ticket_id", "type_split", "language"]]
        .rename(columns={"type_split": "type"})
        .set_index("ticket_id")
    )
    sidecar_parts = []
    for split_name, frame in split_frames.items():
        ids = frame["ticket_id"].tolist()
        aligned = mapped.loc[ids].reset_index(drop=True)
        sidecar_parts.append(
            pd.DataFrame(
                {
                    "split": split_name,
                    "row_index": range(len(frame)),
                    "type": aligned["type"].astype(str),
                    "language": aligned["language"].astype(str),
                }
            )
        )
    language_sidecar = pd.concat(sidecar_parts, ignore_index=True)

    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    comparison = _chapter28_reference(chapter28_path, chapter28_error_path)
    manifest_hash = _sha256(split_dir / "manifest.json")
    source_files = [REPOSITORY_ROOT / path for path in SOURCE_FILES]
    missing_sources = [
        str(path.relative_to(REPOSITORY_ROOT))
        for path in source_files
        if not path.is_file()
    ]
    if missing_sources:
        raise FileNotFoundError("Chapter 29 Colab source files are incomplete")
    code_digest = hashlib.sha256()
    for relative, absolute in zip(SOURCE_FILES, source_files, strict=True):
        code_digest.update(relative.encode("utf-8"))
        code_digest.update(b"\0")
        code_digest.update(absolute.read_bytes())
        code_digest.update(b"\0")
    git = _git_provenance()
    bundle_metadata = {
        "dataset_provenance": "project-owner-approved-internal-academic-experiment",
        "dataset_version": "kaggle-v8-derived-splits-v1",
        "source_sha256": provenance.get("source_sha256_actual"),
        "license_status": "UNKNOWN / UNVERIFIED",
        "redistribution_status": "NOT APPROVED pending license verification",
        "split_manifest_sha256": manifest_hash,
        "split_csv_sha256": {
            name: _sha256(split_dir / name)
            for name in ("train.csv", "validation.csv", "test.csv")
        },
        "split_sizes": {name: len(frame) for name, frame in split_frames.items()},
        "source_files_sha256": code_digest.hexdigest(),
        **git,
        "language_mapping_rows": len(language_sidecar),
        "privacy": "Bundle contains the approved derived split texts and an ID-free split/row-index/type/language sidecar; ID-to-language correspondence was verified before IDs were removed. It excludes the raw source CSV and processed text metadata file.",
    }
    temporary = bundle_path.with_suffix(".tmp")
    with zipfile.ZipFile(
        temporary, mode="x", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for name in ("train.csv", "validation.csv", "test.csv", "manifest.json"):
            archive.write(split_dir / name, f"input/splits/{name}")
        archive.writestr(
            "input/language_metadata.csv",
            language_sidecar.to_csv(index=False, lineterminator="\n"),
        )
        archive.writestr(
            "input/dataset_provenance.json",
            json.dumps(provenance, ensure_ascii=False, indent=2),
        )
        archive.writestr(
            "input/chapter28_reference.json",
            json.dumps(comparison, ensure_ascii=False, indent=2),
        )
        archive.writestr(
            "input/bundle_metadata.json",
            json.dumps(bundle_metadata, ensure_ascii=False, indent=2),
        )
        for relative, absolute in zip(SOURCE_FILES, source_files, strict=True):
            archive.write(absolute, f"source/{relative}")
    temporary.replace(bundle_path)
    print(f"Colab bundle created: {bundle_path}")
    print(f"Bundle SHA-256: {_sha256(bundle_path)}")
    print(
        f"Validated splits: train={len(splits.train.texts)}, validation={len(splits.validation.texts)}, test={len(splits.test.texts)}"
    )
    print(f"Validated language sidecar rows: {len(language_sidecar)}")
    print("No ticket text, IDs, or source paths were printed.")
    return bundle_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument(
        "--dataset-metadata", type=Path, default=DEFAULT_DATASET_METADATA
    )
    parser.add_argument("--provenance", type=Path, default=DEFAULT_PROVENANCE)
    parser.add_argument("--chapter28-results", type=Path, default=DEFAULT_CH28)
    parser.add_argument("--chapter28-errors", type=Path, default=DEFAULT_CH28_ERRORS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bundle-name", default="chapter29_colab_bundle.zip")
    args = parser.parse_args()
    create_bundle(
        split_dir=args.split_dir,
        dataset_metadata_path=args.dataset_metadata,
        provenance_path=args.provenance,
        chapter28_path=args.chapter28_results,
        chapter28_error_path=args.chapter28_errors,
        output_dir=args.output_dir,
        bundle_name=args.bundle_name,
    )


if __name__ == "__main__":
    main()
