"""Deterministic dataset fingerprints and safe runtime provenance metadata."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
import platform
from pathlib import Path, PurePosixPath
import subprocess

from ai_engine.classification.data import TextClassificationSplit


_FINGERPRINT_SCHEMA = "acss-classification-dataset-v1"
CODE_FINGERPRINT_SCOPE = "acss-classification-mlflow-v1"
MAX_CODE_FILE_BYTES = 2 * 1024 * 1024
_CODE_SUFFIXES = {
    ".cfg",
    ".ini",
    ".json",
    ".py",
    ".pyi",
    ".ps1",
    ".sh",
    ".sql",
    ".toml",
    ".xml",
    ".yaml",
    ".yml",
}
_ROOT_CONFIG_FILES = {
    ".gitignore",
    "mypy.ini",
    "pyproject.toml",
    "pytest.ini",
    "setup.cfg",
    "setup.py",
    "tox.ini",
}
_EXCLUDED_DIRECTORIES = {
    ".git",
    ".idea",
    ".mlflow",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    ".vscode",
    "__pycache__",
    "artifacts",
    "build",
    "cache",
    "checkpoints",
    "credentials",
    "data",
    "datasets",
    "dist",
    "node_modules",
    "outputs",
    "secrets",
    "venv",
}
_EXCLUDED_SUFFIXES = {
    ".bin",
    ".cer",
    ".crt",
    ".csv",
    ".db",
    ".gz",
    ".h5",
    ".joblib",
    ".key",
    ".onnx",
    ".parquet",
    ".pem",
    ".pickle",
    ".pkl",
    ".p12",
    ".pfx",
    ".pt",
    ".pth",
    ".safetensors",
    ".sqlite",
    ".sqlite3",
    ".tsv",
    ".xlsx",
    ".zip",
}
_RUNTIME_DISTRIBUTIONS = {
    "huggingface_hub": "huggingface-hub",
    "joblib": "joblib",
    "mlflow": "mlflow",
    "numpy": "numpy",
    "pandas": "pandas",
    "scikit_learn": "scikit-learn",
    "skops": "skops",
    "transformers": "transformers",
    "torch": "torch",
}


@dataclass(frozen=True)
class CodeProvenance:
    """Git identity and scoped working-tree fingerprint result."""

    code_version: str
    code_state: str
    working_tree_fingerprint: str | None
    fingerprint_complete: bool
    fingerprint_scope: str
    untracked_source_files_included: int | None
    fingerprint_status: str


class _FingerprintUnavailable(Exception):
    def __init__(self, status: str):
        self.status = status


def _git_output(repository_root: Path, *arguments: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repository_root), *arguments],
        check=True,
        capture_output=True,
        timeout=15,
    ).stdout


def _in_code_scope(path_bytes: bytes) -> bool:
    try:
        relative_path = os.fsdecode(path_bytes)
    except (UnicodeError, ValueError):
        return False
    path = PurePosixPath(relative_path)
    parts = tuple(part.casefold() for part in path.parts)
    if not parts or path.is_absolute() or ".." in path.parts:
        return False
    if any(part in _EXCLUDED_DIRECTORIES for part in parts):
        return False
    filename = parts[-1]
    if (
        filename.startswith(".env")
        or "secret" in filename
        or "credential" in filename
        or filename in {"id_rsa", "id_ed25519", "authorized_keys"}
    ):
        return False
    if path.suffix.casefold() in _EXCLUDED_SUFFIXES:
        return False
    if filename.startswith("requirements") and path.suffix.casefold() == ".txt":
        return True
    if len(parts) == 1 and filename in _ROOT_CONFIG_FILES:
        return True
    if filename == ".gitignore" and parts[0] in {
        "ai_engine",
        "mlops",
        "scripts",
    }:
        return True

    relative_path = path.as_posix().casefold()
    relevant_module = relative_path.startswith(
        ("ai_engine/classification/", "mlops/mlflow/")
    )
    relevant_evaluation = relative_path == "mlops/evaluation/classification_metrics.py"
    relevant_script = parts[0] == "scripts" and (
        "classification" in filename or "classifier" in filename
    )
    if parts[0] == "scripts" and filename == "01_data_preparation.py":
        relevant_script = True
    return (
        path.suffix.casefold() in _CODE_SUFFIXES
        and (relevant_module or relevant_evaluation or relevant_script)
    )


def _hash_code_file(repository_root: Path, path_bytes: bytes, *, tracked: bool) -> bytes:
    relative_path = os.fsdecode(path_bytes)
    path = repository_root.joinpath(*PurePosixPath(relative_path).parts)
    root = repository_root.resolve()
    try:
        if not path.parent.resolve().is_relative_to(root):
            raise _FingerprintUnavailable("path_outside_repository")
        if path.is_symlink():
            payload = os.fsencode(os.readlink(path))
            if len(payload) > MAX_CODE_FILE_BYTES:
                raise _FingerprintUnavailable("file_too_large")
            kind = b"L"
        elif not path.exists() and tracked:
            payload = b""
            kind = b"D"
        else:
            if not path.is_file():
                raise _FingerprintUnavailable("file_read_error")
            if path.stat().st_size > MAX_CODE_FILE_BYTES:
                raise _FingerprintUnavailable("file_too_large")
            file_digest = hashlib.sha256()
            size = 0
            with path.open("rb") as source:
                while chunk := source.read(64 * 1024):
                    size += len(chunk)
                    if size > MAX_CODE_FILE_BYTES:
                        raise _FingerprintUnavailable("file_too_large")
                    file_digest.update(chunk)
            payload = size.to_bytes(8, "big") + file_digest.digest()
            kind = b"F"
    except _FingerprintUnavailable:
        raise
    except (OSError, RuntimeError, UnicodeError, ValueError):
        raise _FingerprintUnavailable("file_read_error") from None

    entry = hashlib.sha256()
    entry.update(kind)
    entry.update(b"T" if tracked else b"U")
    entry.update(len(path_bytes).to_bytes(8, "big"))
    entry.update(path_bytes)
    entry.update(len(payload).to_bytes(8, "big"))
    entry.update(payload)
    return entry.digest()


def collect_code_provenance(repository_root: str | Path) -> CodeProvenance:
    """Fingerprint scoped Git source/config files without storing their contents.

    Tracked files are hashed from the working tree, so staged and unstaged edits
    used by the running process are covered. Non-ignored untracked source/config
    files are included. Git-ignored files, notebooks, datasets, environments,
    caches, model artifacts, credentials/config secrets such as ``.env``, and
    files larger than the per-file limit are excluded. An unreadable or oversized
    in-scope file makes the fingerprint unavailable; this never fails training.
    """
    requested_root = Path(repository_root).expanduser().resolve()
    unavailable = CodeProvenance(
        code_version="unavailable",
        code_state="working-tree-state-unavailable",
        working_tree_fingerprint=None,
        fingerprint_complete=False,
        fingerprint_scope=CODE_FINGERPRINT_SCOPE,
        untracked_source_files_included=None,
        fingerprint_status="git_unavailable",
    )
    try:
        root_bytes = _git_output(requested_root, "rev-parse", "--show-toplevel")
        root = Path(os.fsdecode(root_bytes.rstrip(b"\r\n"))).resolve()
        revision = _git_output(root, "rev-parse", "HEAD").decode(
            "ascii"
        ).strip()
        status = _git_output(
            root, "status", "--porcelain=v1", "--untracked-files=all"
        )
        tracked_paths = _git_output(root, "ls-files", "-z", "--cached").split(b"\0")
        untracked_paths = _git_output(
            root, "ls-files", "-z", "--others", "--exclude-standard"
        ).split(b"\0")
        if not revision:
            return unavailable
    except (OSError, subprocess.SubprocessError, UnicodeError, ValueError):
        return unavailable

    code_state = "working-tree-modified" if status else "clean"
    entries: dict[bytes, bool] = {
        path: True
        for path in tracked_paths
        if path and _in_code_scope(path)
    }
    for path in untracked_paths:
        if path and _in_code_scope(path) and path not in entries:
            entries[path] = False
    untracked_count = sum(not tracked for tracked in entries.values())

    fingerprint = hashlib.sha256()
    fingerprint.update(b"ACSS-WORKING-TREE-FINGERPRINT-v1\0")
    try:
        for path_bytes in sorted(entries):
            fingerprint.update(
                _hash_code_file(root, path_bytes, tracked=entries[path_bytes])
            )
    except _FingerprintUnavailable as exc:
        return CodeProvenance(
            code_version=f"git:{revision}" + ("+dirty" if status else ""),
            code_state=code_state,
            working_tree_fingerprint=None,
            fingerprint_complete=False,
            fingerprint_scope=CODE_FINGERPRINT_SCOPE,
            untracked_source_files_included=untracked_count,
            fingerprint_status=exc.status,
        )

    return CodeProvenance(
        code_version=f"git:{revision}" + ("+dirty" if status else ""),
        code_state=code_state,
        working_tree_fingerprint=f"sha256:{fingerprint.hexdigest()}",
        fingerprint_complete=True,
        fingerprint_scope=CODE_FINGERPRINT_SCOPE,
        untracked_source_files_included=untracked_count,
        fingerprint_status="complete",
    )


def classification_dataset_fingerprint(
    splits: Mapping[str, TextClassificationSplit],
    *,
    dataset_provenance: str,
    dataset_version: str,
) -> str:
    """Hash exact split content without returning or persisting source text.

    Split names are canonicalized by sorting. Example order within each split is
    significant. Text is hashed exactly as supplied (no Unicode normalization),
    and both labels and dataset provenance/version contribute to the digest.
    Empty split collections, partitions, and malformed examples are rejected.
    """
    if not isinstance(splits, Mapping) or not splits:
        raise ValueError("splits must contain at least one named partition")
    if any(not isinstance(name, str) or not name.strip() for name in splits):
        raise ValueError("split names must be non-empty strings")
    for name, value in (
        ("dataset_provenance", dataset_provenance),
        ("dataset_version", dataset_version),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")

    canonical_splits: list[dict[str, object]] = []
    for split_name in sorted(splits):
        split = splits[split_name]
        if not isinstance(split, TextClassificationSplit):
            raise TypeError("each split must be a TextClassificationSplit")
        if len(split.texts) != len(split.labels):
            raise ValueError(f"split {split_name!r} has mismatched text and label counts")
        if not split.texts:
            raise ValueError(f"split {split_name!r} must not be empty")
        if any(not isinstance(text, str) or not text.strip() for text in split.texts):
            raise ValueError(f"split {split_name!r} contains an invalid text value")
        if any(not isinstance(label, str) or not label.strip() for label in split.labels):
            raise ValueError(f"split {split_name!r} contains an invalid label value")
        canonical_splits.append(
            {
                "name": split_name,
                "examples": [
                    [text, label] for text, label in zip(split.texts, split.labels)
                ],
            }
        )

    payload = {
        "schema": _FINGERPRINT_SCHEMA,
        "dataset_provenance": dataset_provenance,
        "dataset_version": dataset_version,
        "splits": canonical_splits,
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _package_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def collect_runtime_metadata() -> dict[str, object]:
    """Return a small, serializable environment summary without reading env vars."""
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "operating_system": {
            "system": platform.system(),
            "release": platform.release(),
        },
        "acss_distribution_version": _package_version("acss"),
        "package_versions": {
            key: _package_version(distribution)
            for key, distribution in _RUNTIME_DISTRIBUTIONS.items()
        },
    }
