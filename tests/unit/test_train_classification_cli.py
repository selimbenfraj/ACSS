"""CLI contract tests that stop before model fitting or artifact creation."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _run_cli(data_dir: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "scripts/train_classification.py",
            "--data-dir",
            str(data_dir),
            *arguments,
        ],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_training_cli_requires_explicit_dataset_format(tmp_path):
    result = _run_cli(tmp_path)
    assert result.returncode == 2
    assert "--data-format" in result.stderr
    assert "required" in result.stderr.lower()


def test_training_cli_explicit_legacy_selection_uses_legacy_loader(tmp_path):
    result = _run_cli(tmp_path, "--data-format", "legacy")
    assert result.returncode != 0
    assert "train split file not found" in result.stderr
    assert "manifest" not in result.stderr.lower()


def test_training_cli_generated_selection_requires_manifest_before_training(tmp_path):
    result = _run_cli(tmp_path, "--data-format", "generated")
    assert result.returncode != 0
    assert "generated split manifest is missing or invalid" in result.stderr
    assert "Model artifact" not in result.stdout
