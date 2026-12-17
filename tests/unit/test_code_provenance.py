from pathlib import Path
import subprocess

import pytest

import ai_engine.classification.provenance as provenance


def _git(repository: Path, *arguments: str) -> None:
    subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=True,
        capture_output=True,
        timeout=15,
    )


def _repository(tmp_path: Path) -> Path:
    repository = tmp_path / "repo"
    repository.mkdir()
    _git(repository, "init", "--quiet")
    _git(repository, "config", "user.name", "ACSS provenance tests")
    _git(repository, "config", "user.email", "provenance-tests@example.invalid")
    source = repository / "ai_engine" / "classification"
    source.mkdir(parents=True)
    (source / "pipeline.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repository / "requirements-mlops.txt").write_text(
        "scikit-learn==1.0\n", encoding="utf-8"
    )
    (repository / "docs").mkdir()
    (repository / "docs" / "architecture.md").write_text(
        "irrelevant documentation changed\n", encoding="utf-8"
    )
    (repository / ".gitignore").write_text(
        ".venv/\n__pycache__/\ndata/\n*.ignored-secret\n", encoding="utf-8"
    )
    (repository / ".env.example").write_text(
        "EXAMPLE_ONLY=placeholder\n", encoding="utf-8"
    )
    _git(repository, "add", "--all")
    _git(repository, "commit", "--quiet", "-m", "test fixture")
    return repository


def test_clean_working_tree_fingerprint_is_deterministic(tmp_path):
    repository = _repository(tmp_path)

    first = provenance.collect_code_provenance(repository)
    second = provenance.collect_code_provenance(repository)

    assert first == second
    assert first.code_state == "clean"
    assert first.code_version.startswith("git:")
    assert first.working_tree_fingerprint.startswith("sha256:")
    assert first.fingerprint_complete is True
    assert first.fingerprint_scope == provenance.CODE_FINGERPRINT_SCOPE
    assert first.untracked_source_files_included == 0
    assert first.fingerprint_status == "complete"


@pytest.mark.parametrize("staged", [False, True])
def test_modified_tracked_file_changes_fingerprint_in_staged_and_unstaged_states(
    tmp_path, staged
):
    repository = _repository(tmp_path)
    baseline = provenance.collect_code_provenance(repository)
    source = repository / "ai_engine" / "classification" / "pipeline.py"
    source.write_text("VALUE = 2\n", encoding="utf-8")
    if staged:
        _git(repository, "add", str(source.relative_to(repository)))

    changed = provenance.collect_code_provenance(repository)

    assert changed.code_state == "working-tree-modified"
    assert changed.working_tree_fingerprint != baseline.working_tree_fingerprint
    assert changed.fingerprint_complete is True


def test_relevant_nonignored_untracked_source_is_included(tmp_path):
    repository = _repository(tmp_path)
    baseline = provenance.collect_code_provenance(repository)
    untracked = repository / "ai_engine" / "classification" / "new source é.py"
    untracked.write_text("NEW_SOURCE = True\n", encoding="utf-8")

    changed = provenance.collect_code_provenance(repository)

    assert changed.code_state == "working-tree-modified"
    assert changed.working_tree_fingerprint != baseline.working_tree_fingerprint
    assert changed.untracked_source_files_included == 1
    assert changed.fingerprint_complete is True


def test_binary_source_bytes_are_hashed_without_text_decoding(tmp_path):
    repository = _repository(tmp_path)
    baseline = provenance.collect_code_provenance(repository)
    binary_source = repository / "ai_engine" / "classification" / "generated.py"
    binary_source.write_bytes(b"\xff\x00\xfe\x80")

    result = provenance.collect_code_provenance(repository)

    assert result.fingerprint_complete is True
    assert result.fingerprint_status == "complete"
    assert result.working_tree_fingerprint != baseline.working_tree_fingerprint


def test_ignored_irrelevant_and_sensitive_files_do_not_change_fingerprint(tmp_path):
    repository = _repository(tmp_path)
    baseline = provenance.collect_code_provenance(repository)
    (repository / ".env").write_text(
        "LOCAL_TEST_SECRET=do-not-fingerprint-this-value\n", encoding="utf-8"
    )
    (repository / ".env.example").write_text(
        "LOCAL_TEST_SECRET=also-excluded\n", encoding="utf-8"
    )
    (repository / "mlops" / "mlflow").mkdir(parents=True)
    (repository / "mlops" / "mlflow" / "credentials.yaml").write_text(
        "TOKEN=synthetic-secret-marker\n", encoding="utf-8"
    )
    (repository / "scratch.md").write_text("unrelated note\n", encoding="utf-8")
    (repository / "scripts").mkdir()
    (repository / "scripts" / "seed_database.py").write_text(
        "unrelated database helper\n", encoding="utf-8"
    )
    (repository / "local.ignored-secret").write_text("ignored\n", encoding="utf-8")
    (repository / ".venv" / "Lib").mkdir(parents=True)
    (repository / ".venv" / "Lib" / "generated.py").write_text(
        "GENERATED = True\n", encoding="utf-8"
    )
    (repository / "data" / "splits").mkdir(parents=True)
    (repository / "data" / "splits" / "train.csv").write_text(
        "synthetic-only\n", encoding="utf-8"
    )

    changed = provenance.collect_code_provenance(repository)

    assert changed.working_tree_fingerprint == baseline.working_tree_fingerprint
    assert changed.untracked_source_files_included == 0
    assert "do-not-fingerprint-this-value" not in repr(changed)
    assert "synthetic-secret-marker" not in repr(changed)
    assert changed.code_state == "working-tree-modified"


def test_oversized_source_returns_unavailable_incomplete_fingerprint(
    tmp_path, monkeypatch
):
    repository = _repository(tmp_path)
    monkeypatch.setattr(provenance, "MAX_CODE_FILE_BYTES", 32)
    large_file = repository / "ai_engine" / "classification" / "large.py"
    large_file.write_bytes(b"x" * 33)

    result = provenance.collect_code_provenance(repository)

    assert result.working_tree_fingerprint is None
    assert result.fingerprint_complete is False
    assert result.fingerprint_status == "file_too_large"
    assert result.code_state == "working-tree-modified"


def test_missing_git_and_non_repository_fail_gracefully(tmp_path, monkeypatch):
    outside_repository = tmp_path / "not-a-repository"
    outside_repository.mkdir()
    unavailable = provenance.collect_code_provenance(outside_repository)
    assert unavailable.code_version == "unavailable"
    assert unavailable.code_state == "working-tree-state-unavailable"
    assert unavailable.working_tree_fingerprint is None
    assert unavailable.fingerprint_complete is False
    assert unavailable.fingerprint_status == "git_unavailable"

    monkeypatch.setattr(
        provenance,
        "_git_output",
        lambda *_args: (_ for _ in ()).throw(FileNotFoundError("git unavailable")),
    )
    first = provenance.collect_code_provenance(outside_repository)
    second = provenance.collect_code_provenance(outside_repository)
    assert first == second == unavailable
