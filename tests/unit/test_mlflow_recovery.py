"""Focused read-only tests for model recovery and artifact trust checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mlops.mlflow.recovery import (
    RecoveryInspectionError,
    SkopsArtifactError,
    compare_candidates,
    discover_experiments,
    extract_run_metadata,
    inspect_registry,
    inspect_sqlite_store_readonly,
    inventory_run_artifacts,
    load_trusted_skops,
    validate_prediction_contract,
    verify_file_hash,
    write_json_report,
)


def _run() -> SimpleNamespace:
    return SimpleNamespace(
        info=SimpleNamespace(
            run_id="run-1",
            experiment_id="1",
            start_time=100,
            end_time=200,
            status="FINISHED",
            artifact_uri="mlflow-artifacts:/1/run-1/artifacts",
        ),
        data=SimpleNamespace(
            params={
                "estimator": "LinearSVC",
                "ticket_text": "synthetic content must not be emitted",
                "api_token": "must-not-be-emitted",
            },
            metrics={"f1_macro": 0.7, "invalid_metric": float("nan")},
            tags={"acss.dataset.version": "synthetic-v1", "mlflow.user": "private"},
        ),
    )


def test_discover_experiments_returns_counts_without_mutating_client() -> None:
    client = Mock()
    client.search_experiments.return_value = [
        SimpleNamespace(experiment_id="2", name="z-exp", lifecycle_stage="active"),
        SimpleNamespace(experiment_id="1", name="a-exp", lifecycle_stage="active"),
    ]
    client.search_runs.side_effect = [[SimpleNamespace()], []]

    result = discover_experiments(client)

    assert [item["name"] for item in result] == ["a-exp", "z-exp"]
    assert [item["run_count"] for item in result] == [0, 1]
    client.create_experiment.assert_not_called()
    client.create_run.assert_not_called()


def test_extract_run_metadata_filters_sensitive_fields_and_nonfinite_metrics() -> None:
    client = Mock()
    client.get_run.return_value = _run()
    client.get_experiment.return_value = SimpleNamespace(name="classification")

    result = extract_run_metadata(client, "run-1")

    assert result["metrics"] == {"f1_macro": 0.7}
    assert result["invalid_metric_names"] == ["invalid_metric"]
    assert result["params"] == {"estimator": "LinearSVC"}
    assert result["tags"] == {"acss.dataset.version": "synthetic-v1"}
    assert "must-not-be-emitted" not in repr(result)
    assert "private" not in repr(result)


def test_inventory_run_artifacts_hashes_downloaded_files(tmp_path: Path) -> None:
    artifact = b"safe synthetic metadata"
    client = Mock()
    client.list_artifacts.side_effect = [
        [SimpleNamespace(path="report.json", is_dir=False, file_size=len(artifact))]
    ]

    def download(_run_id: str, _path: str, dst_path: str) -> str:
        target = Path(dst_path) / "report.json"
        target.write_bytes(artifact)
        return str(target)

    client.download_artifacts.side_effect = download

    inventory = inventory_run_artifacts(client, "run-1")

    assert inventory[0]["available"] is True
    assert inventory[0]["size_bytes"] == len(artifact)
    assert inventory[0]["sha256"] == hashlib.sha256(artifact).hexdigest()


def test_missing_artifact_is_reported_without_failing_other_inspection() -> None:
    client = Mock()
    client.list_artifacts.side_effect = [
        [SimpleNamespace(path="model.skops", is_dir=False, file_size=12)]
    ]
    client.download_artifacts.side_effect = FileNotFoundError

    inventory = inventory_run_artifacts(client, "run-1")

    assert inventory == [
        {
            "path": "model.skops",
            "available": False,
            "size_bytes": 12,
            "sha256": None,
            "error_type": "FileNotFoundError",
            "serialization_format": None,
            "python_version": None,
            "sklearn_version": None,
            "signature_available": None,
            "signature_input_fields": (),
            "input_example_available": False,
        }
    ]


def test_verify_file_hash_handles_missing_and_mismatched_files(tmp_path: Path) -> None:
    path = tmp_path / "artifact.skops"
    assert verify_file_hash(path)["available"] is False
    path.write_bytes(b"synthetic")

    result = verify_file_hash(path, "0" * 64)

    assert result["available"] is True
    assert result["hash_matches"] is False


def test_trusted_skops_loader_requires_exact_type_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import skops.io as sio

    path = tmp_path / "trusted.skops"
    path.write_bytes(b"synthetic skops bytes")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = ["approved.Type"]
    loaded = object()
    monkeypatch.setattr(sio, "get_untrusted_types", lambda **_kwargs: expected)
    loader = Mock(return_value=loaded)
    monkeypatch.setattr(sio, "load", loader)

    model, metadata = load_trusted_skops(
        path,
        expected_sha256=digest,
        expected_untrusted_types=expected,
    )

    assert model is loaded
    assert metadata["trusted_type_policy_match"] is True
    loader.assert_called_once_with(file=str(path), trusted=expected)

    monkeypatch.setattr(sio, "get_untrusted_types", lambda **_kwargs: ["unknown.Type"])
    loader.reset_mock()
    with pytest.raises(SkopsArtifactError, match="trust policy mismatch"):
        load_trusted_skops(
            path,
            expected_sha256=digest,
            expected_untrusted_types=expected,
        )
    loader.assert_not_called()


def test_trusted_skops_loader_rejects_hash_mismatch_before_deserialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import skops.io as sio

    path = tmp_path / "artifact.skops"
    path.write_bytes(b"not the expected artifact")
    loader = Mock()
    monkeypatch.setattr(sio, "load", loader)

    with pytest.raises(SkopsArtifactError, match="SHA-256"):
        load_trusted_skops(
            path,
            expected_sha256="0" * 64,
            expected_untrusted_types=[],
        )
    loader.assert_not_called()


def test_trusted_skops_loader_reports_load_failure_without_artifact_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import skops.io as sio

    path = tmp_path / "trusted.skops"
    path.write_bytes(b"synthetic skops bytes")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(sio, "get_untrusted_types", lambda **_kwargs: ["approved.Type"])

    def fail_load(**_kwargs: object) -> None:
        raise ValueError("synthetic private artifact detail")

    monkeypatch.setattr(sio, "load", fail_load)
    with pytest.raises(SkopsArtifactError, match="ValueError") as error:
        load_trusted_skops(
            path,
            expected_sha256=digest,
            expected_untrusted_types=["approved.Type"],
        )

    assert "synthetic private artifact detail" not in str(error.value)


def test_registry_inspection_reports_versions_and_aliases_without_mutation() -> None:
    version = SimpleNamespace(
        version="3",
        status="READY",
        run_id="synthetic-run",
        source="file:///synthetic/model",
        aliases=["candidate"],
        signature=None,
    )
    client = Mock()
    client.search_registered_models.return_value = [SimpleNamespace(name="synthetic-model")]
    client.search_model_versions.return_value = [version]

    result = inspect_registry(client)

    assert result == {
        "models": [
            {
                "name": "synthetic-model",
                "versions": [
                    {
                        "version": "3",
                        "status": "READY",
                        "run_id": "synthetic-run",
                        "source": "file:///synthetic/model",
                        "aliases": ["candidate"],
                        "signature_available": False,
                    }
                ],
            }
        ],
        "read_only": True,
    }
    client.register_model.assert_not_called()
    client.set_registered_model_alias.assert_not_called()
    client.delete_registered_model_alias.assert_not_called()


class _DeterministicClassifier:
    classes_ = ("Change", "Incident")

    def predict(self, inputs: list[str]) -> list[str]:
        return ["Incident" for _ in inputs]

    def predict_proba(self, inputs: list[str]) -> list[list[float]]:
        return [[0.25, 0.75] for _ in inputs]


def test_prediction_contract_checks_shape_probabilities_and_repeatability() -> None:
    result = validate_prediction_contract(
        _DeterministicClassifier(),
        ["synthetic incident", "synthetic outage"],
        expected_labels=("Change", "Incident"),
        require_probabilities=True,
    )

    assert result == {
        "valid": True,
        "input_count": 2,
        "predictions_deterministic": True,
        "class_order": ["Change", "Incident"],
        "probabilities_available": True,
        "probabilities_validated": True,
    }


def test_prediction_contract_rejects_label_order_mismatch() -> None:
    classifier = _DeterministicClassifier()

    with pytest.raises(RecoveryInspectionError, match="class order"):
        validate_prediction_contract(
            classifier,
            ["synthetic incident"],
            expected_labels=("Incident", "Change"),
        )


def test_sqlite_store_is_opened_read_only_and_extracts_records(tmp_path: Path) -> None:
    database = tmp_path / "tracking.db"
    connection = sqlite3.connect(database)
    connection.executescript(
        """
        CREATE TABLE experiments (experiment_id INTEGER, name TEXT);
        CREATE TABLE runs (
            run_uuid TEXT, name TEXT, status TEXT, start_time INTEGER,
            end_time INTEGER, artifact_uri TEXT, experiment_id INTEGER
        );
        CREATE TABLE params (key TEXT, value TEXT, run_uuid TEXT);
        CREATE TABLE metrics (key TEXT, value REAL, run_uuid TEXT);
        CREATE TABLE tags (key TEXT, value TEXT, run_uuid TEXT);
        INSERT INTO experiments VALUES (1, 'synthetic');
        INSERT INTO runs VALUES ('r1', 'synthetic-run', 'FINISHED', 1, 2, 'file:///tmp/artifacts', 1);
        INSERT INTO params VALUES ('estimator', 'LinearSVC', 'r1');
        INSERT INTO metrics VALUES ('f1_macro', 0.75, 'r1');
        INSERT INTO tags VALUES ('acss.dataset.provenance', 'synthetic', 'r1');
        """
    )
    connection.commit()
    connection.close()
    before = hashlib.sha256(database.read_bytes()).hexdigest()

    result = inspect_sqlite_store_readonly(database, run_ids=("r1",))

    after = hashlib.sha256(database.read_bytes()).hexdigest()
    assert result["read_only"] is True
    assert result["runs"][0]["metrics"] == {"f1_macro": 0.75}
    assert before == after


def test_registry_inspection_never_registers_or_promotes() -> None:
    client = Mock()
    client.search_registered_models.return_value = []

    result = inspect_registry(client)

    assert result == {"models": [], "read_only": True}
    client.register_model.assert_not_called()
    client.set_registered_model_alias.assert_not_called()
    client.transition_model_version_stage.assert_not_called()


def test_candidate_comparison_preserves_missing_metrics_instead_of_zero() -> None:
    result = compare_candidates(
        [
            {"candidate": "candidate-a", "test_metrics": {"f1_macro": 0.6}},
            {"candidate": "candidate-c", "test_metrics": None},
        ]
    )

    assert result[0]["test_metrics"] == {"f1_macro": 0.6}
    assert result[1]["test_metrics"] is None


def test_report_writer_refuses_to_overwrite_existing_reports(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    write_json_report(path, {"safe": True})
    original = path.read_bytes()

    with pytest.raises(FileExistsError):
        write_json_report(path, {"safe": False})

    assert path.read_bytes() == original


def test_report_writer_allows_explicit_refresh(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    write_json_report(path, {"version": 1})

    write_json_report(path, {"version": 2}, overwrite=True)

    assert json.loads(path.read_text(encoding="utf-8")) == {"version": 2}
