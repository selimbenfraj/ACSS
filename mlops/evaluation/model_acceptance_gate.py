"""Reproducible, fail-closed model acceptance gate for Chapter 45.

This module evaluates *evidence* only. It never trains a model, never reads or
re-evaluates a test split, and never registers, promotes, deploys, or serves a
candidate. It also supplies no business thresholds: every approval is opt-in.

A verdict is one of ``ACCEPTED``, ``REJECTED``, ``BLOCKED`` or ``NEEDS_REVIEW``.
Missing mandatory evidence yields ``BLOCKED`` (or ``NEEDS_REVIEW`` when the gap
needs human judgement); a violated check yields ``REJECTED``. A candidate is
``ACCEPTED`` only when every mandatory check passes and an authorized caller
has supplied the business approvals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any, Mapping, Sequence

from mlops.evaluation.acceptance import (
    REQUIRED_CLASSIFICATION_METRICS,
    FinalEvaluationEvidence,
)
from mlops.evaluation.model_acceptance import (
    BusinessAcceptanceCriteria,
    evaluate_model_acceptance,
)
from mlops.mlflow.recovery import sha256_file


class AcceptanceStatus(str, Enum):
    """Explicit, machine-readable acceptance verdicts."""

    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    BLOCKED = "BLOCKED"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class FindingSeverity(str, Enum):
    """Why a finding was raised, independent of the final verdict."""

    REJECTION = "REJECTION"
    BLOCKER = "BLOCKER"
    REVIEW = "REVIEW"
    INFO = "INFO"


_STATUS_FOR_SEVERITY = {
    FindingSeverity.REJECTION: AcceptanceStatus.REJECTED,
    FindingSeverity.BLOCKER: AcceptanceStatus.BLOCKED,
    FindingSeverity.REVIEW: AcceptanceStatus.NEEDS_REVIEW,
}

# Reasons produced by the business layer that describe *absent* evidence rather
# than an explicitly failed check. These cannot produce a positive verdict.
_MISSING_REASON_MARKERS = (
    "not approved",
    "not explicitly identified",
    "not supplied",
)


@dataclass(frozen=True)
class Finding:
    """One check result. ``code`` is stable and safe to aggregate."""

    category: str
    code: str
    severity: FindingSeverity
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "category": self.category,
            "code": self.code,
            "severity": self.severity.value,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ArtifactEvidence:
    """Integrity and trust facts about a serialized candidate artifact."""

    available: bool
    serialization_format: str
    expected_sha256: str | None = None
    observed_sha256: str | None = None
    signature_present: bool = False
    input_example_present: bool = False
    trusted_format: bool | None = None
    path: str | None = None


@dataclass(frozen=True)
class DependencyEvidence:
    """Runtime versions recorded for the artifact, not the current host."""

    versions: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PreprocessingEvidence:
    """Declared preprocessing contract and its verification state."""

    contract: str | None = None
    steps: tuple[str, ...] = ()
    verified_from_artifact: bool = False


@dataclass(frozen=True)
class OperationalEvidence:
    """Measured or documented operational facts; no thresholds are inferred."""

    load_time_seconds: float | None = None
    inference_latency_ms: float | None = None
    memory_mb: float | None = None
    deterministic_inference: bool | None = None
    error_behavior_documented: bool = False
    api_compatible: bool | None = None
    monitoring_compatible: bool | None = None


@dataclass(frozen=True)
class EvaluationDetail:
    """Additional quality evidence that complements the aggregate metrics."""

    per_class_metrics: Mapping[str, Mapping[str, float]] | None = None
    confusion_matrix: tuple[tuple[int, ...], ...] | None = None
    calibration_metrics: Mapping[str, float] | None = None
    probabilities_available: bool = False
    mlflow_verified: bool = True
    documented_only_metrics: tuple[str, ...] = ()
    source: str = ""


@dataclass(frozen=True)
class CandidateMetadata:
    """Evidence assembled for one candidate. All fields are supplied by callers."""

    candidate_id: str
    architecture: str
    task: str
    preprocessing: PreprocessingEvidence
    artifact: ArtifactEvidence
    dependencies: DependencyEvidence = field(default_factory=DependencyEvidence)
    operational: OperationalEvidence = field(default_factory=OperationalEvidence)
    evaluation_detail: EvaluationDetail = field(default_factory=EvaluationDetail)
    training_configuration: Mapping[str, str] = field(default_factory=dict)
    validation_metrics: Mapping[str, float] = field(default_factory=dict)
    test_metrics: Mapping[str, float] = field(default_factory=dict)
    limitations: tuple[str, ...] = ()
    final_evaluation: FinalEvaluationEvidence | None = None
    comparability_key: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class GatePolicy:
    """External requirements supplied by the gate operator.

    No thresholds, contracts, or version pins are invented here. When a policy
    field is left unset the corresponding compatibility check is recorded as
    ``INFO``: it was not checked, not passed.
    """

    trusted_artifact_formats: tuple[str, ...] = ("skops",)
    expected_preprocessing_contract: str | None = None
    expected_dependency_versions: Mapping[str, str] = field(default_factory=dict)
    require_signature: bool = True
    reference_comparability_key: Mapping[str, str] | None = None
    verify_artifact_files: bool = False

    def validate(self) -> None:
        if not self.trusted_artifact_formats:
            raise ValueError("At least one trusted artifact format is required")
        for name, version in self.expected_dependency_versions.items():
            if (
                not isinstance(name, str)
                or not name.strip()
                or not str(version).strip()
            ):
                raise ValueError("Expected dependency versions must be non-empty")


@dataclass(frozen=True)
class AcceptanceReport:
    """Structured decision for one candidate."""

    candidate_id: str
    status: AcceptanceStatus
    findings: tuple[Finding, ...]
    business_accepted: bool | None = None
    business_reasons: tuple[str, ...] = ()
    missing_evidence: tuple[str, ...] = ()
    comparability_key: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "status": self.status.value,
            "findings": [finding.to_dict() for finding in self.findings],
            "business_accepted": self.business_accepted,
            "business_reasons": list(self.business_reasons),
            "missing_evidence": list(self.missing_evidence),
            "comparability_key": dict(self.comparability_key),
        }


@dataclass(frozen=True)
class ExcludedCandidate:
    """A candidate that cannot be compared against the reference evidence."""

    candidate_id: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"candidate_id": self.candidate_id, "reasons": list(self.reasons)}


@dataclass(frozen=True)
class ComparisonReport:
    """Comparability grouping; it deliberately declares no winner."""

    comparable_ids: tuple[str, ...]
    excluded: tuple[ExcludedCandidate, ...]
    reference_key: Mapping[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparable_ids": list(self.comparable_ids),
            "excluded": [item.to_dict() for item in self.excluded],
            "reference_key": dict(self.reference_key) if self.reference_key else None,
            "winner_declared": False,
        }


@dataclass(frozen=True)
class AcceptanceReportCollection:
    """Reports for a set of candidates plus their comparison grouping."""

    reports: tuple[AcceptanceReport, ...]
    comparison: ComparisonReport

    def to_dict(self) -> dict[str, Any]:
        counts = {
            status.value: sum(1 for report in self.reports if report.status is status)
            for status in AcceptanceStatus
        }
        return {
            "reports": [report.to_dict() for report in self.reports],
            "comparison": self.comparison.to_dict(),
            "summary": counts,
            "promotion_performed": False,
        }


def _finding(category: str, code: str, severity: FindingSeverity, detail: str) -> Finding:
    return Finding(category=category, code=code, severity=severity, detail=detail)


def _normalized_hash(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().casefold()
    return normalized or None


def _valid_unit_value(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, Real)
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    )


def _same_key(left: Mapping[str, str], right: Mapping[str, str]) -> bool:
    if set(left) != set(right):
        return False
    return all(
        str(left[name]).strip().casefold() == str(right[name]).strip().casefold()
        for name in left
    )


def verify_artifact_hash(path: str | Path, expected_sha256: str) -> bool:
    """Compare a file's SHA-256 with an explicitly supplied expected digest.

    Missing files and malformed expected digests return ``False``; the caller
    decides whether that is BLOCKED or REJECTED. The file is only read.
    """
    expected = _normalized_hash(expected_sha256)
    if expected is None or len(expected) != 64:
        return False
    try:
        observed = sha256_file(path)
    except OSError:
        return False
    return observed.casefold() == expected


def evaluate_candidate(
    candidate: CandidateMetadata,
    policy: GatePolicy,
    criteria: BusinessAcceptanceCriteria,
) -> AcceptanceReport:
    """Evaluate one candidate's evidence. Never mutates state or data."""
    if not isinstance(candidate, CandidateMetadata):
        raise TypeError("candidate must be CandidateMetadata")
    if not isinstance(policy, GatePolicy):
        raise TypeError("policy must be GatePolicy")
    if not isinstance(criteria, BusinessAcceptanceCriteria):
        raise TypeError("criteria must be BusinessAcceptanceCriteria")
    policy.validate()

    findings: list[Finding] = []
    missing: list[str] = []
    business_accepted: bool | None = None
    business_reasons: tuple[str, ...] = ()

    # Business thresholds must come from an authorized caller; there are none here.
    try:
        criteria.validate_policy()
    except ValueError as exc:
        findings.append(
            _finding("business", "BUSINESS_THRESHOLDS_MISSING", FindingSeverity.BLOCKER, str(exc))
        )
        missing.append("caller-supplied approved metric thresholds")

    artifact = candidate.artifact
    if not artifact.available:
        findings.append(
            _finding(
                "artifact",
                "ARTIFACT_UNAVAILABLE",
                FindingSeverity.BLOCKER,
                "the candidate model artifact is not available for verification",
            )
        )
        missing.append("model artifact")
    else:
        expected = _normalized_hash(artifact.expected_sha256)
        observed = _normalized_hash(artifact.observed_sha256)
        if policy.verify_artifact_files and artifact.path:
            try:
                observed = _normalized_hash(sha256_file(artifact.path))
            except OSError as exc:
                findings.append(
                    _finding(
                        "artifact",
                        "ARTIFACT_FILE_UNREADABLE",
                        FindingSeverity.BLOCKER,
                        f"artifact file could not be read for hash verification: "
                        f"{type(exc).__name__}",
                    )
                )
                observed = None
        if expected is None:
            findings.append(
                _finding(
                    "artifact",
                    "EXPECTED_HASH_MISSING",
                    FindingSeverity.BLOCKER,
                    "no expected artifact SHA-256 was supplied by the evidence record",
                )
            )
            missing.append("expected artifact SHA-256")
        elif observed is None:
            findings.append(
                _finding(
                    "artifact",
                    "OBSERVED_HASH_MISSING",
                    FindingSeverity.BLOCKER,
                    "no observed artifact SHA-256 was supplied or re-computed",
                )
            )
            missing.append("observed artifact SHA-256")
        elif expected != observed:
            findings.append(
                _finding(
                    "artifact",
                    "ARTIFACT_HASH_MISMATCH",
                    FindingSeverity.REJECTION,
                    "artifact SHA-256 does not match the documented expected digest",
                )
            )
        trusted = artifact.trusted_format
        if trusted is None:
            if artifact.serialization_format == "unknown":
                findings.append(
                    _finding(
                        "artifact",
                        "ARTIFACT_FORMAT_MISSING",
                        FindingSeverity.BLOCKER,
                        "no serialization format is recorded for the candidate artifact",
                    )
                )
                missing.append("artifact serialization format")
            else:
                trusted = artifact.serialization_format in policy.trusted_artifact_formats
        if trusted is False:
            findings.append(
                _finding(
                    "artifact",
                    "UNTRUSTED_ARTIFACT_FORMAT",
                    FindingSeverity.REJECTION,
                    f"artifact format {artifact.serialization_format!r} is outside the "
                    "trusted allowlist",
                )
            )

    if policy.require_signature and not artifact.signature_present:
        findings.append(
            _finding(
                "contract",
                "MODEL_SIGNATURE_MISSING",
                FindingSeverity.BLOCKER,
                "no verified model signature is available for the input/output contract",
            )
        )
        missing.append("model signature")
    if not artifact.input_example_present:
        missing.append("model input example")

    expected_contract = policy.expected_preprocessing_contract
    if expected_contract is None:
        findings.append(
            _finding(
                "preprocessing",
                "PREPROCESSING_NOT_CHECKED",
                FindingSeverity.INFO,
                "no expected preprocessing contract was supplied; compatibility not checked",
            )
        )
    elif not candidate.preprocessing.contract or not candidate.preprocessing.contract.strip():
        findings.append(
            _finding(
                "preprocessing",
                "PREPROCESSING_CONTRACT_MISSING",
                FindingSeverity.BLOCKER,
                "the candidate declares no preprocessing contract",
            )
        )
        missing.append("preprocessing contract")
    elif candidate.preprocessing.contract.strip() != expected_contract.strip():
        findings.append(
            _finding(
                "preprocessing",
                "PREPROCESSING_CONTRACT_MISMATCH",
                FindingSeverity.REJECTION,
                "candidate preprocessing contract differs from the expected contract",
            )
        )

    if not policy.expected_dependency_versions:
        findings.append(
            _finding(
                "dependencies",
                "DEPENDENCIES_NOT_CHECKED",
                FindingSeverity.INFO,
                "no expected dependency versions were supplied; compatibility not checked",
            )
        )
    else:
        observed_versions = candidate.dependencies.versions
        for name, expected_version in policy.expected_dependency_versions.items():
            observed_version = observed_versions.get(name)
            if observed_version is None or not str(observed_version).strip():
                findings.append(
                    _finding(
                        "dependencies",
                        "DEPENDENCY_VERSION_MISSING",
                        FindingSeverity.BLOCKER,
                        f"no recorded version for dependency {name!r}",
                    )
                )
                missing.append(f"dependency version: {name}")
            elif str(observed_version).strip() != str(expected_version).strip():
                findings.append(
                    _finding(
                        "dependencies",
                        "DEPENDENCY_VERSION_MISMATCH",
                        FindingSeverity.REJECTION,
                        f"dependency {name!r} version {observed_version!s} differs from "
                        f"expected {expected_version!s}",
                    )
                )

    metrics = candidate.test_metrics
    absent_metrics = [name for name in REQUIRED_CLASSIFICATION_METRICS if name not in metrics]
    invalid_metrics = [
        name for name in REQUIRED_CLASSIFICATION_METRICS if name in metrics and not _valid_unit_value(metrics[name])
    ]
    if absent_metrics:
        findings.append(
            _finding(
                "metrics",
                "REQUIRED_METRICS_MISSING",
                FindingSeverity.BLOCKER,
                "missing required test metrics: " + ", ".join(absent_metrics),
            )
        )
        missing.append("required test metrics: " + ", ".join(absent_metrics))
    if invalid_metrics:
        findings.append(
            _finding(
                "metrics",
                "INVALID_METRIC_VALUES",
                FindingSeverity.REJECTION,
                "non-finite or out-of-range test metrics: " + ", ".join(invalid_metrics),
            )
        )

    if not absent_metrics and not invalid_metrics:
        if candidate.final_evaluation is None:
            findings.append(
                _finding(
                    "evaluation",
                    "FROZEN_EVALUATION_MISSING",
                    FindingSeverity.BLOCKER,
                    "no frozen final-test evaluation record with provenance is available",
                )
            )
            missing.append("frozen final-test evaluation record")
        elif not findings or all(
            finding.code != "BUSINESS_THRESHOLDS_MISSING" for finding in findings
        ):
            try:
                decision = evaluate_model_acceptance(
                    evidence=candidate.final_evaluation, criteria=criteria
                )
            except (TypeError, ValueError) as exc:
                findings.append(
                    _finding(
                        "business",
                        "ACCEPTANCE_POLICY_INVALID",
                        FindingSeverity.BLOCKER,
                        f"acceptance policy could not be validated: {exc}",
                    )
                )
                missing.append("valid business acceptance policy")
            else:
                business_accepted = decision.accepted
                business_reasons = decision.reasons
                for index, reason in enumerate(decision.reasons):
                    severity = (
                        FindingSeverity.BLOCKER
                        if any(marker in reason for marker in _MISSING_REASON_MARKERS)
                        else FindingSeverity.REJECTION
                    )
                    findings.append(
                        _finding("business", f"BUSINESS_GATE_{index}", severity, reason)
                    )

    detail = candidate.evaluation_detail
    if detail.probabilities_available and not detail.calibration_metrics:
        findings.append(
            _finding(
                "quality",
                "CALIBRATION_DIAGNOSTICS_MISSING",
                FindingSeverity.REVIEW,
                "probabilities are exposed but no log-loss/Brier calibration diagnostics "
                "are available for review",
            )
        )
    if not detail.mlflow_verified:
        findings.append(
            _finding(
                "data_integrity",
                "EVALUATION_NOT_MLFLOW_VERIFIED",
                FindingSeverity.REVIEW,
                "evaluation results were not verified against an MLflow record",
            )
        )
    if detail.documented_only_metrics:
        findings.append(
            _finding(
                "data_integrity",
                "DOCUMENTED_ONLY_METRICS",
                FindingSeverity.REVIEW,
                "some metrics are documentation-only and are not verified measurements: "
                + ", ".join(detail.documented_only_metrics),
            )
        )
    if detail.per_class_metrics is None:
        missing.append("per-class precision/recall/F1")
    if detail.confusion_matrix is None:
        missing.append("confusion matrix")
    if not detail.calibration_metrics:
        missing.append("calibration diagnostics")

    operational = candidate.operational
    for name in ("load_time_seconds", "inference_latency_ms", "memory_mb"):
        if getattr(operational, name) is None:
            missing.append(f"operational measurement: {name}")
    if not operational.error_behavior_documented:
        missing.append("documented error behavior")
    if operational.deterministic_inference is False:
        findings.append(
            _finding(
                "reliability",
                "NON_DETERMINISTIC_INFERENCE",
                FindingSeverity.REJECTION,
                "inference was observed to be non-deterministic",
            )
        )
    if operational.api_compatible is False:
        findings.append(
            _finding(
                "serving",
                "API_INCOMPATIBLE",
                FindingSeverity.REJECTION,
                "the candidate does not satisfy the API compatibility contract",
            )
        )
    if operational.monitoring_compatible is False:
        findings.append(
            _finding(
                "serving",
                "MONITORING_INCOMPATIBLE",
                FindingSeverity.REJECTION,
                "the candidate does not satisfy the aggregate monitoring contract",
            )
        )

    comparability_key = candidate.comparability_key
    if not comparability_key:
        findings.append(
            _finding(
                "data_integrity",
                "COMPARABILITY_KEY_MISSING",
                FindingSeverity.INFO,
                "no dataset/protocol provenance is available to compare this evaluation",
            )
        )
    elif (
        policy.reference_comparability_key is not None
        and not _same_key(comparability_key, policy.reference_comparability_key)
    ):
        findings.append(
            _finding(
                "comparability",
                "INCOMPARABLE_EVALUATION_EVIDENCE",
                FindingSeverity.REVIEW,
                "evaluation evidence is not comparable with the supplied reference evidence",
            )
        )

    severities = {finding.severity for finding in findings}
    if FindingSeverity.REJECTION in severities:
        status = AcceptanceStatus.REJECTED
    elif FindingSeverity.BLOCKER in severities:
        status = AcceptanceStatus.BLOCKED
    elif FindingSeverity.REVIEW in severities:
        status = AcceptanceStatus.NEEDS_REVIEW
    elif business_accepted is True:
        status = AcceptanceStatus.ACCEPTED
    else:
        status = AcceptanceStatus.BLOCKED

    return AcceptanceReport(
        candidate_id=candidate.candidate_id,
        status=status,
        findings=tuple(findings),
        business_accepted=business_accepted,
        business_reasons=business_reasons,
        missing_evidence=tuple(missing),
        comparability_key=dict(comparability_key),
    )


def compare_candidates(candidates: Sequence[CandidateMetadata]) -> ComparisonReport:
    """Group only candidates with genuinely comparable test evidence.

    Validation-only results are never treated as comparable test evidence and
    no winner is declared.
    """
    eligible: list[CandidateMetadata] = []
    excluded: list[ExcludedCandidate] = []
    for candidate in candidates:
        reasons: list[str] = []
        if not candidate.test_metrics:
            reasons.append("no test metrics are available")
        elif any(name not in candidate.test_metrics for name in REQUIRED_CLASSIFICATION_METRICS):
            reasons.append("test metrics are incomplete")
        if candidate.final_evaluation is None:
            reasons.append("no frozen final-test evaluation record is available")
        elif candidate.final_evaluation.evaluation_split != "test":
            reasons.append("the evaluation record is not for the test split")
        if not candidate.comparability_key:
            reasons.append("no dataset/protocol provenance supports comparison")
        if reasons:
            excluded.append(ExcludedCandidate(candidate.candidate_id, tuple(reasons)))
        else:
            eligible.append(candidate)

    if not eligible:
        return ComparisonReport((), tuple(excluded), None)

    reference_key = eligible[0].comparability_key
    comparable_ids: list[str] = []
    for candidate in eligible:
        if _same_key(candidate.comparability_key, reference_key):
            comparable_ids.append(candidate.candidate_id)
        else:
            excluded.append(
                ExcludedCandidate(
                    candidate.candidate_id,
                    ("evaluation evidence is not comparable with the reference candidate",),
                )
            )
    return ComparisonReport(tuple(comparable_ids), tuple(excluded), dict(reference_key))


def generate_acceptance_report(
    candidates: Sequence[CandidateMetadata],
    policy: GatePolicy,
    criteria: BusinessAcceptanceCriteria,
) -> AcceptanceReportCollection:
    """Evaluate every candidate and add a comparability grouping."""
    reports = tuple(evaluate_candidate(candidate, policy, criteria) for candidate in candidates)
    return AcceptanceReportCollection(reports=reports, comparison=compare_candidates(candidates))


def _first_mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _as_string_tuple(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(str(item) for item in value if isinstance(item, str))


def load_candidates_from_recovery_report(
    report_path: str | Path,
) -> tuple[CandidateMetadata, ...]:
    """Build candidate evidence from a read-only Chapter 44 recovery report.

    The loader copies recorded facts verbatim. Missing fields stay missing; it
    does not infer metrics, provenance, signatures, or approvals.
    """
    payload = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("recovery report must contain a JSON object")

    runs: dict[str, Mapping[str, Any]] = {}
    for store_name in ("active_tracking_server", "chapter28_store", "chapter33_store"):
        store = payload.get(store_name)
        if not isinstance(store, Mapping):
            continue
        for run in store.get("runs", []) or []:
            if isinstance(run, Mapping) and isinstance(run.get("run_id"), str):
                runs[run["run_id"]] = run

    candidates: list[CandidateMetadata] = []
    for entry in payload.get("candidates", []) or []:
        if not isinstance(entry, Mapping):
            continue
        run = runs.get(entry.get("source_run_id"), {})
        tags = _first_mapping(run.get("tags"))
        params = _first_mapping(run.get("params"))

        artifact_record = entry.get("artifact")
        artifact_record = artifact_record if isinstance(artifact_record, Mapping) else {}
        artifact_path = artifact_record.get("path")
        suffix = Path(str(artifact_path)).suffix.casefold() if artifact_path else ""
        if suffix == ".skops":
            artifact_format = "skops"
        elif suffix == ".joblib":
            artifact_format = "joblib"
        else:
            artifact_format = "unknown"
        signature_present = any(
            inventory.get("signature_available") is True
            for inventory in entry.get("artifact_inventory", []) or []
            if isinstance(inventory, Mapping)
        )
        artifact = ArtifactEvidence(
            available=artifact_record.get("available") is True,
            serialization_format=artifact_format,
            expected_sha256=artifact_record.get("expected_sha256"),
            observed_sha256=artifact_record.get("sha256"),
            signature_present=signature_present,
            input_example_present=False,
            path=str(artifact_path) if artifact_path else None,
        )

        loading_validation = entry.get("loading_validation")
        loading_validation = (
            loading_validation if isinstance(loading_validation, Mapping) else {}
        )
        versions: dict[str, str] = {}
        for key, name in (
            ("python_version", "python"),
            ("sklearn_version", "scikit-learn"),
            ("skops_version", "skops"),
        ):
            value = loading_validation.get(key)
            if isinstance(value, str) and value.strip():
                versions[name] = value

        preprocessing_record = entry.get("preprocessing")
        preprocessing_record = (
            preprocessing_record if isinstance(preprocessing_record, Mapping) else {}
        )
        preprocessing = PreprocessingEvidence(
            contract=tags.get("acss.preprocessing.contract")
            if isinstance(tags.get("acss.preprocessing.contract"), str)
            else None,
            steps=tuple(
                str(step.get("name"))
                for step in preprocessing_record.get("pipeline_steps", []) or []
                if isinstance(step, Mapping) and step.get("name") is not None
            ),
            verified_from_artifact="hash-verified" in str(preprocessing_record.get("status", "")),
        )

        operational_record = entry.get("loading_validation") or {}
        prediction_validation = (
            operational_record.get("synthetic_prediction_validation", {})
            if isinstance(operational_record, Mapping)
            else {}
        )
        deterministic = (
            prediction_validation.get("predictions_deterministic")
            if isinstance(prediction_validation, Mapping)
            else None
        )
        operational = OperationalEvidence(
            deterministic_inference=deterministic if isinstance(deterministic, bool) else None,
        )

        documented_calibration = entry.get("historical_documented_calibration_metrics")
        documented_calibration = (
            documented_calibration if isinstance(documented_calibration, Mapping) else {}
        )
        probabilities = bool(
            prediction_validation.get("probabilities_available")
            if isinstance(prediction_validation, Mapping)
            else False
        )
        detail = EvaluationDetail(
            per_class_metrics=None,
            confusion_matrix=None,
            calibration_metrics=None,
            probabilities_available=probabilities,
            mlflow_verified=bool(entry.get("test_metrics")),
            documented_only_metrics=tuple(
                name for name in documented_calibration if name != "source"
            ),
            source=str(entry.get("provenance_status", "")),
        )

        comparability_key: dict[str, str] = {}
        for name, value in (
            ("dataset_version", tags.get("acss.dataset.version") or params.get("dataset_version")),
            ("dataset_fingerprint", tags.get("acss.split.manifest.sha256")),
            ("task", tags.get("acss.task")),
            (
                "protocol_fingerprint",
                tags.get("acss.code.fingerprint") or params.get("training_data_fingerprint"),
            ),
            ("evaluation_split", "test" if entry.get("test_metrics") else None),
        ):
            if value is not None and str(value).strip():
                comparability_key[name] = str(value)

        # Historical records carry neither approved metric thresholds nor a
        # verified freeze flag. Leave ``final_evaluation`` as None so the gate
        # records the gap instead of inventing a passing technical decision.

        candidates.append(
            CandidateMetadata(
                candidate_id=str(entry.get("candidate", "unknown")),
                architecture=str(
                    tags.get("acss.model.family")
                    or preprocessing_record.get("model_type")
                    or "unknown"
                ),
                task=str(tags.get("acss.task", "")),
                preprocessing=preprocessing,
                artifact=artifact,
                dependencies=DependencyEvidence(versions=versions),
                operational=operational,
                evaluation_detail=detail,
                training_configuration={key: str(value) for key, value in params.items()},
                validation_metrics=_first_mapping(entry.get("validation_metrics")),
                test_metrics=_first_mapping(entry.get("test_metrics")),
                limitations=_as_string_tuple(entry.get("known_limitations")),
                final_evaluation=None,
                comparability_key=comparability_key,
            )
        )
    return tuple(candidates)
