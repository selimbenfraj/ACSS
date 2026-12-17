from datetime import datetime, timedelta, timezone
import json

import pytest

from ai_engine.anomaly_detection.detector import (
    AnomalySignalEngine, DetectionState, EWMA,
    RobustMAD, RollingZScore, IsolationForestRuntimeProvider, load_isolation_forest_skops,
)
from ai_engine.anomaly_detection.feature_engineering import (
    TicketSignal, aggregate_window, historical_baseline,
)
from ai_engine.anomaly_detection.correlation import CorrelationTicket, correlate_tickets
from ai_engine.anomaly_detection.train import train_synthetic_isolation_forest
from scripts.evaluate_anomaly_synthetic import run


TS = datetime(2025, 1, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize("detector", [RollingZScore(minimum_history=3), RobustMAD(minimum_history=3), EWMA(minimum_history=3)])
def test_detectors_report_insufficient_history_without_fake_scores(detector):
    result = detector.evaluate([1, 2], 50, evaluated_at=TS)
    assert result.state == DetectionState.INSUFFICIENT_HISTORY
    assert result.score is None
    assert result.is_anomaly is None


def test_rolling_zscore_flags_spike_and_handles_constant_history():
    result = RollingZScore(minimum_history=4, threshold=2).evaluate([2, 2, 2, 2], 10, evaluated_at=TS)
    assert result.state == DetectionState.ANOMALOUS
    assert result.score is None
    assert "Zero historical variance" in result.explanation


def test_mad_zero_is_explicitly_unavailable():
    result = RobustMAD(minimum_history=4).evaluate([1, 1, 1, 1], 20, evaluated_at=TS)
    assert result.state == DetectionState.INSUFFICIENT_DATA
    assert result.score is None


def test_detector_rejects_naive_time_and_nonfinite_data():
    with pytest.raises(ValueError, match="finite"):
        RollingZScore().evaluate([1, float("nan")], 2)
    with pytest.raises(ValueError, match="timezone-aware"):
        RollingZScore(minimum_history=2).evaluate([1, 2], 3, evaluated_at=datetime(2025, 1, 1))


def test_baseline_is_causal_and_returns_insufficient_state():
    history = [(TS + timedelta(hours=i), float(i)) for i in range(8)]
    baseline = historical_baseline(history + [(TS + timedelta(days=5), 900)], evaluated_at=TS + timedelta(days=1), minimum_samples=8)
    assert baseline.status == "READY"
    assert baseline.expected_mean == 3.5
    short = historical_baseline(history[:3], evaluated_at=TS + timedelta(days=1), minimum_samples=8)
    assert short.status == "INSUFFICIENT_HISTORY"
    assert short.expected_mean is None


def test_aggregate_counts_unique_tickets_and_does_not_invent_requester_count():
    entries = [TicketSignal("t1", TS, "INTERNAL_IT", category="Incident", priority="HIGH"),
               TicketSignal("t1", TS + timedelta(minutes=1), "INTERNAL_IT", category="Incident", priority="HIGH")]
    result = aggregate_window(entries, start=TS, window=timedelta(minutes=5), lane="INTERNAL_IT")
    assert result.ticket_count == 1
    assert result.high_priority_count == 1
    assert result.unique_requesters is None
    assert result.categories == {"Incident": 1}


def test_vote_engine_does_not_call_scores_probabilities():
    engine = AnomalySignalEngine([RollingZScore(minimum_history=3, threshold=1), RobustMAD(minimum_history=3, threshold=1)], required_votes=2)
    result = engine.evaluate([1, 2, 1, 2], 20, evaluated_at=TS)
    assert result.state == DetectionState.ANOMALOUS
    assert result.anomaly_votes == 2
    assert "not a probability" in result.explanation


def test_isolation_forest_synthetic_train_evaluate_and_safe_reload(tmp_path):
    samples = [{"volume": float(i % 7), "priority_ratio": .05} for i in range(60)]
    trained = train_synthetic_isolation_forest(samples, feature_names=("volume", "priority_ratio"))
    assert trained.sample_count == 60
    before = trained.detector.evaluate_features({"volume": 3.0, "priority_ratio": .05}, evaluated_at=TS)
    path = tmp_path / "synthetic.skops"
    digest = trained.detector.save_skops(str(path))
    loaded = load_isolation_forest_skops(str(path), expected_sha256=digest, feature_names=("volume", "priority_ratio"))
    after = loaded.evaluate_features({"volume": 3.0, "priority_ratio": .05}, evaluated_at=TS)
    assert before.score == after.score
    assert before.is_anomaly == after.is_anomaly
    with pytest.raises(ValueError, match="integrity"):
        load_isolation_forest_skops(str(path), expected_sha256="0" * 64, feature_names=("volume", "priority_ratio"))
    with pytest.raises(ValueError, match="exact feature contract"):
        loaded.evaluate_features({"volume": 3.0}, evaluated_at=TS)


def test_runtime_provider_requires_matching_versioned_synthetic_manifest(tmp_path):
    samples = [{"ticket_count": float(i % 9), "high_priority_ratio": 0.1,
                "negative_sentiment_ratio": 0.05, "reopen_rate": 0.01} for i in range(80)]
    trained = train_synthetic_isolation_forest(samples, feature_names=IsolationForestRuntimeProvider.FEATURE_NAMES)
    artifact = tmp_path / "candidate-v2.skops"
    digest = trained.detector.save_skops(str(artifact))
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "schema_version": "acss-anomaly-config-v2",
        "runtime_feature_schema_version": "acss-window-features-v2",
        "provenance": {"dataset": "synthetic-only"},
        "isolation_forest": {"features": list(IsolationForestRuntimeProvider.FEATURE_NAMES),
            "artifact": {"path": str(artifact.resolve()), "sha256": digest, "provenance_status": "synthetic-candidate-not-approved"}},
    }), encoding="utf-8")
    provider = IsolationForestRuntimeProvider.from_environment({
        "ACSS_ANOMALY_IF_ARTIFACT": str(artifact),
        "ACSS_ANOMALY_IF_SHA256": digest,
        "ACSS_ANOMALY_IF_MANIFEST": str(manifest_path),
    })
    assert provider.state == "AVAILABLE"
    result = provider.detector.evaluate_features({"ticket_count": 4.0, "high_priority_ratio": .1,
        "negative_sentiment_ratio": .05, "reopen_rate": .01}, evaluated_at=TS)
    assert result.state in {DetectionState.ANOMALOUS, DetectionState.NORMAL}
    invalid = json.loads(manifest_path.read_text(encoding="utf-8"))
    invalid["provenance"]["dataset"] = "real"
    manifest_path.write_text(json.dumps(invalid), encoding="utf-8")
    rejected = IsolationForestRuntimeProvider.from_environment({
        "ACSS_ANOMALY_IF_ARTIFACT": str(artifact), "ACSS_ANOMALY_IF_SHA256": digest,
        "ACSS_ANOMALY_IF_MANIFEST": str(manifest_path),
    })
    assert rejected.state == "UNAVAILABLE"
    assert rejected.diagnostic == "MANIFEST_CONTRACT_MISMATCH"


class FakeEmbedder:
    model_id = "synthetic-test-embedder"
    revision = "fixture-v1"
    dimension = 2
    seen = None

    def embed_passages(self, texts):
        self.seen = list(texts)
        return [[1.0, 0.0] if "vpn" in text else [0.0, 1.0] for text in texts]


def test_semantic_correlation_scopes_by_lane_and_service():
    provider = FakeEmbedder()
    rows = [CorrelationTicket("i1", "vpn panne", "INTERNAL_IT", "VPN", 1),
            CorrelationTicket("i2", "vpn down", "INTERNAL_IT", "VPN", 2),
            CorrelationTicket("e1", "vpn down", "EXTERNAL_CUSTOMER", "VPN", 2)]
    result = correlate_tickets(rows, provider=provider, similarity_threshold=.8, min_samples=2)
    assert result.pairs == (("i1", "i2", 1.0),)
    assert result.clusters == (("i1", "i2"),)
    assert "e1" not in {item for cluster in result.clusters for item in cluster}
    assert provider.seen is not None


def test_semantic_embeddings_receive_pii_redacted_text_only():
    provider = FakeEmbedder()
    rows = [CorrelationTicket("i1", "vpn support qa@example.test", "INTERNAL_IT", "VPN", 1),
            CorrelationTicket("i2", "vpn support qa@example.test", "INTERNAL_IT", "VPN", 2)]
    correlate_tickets(rows, provider=provider)
    assert all("qa@example.test" not in text and "[EMAIL]" in text for text in provider.seen)


def test_semantic_clustering_respects_time_window():
    rows = [CorrelationTicket("i1", "vpn panne", "INTERNAL_IT", "VPN", 1),
            CorrelationTicket("i2", "vpn down", "INTERNAL_IT", "VPN", 20_000)]
    result = correlate_tickets(rows, provider=FakeEmbedder(), maximum_window_seconds=60, min_samples=2)
    assert result.pairs == ()
    assert result.clusters == ()
    assert set(result.noise) == {"i1", "i2"}


def test_unknown_services_are_not_implicitly_compatible():
    rows = [CorrelationTicket("unknown-1", "vpn authentication", "INTERNAL_IT", None, 1),
            CorrelationTicket("unknown-2", "vpn authentication", "INTERNAL_IT", None, 2)]
    result = correlate_tickets(rows, provider=FakeEmbedder(), similarity_threshold=.5)
    assert result.pairs == ()
    assert result.clusters == ()
    assert set(result.noise) == {"unknown-1", "unknown-2"}


def test_complete_link_cohesion_splits_dbscan_similarity_chains():
    class ChainEmbedder(FakeEmbedder):
        def embed_passages(self, texts):
            vectors = {"a": [0.8, 0.6], "b": [1.0, 0.0], "c": [0.8, -0.6]}
            return [vectors[text] for text in texts]

    rows = [CorrelationTicket(identifier, identifier, "INTERNAL_IT", "VPN", index)
            for index, identifier in enumerate(("a", "b", "c"))]
    result = correlate_tickets(rows, provider=ChainEmbedder(), similarity_threshold=.75,
        eps=.25, min_samples=2, maximum_window_seconds=60)
    assert set(result.pairs) == {("a", "b", 0.8), ("b", "c", 0.8)}
    assert result.clusters == (("a", "b"),)
    assert result.noise == ("c",)


def test_synthetic_experiment_has_chronological_heldout_split():
    result = run()
    assert result["dataset"] == "synthetic-only"
    assert result["train_count"] == 280
    assert result["test_count"] == 120
    assert result["results"]["ISOLATION_FOREST_PROVENANCE"]["training_range"] == [0, 279]
    assert set(result["results"]) >= {"ROLLING_ZSCORE", "ROBUST_MAD", "EWMA", "ISOLATION_FOREST"}
    assert result["results"]["DETECTOR_LATENCY_MS"]["ISOLATION_FOREST"]["sample_count"] == 120
