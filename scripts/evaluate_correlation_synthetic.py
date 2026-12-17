"""Measure multilingual E5 ticket correlation on fixed synthetic text only."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.anomaly_detection.correlation import CorrelationTicket, correlate_tickets  # noqa: E402
from ai_engine.rag.embeddings import LocalE5SmallProvider  # noqa: E402


FIXTURE = (
    CorrelationTicket("synthetic-vpn-en", "Employees cannot connect to the corporate VPN after the gateway certificate expired.", "INTERNAL_IT", None, 1_000),
    CorrelationTicket("synthetic-vpn-fr", "Les employés ne peuvent plus se connecter au VPN de l'entreprise après expiration du certificat de passerelle.", "INTERNAL_IT", None, 1_300),
    CorrelationTicket("synthetic-printer-en", "The office printer stopped printing after a paper feed failure.", "INTERNAL_IT", None, 1_400),
    CorrelationTicket("synthetic-printer-fr", "L'imprimante du bureau ne fonctionne plus à cause d'un problème d'alimentation papier.", "INTERNAL_IT", None, 1_500),
)
EXPECTED_PAIRS = {frozenset(("synthetic-vpn-en", "synthetic-vpn-fr")), frozenset(("synthetic-printer-en", "synthetic-printer-fr"))}


def run(model_path: str, revision: str) -> dict[str, object]:
    provider = LocalE5SmallProvider(revision=revision, device="cpu", model_path=model_path)
    vectors = provider.embed_passages([item.text for item in FIXTURE])
    similarities = []
    for i, left in enumerate(FIXTURE):
        for j in range(i + 1, len(FIXTURE)):
            right = FIXTURE[j]
            score = sum(a * b for a, b in zip(vectors[i], vectors[j]))
            similarities.append({"left": left.ticket_id, "right": right.ticket_id, "cosine_similarity": score,
                                "expected_related": frozenset((left.ticket_id, right.ticket_id)) in EXPECTED_PAIRS})
    result = correlate_tickets(FIXTURE, provider=provider, similarity_threshold=0.78,
                               maximum_window_seconds=3_600, eps=0.22, min_samples=2)
    predicted = {frozenset((left, right)) for left, right, _ in result.pairs}
    tp = len(predicted & EXPECTED_PAIRS)
    fp = len(predicted - EXPECTED_PAIRS)
    fn = len(EXPECTED_PAIRS - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"provenance": {"dataset": "synthetic-only", "generator": "acss-correlation-synthetic-v1",
                           "model_id": provider.model_id, "model_revision": provider.revision,
                           "embedding_dimension": provider.dimension, "device": provider.device,
                           "method": "E5 passage prefix on both ticket texts for symmetric cosine comparison",
                           "threshold": 0.78, "threshold_approval": "unapproved development default"},
            "pairwise": {"true_positive": tp, "false_positive": fp, "false_negative": fn,
                         "precision": precision, "recall": recall,
                         "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                         "similarities": similarities},
            "dbscan": {"status": result.status, "clusters": result.clusters,
                       "noise_count": len(result.noise), "latency_ms": result.latency_ms}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="existing local E5 model directory; no download is attempted")
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    print(__import__("json").dumps(run(args.model_path, args.revision), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
