"""Evaluate real local E5 correlation on synthetic incident groups only."""

from __future__ import annotations

from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.cluster import AgglomerativeClustering  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402
import numpy as np  # noqa: E402

from ai_engine.anomaly_detection.correlation import CorrelationTicket, correlate_tickets  # noqa: E402
from ai_engine.classification.pii.anonymizer import PIIAnonymizer  # noqa: E402
from ai_engine.rag.embeddings import LocalE5SmallProvider  # noqa: E402


EMBEDDING_REVISION = "4a4cddf9cf6d77a61cc1c73f824ec2127773db85"
BASES = [
    ("VPN", "INTERNAL_IT", "vpn authentication fails after gateway certificate rotation", "échec authentification vpn après rotation certificat de passerelle"),
    ("VPN", "INTERNAL_IT", "vpn split tunnel omits the engineering dns suffix", "le tunnel vpn omet le suffixe dns ingénierie"),
    ("VPN", "INTERNAL_IT", "vpn gateway failover drops active sessions", "le basculement de passerelle vpn coupe les sessions actives"),
    ("VPN", "INTERNAL_IT", "vpn client protocol mismatch rejects the new profile", "le protocole du client vpn rejette le nouveau profil"),
    ("NETWORK", "INTERNAL_IT", "office edge switch causes packet loss in the west subnet", "le commutateur ouest provoque des pertes de paquets réseau"),
    ("NETWORK", "INTERNAL_IT", "dhcp lease pool is exhausted in the laboratory vlan", "le pool de baux dhcp est épuisé dans le vlan laboratoire"),
    ("NETWORK", "INTERNAL_IT", "mtu mismatch fragments traffic through the branch router", "un mtu incohérent fragmente le trafic du routeur régional"),
    ("NETWORK", "INTERNAL_IT", "network loop appears after a switch topology change", "une boucle réseau apparaît après changement de topologie"),
    ("EMAIL", "INTERNAL_IT", "smtp relay queue stalls after certificate renewal", "la file du relais smtp bloque après renouvellement du certificat"),
    ("EMAIL", "INTERNAL_IT", "mailbox quota policy rejects large internal messages", "la politique de quota rejette les courriels internes volumineux"),
    ("EMAIL", "INTERNAL_IT", "spam rule falsely quarantines payroll notifications", "une règle antispam place les notifications en quarantaine"),
    ("BILLING", "EXTERNAL_CUSTOMER", "billing cycle creates a duplicate invoice line", "le cycle de facturation crée une ligne de facture dupliquée"),
    ("BILLING", "EXTERNAL_CUSTOMER", "tax rounding differs after regional billing update", "l'arrondi fiscal change après la mise à jour régionale"),
    ("BILLING", "EXTERNAL_CUSTOMER", "credit reversal remains pending in the customer ledger", "l'annulation du crédit reste en attente dans le grand livre client"),
    ("PAYMENT", "EXTERNAL_CUSTOMER", "payment gateway authorization times out during checkout", "l'autorisation de paiement expire pendant la validation"),
    ("PAYMENT", "EXTERNAL_CUSTOMER", "token refresh causes a card transaction rejection", "le renouvellement du jeton entraîne un refus de paiement"),
    ("PAYMENT", "EXTERNAL_CUSTOMER", "settlement records are missing after the midnight batch", "des écritures de règlement manquent après le traitement nocturne"),
    ("SUBSCRIPTION", "EXTERNAL_CUSTOMER", "subscription renewal uses the previous timezone boundary", "le renouvellement utilise l'ancienne limite de fuseau horaire"),
    ("SUBSCRIPTION", "EXTERNAL_CUSTOMER", "plan migration leaves seats in a pending state", "la migration de forfait laisse des sièges en attente"),
    ("SUBSCRIPTION", "EXTERNAL_CUSTOMER", "cancellation status does not reach the account page", "le statut de résiliation n'apparaît pas sur la page du compte"),
]
PARAPHRASES = [
    "Operators report {en}; repeated across several sessions.",
    "Several users observe {en}, beginning near the maintenance period.",
    "Le service signale {fr}; le problème continue après une nouvelle tentative.",
    "Depuis la maintenance, {fr} et plusieurs demandes similaires arrivent.",
]


def build_dataset() -> list[dict]:
    rows = []
    for group in range(20):
        service, lane, english, french = BASES[group]
        incident_id = f"incident-group-{group:02d}"  # evaluator-only truth; never passed to embeddings
        for variant, template in enumerate(PARAPHRASES):
            text = template.format(en=english, fr=french)
            # Add a different neutral synthetic detail while preserving the underlying incident.
            suffix = f" Synthetic diagnostic reference R{group:02d}-{variant:02d}."
            unknown_service = group % 7 == 0
            rows.append({"ticket_id": f"ticket-{group:02d}-{variant}", "text": text + suffix,
                         "lane": lane, "service": None if unknown_service else service,
                         "created_at": float(group * 900 + variant * 45), "truth": incident_id,
                         "partition": "train" if group < 8 else "validation" if group < 14 else "test"})
    # Isolated normal tickets reuse domain terms but describe different causes.
    distractors_by_partition = {
        "train": [
            ("INTERNAL_IT", "VPN route table masks a subnet after normal authentication", "VPN"),
            ("INTERNAL_IT", "Certificate inventory report contains no login error", "VPN"),
            ("INTERNAL_IT", "Network backup window causes short office congestion", "NETWORK"),
            ("INTERNAL_IT", "Mail quota warning while relay delivery remains normal", "EMAIL"),
            ("EXTERNAL_CUSTOMER", "Invoice tax display differs only for one locale", "BILLING"),
            ("EXTERNAL_CUSTOMER", "Expired card rejected once; retry works", "PAYMENT"),
            ("EXTERNAL_CUSTOMER", "Subscription settings question with no renewal failure", "SUBSCRIPTION"),
            ("EXTERNAL_CUSTOMER", "Product feature request unrelated to account billing", "PRODUCT"),
        ],
        "validation": [
            ("INTERNAL_IT", "VPN DNS suffix is stale while tunnel authentication succeeds", "VPN"),
            ("INTERNAL_IT", "Certificate report needs a new owner field", "VPN"),
            ("INTERNAL_IT", "Réseau lent pendant le transfert planifié des sauvegardes", "NETWORK"),
            ("INTERNAL_IT", "Courriel en quarantaine sans panne du serveur relais", "EMAIL"),
            ("EXTERNAL_CUSTOMER", "Invoice PDF rounds a tax value differently", "BILLING"),
            ("EXTERNAL_CUSTOMER", "Paiement refusé car la carte est expirée", "PAYMENT"),
            ("EXTERNAL_CUSTOMER", "Subscription page asks for a display preference", "SUBSCRIPTION"),
            ("EXTERNAL_CUSTOMER", "Demande de fonctionnalité produit sans panne de compte", "PRODUCT"),
        ],
        "test": [
            ("INTERNAL_IT", "VPN client uses an old route after successful sign in", "VPN"),
            ("INTERNAL_IT", "Certificate report export omits a metadata column", "VPN"),
            ("INTERNAL_IT", "Le réseau ralentit uniquement pendant une copie planifiée", "NETWORK"),
            ("INTERNAL_IT", "Mail sender blocked by a local attachment policy", "EMAIL"),
            ("EXTERNAL_CUSTOMER", "Invoice page hides a tax label in one browser", "BILLING"),
            ("EXTERNAL_CUSTOMER", "Payment retry succeeds after correcting card expiry", "PAYMENT"),
            ("EXTERNAL_CUSTOMER", "Subscription settings need clearer renewal wording", "SUBSCRIPTION"),
            ("EXTERNAL_CUSTOMER", "Question about a product option, no billing incident", "PRODUCT"),
        ],
    }
    for index in range(40):
        partition = "train" if index < 16 else "validation" if index < 28 else "test"
        slot = (index if partition == "train" else index - 16 if partition == "validation" else index - 28) % 8
        lane, text, service = distractors_by_partition[partition][slot]
        group = 20 + index
        rows.append({"ticket_id": f"ticket-normal-{index:03d}", "text": f"{text}. Synthetic ref N{index:03d}.",
                     "lane": lane, "service": None if index % 9 == 0 else service,
                     "created_at": float(group * 900 + index * 5), "truth": f"normal-group-{group:03d}",
                     "partition": partition})
    return rows


def pair_set(indices, rows, similarity, threshold):
    pairs = set()
    for left_pos, left_index in enumerate(indices):
        left = rows[left_index]
        for right_index in indices[left_pos + 1:]:
            right = rows[right_index]
            if left["lane"] != right["lane"] or not left["service"] or left["service"] != right["service"]:
                continue
            if abs(left["created_at"] - right["created_at"]) > 3600:
                continue
            if similarity[left_index, right_index] >= threshold:
                pairs.add(tuple(sorted((left_index, right_index))))
    return pairs


def cluster_pairs(indices, labels):
    groups = defaultdict(list)
    for index, label in zip(indices, labels, strict=True):
        if label >= 0:
            groups[int(label)].append(index)
    return {tuple(sorted((left, right))) for members in groups.values()
            for i, left in enumerate(members) for right in members[i + 1:]}


def pair_metrics(indices, rows, predicted):
    eligible = [index for index in indices if rows[index]["service"]]
    truth = {tuple(sorted((left, right))) for i, left in enumerate(eligible) for right in eligible[i + 1:]
             if rows[left]["lane"] == rows[right]["lane"] and rows[left]["service"] == rows[right]["service"]
             and rows[left]["truth"] == rows[right]["truth"]
             and abs(rows[left]["created_at"] - rows[right]["created_at"]) <= 3600}
    candidates = {tuple(sorted(pair)) for pair in predicted if pair[0] in indices and pair[1] in indices}
    tp, fp, fn = len(truth & candidates), len(candidates - truth), len(truth - candidates)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    lane_leaks = sum(rows[a]["lane"] != rows[b]["lane"] for a, b in candidates)
    noise = len(eligible) - len({item for pair in candidates for item in pair})
    all_labels = [rows[index]["truth"] for index in eligible]
    predicted_labels = [next((number for number, group in enumerate(_components(candidates, eligible)) if index in group), -1) for index in eligible]
    return {"ticket_count": len(indices), "eligible_known_service_tickets": len(eligible),
            "truth_pairs": len(truth), "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "adjusted_rand_index": float(adjusted_rand_score(all_labels, predicted_labels)) if eligible else None,
            "incorrect_merges": fp, "incorrect_splits": fn,
            "noise_assignment_rate": noise / max(len(eligible), 1), "cross_lane_leakage": lane_leaks}


def _components(pairs, indices):
    parent = {index: index for index in indices}
    def find(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value
    for left, right in pairs:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left
    result = defaultdict(set)
    for index in indices:
        result[find(index)].add(index)
    return [group for group in result.values() if len(group) > 1]


def run(model_path: str) -> dict:
    rows = build_dataset()
    provider = LocalE5SmallProvider(model_path=model_path, revision=EMBEDDING_REVISION, device="cpu")
    anonymizer = PIIAnonymizer()
    texts = [anonymizer.anonymize_text(row["text"]) for row in rows]
    started = time.perf_counter()
    vectors = np.asarray(provider.embed_passages(texts), dtype=np.float64)
    embedding_latency = (time.perf_counter() - started) * 1000.0
    if vectors.shape != (len(rows), 384) or not np.isfinite(vectors).all():
        raise ValueError("E5 returned an incompatible synthetic embedding matrix")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    similarity = vectors @ vectors.T
    outputs = {}
    val = [i for i, row in enumerate(rows) if row["partition"] == "validation"]
    test = [i for i, row in enumerate(rows) if row["partition"] == "test"]
    parameters = {"corr01-temporal-service": {"threshold": 0.0},
                  "corr02-e5-threshold": {"threshold": 0.78},
                  "corr03-e5-dbscan": {"eps": 0.22, "min_samples": 2},
                  "corr04-multisignal": {"threshold": 0.78, "lexical_jaccard": 0.08},
                  "corr05-complete-link": {"threshold": 0.78}}
    vocab = [set(re.findall(r"[\w]+", text.casefold())) for text in texts]
    for partition, indices in (("validation", val), ("test", test)):
        baseline = set()
        for offset, left_index in enumerate(indices):
            left = rows[left_index]
            for right_index in indices[offset + 1:]:
                right = rows[right_index]
                if left["lane"] == right["lane"] and left["service"] and left["service"] == right["service"] and abs(left["created_at"] - right["created_at"]) <= 3600:
                    baseline.add(tuple(sorted((left_index, right_index))))
        outputs.setdefault("corr01-temporal-service", {})[partition] = pair_metrics(indices, rows, baseline)
        threshold_pairs = pair_set(indices, rows, similarity, 0.78)
        outputs.setdefault("corr02-e5-threshold", {})[partition] = pair_metrics(indices, rows, threshold_pairs)
        corr_rows = [CorrelationTicket(rows[i]["ticket_id"], rows[i]["text"], rows[i]["lane"], rows[i]["service"], rows[i]["created_at"]) for i in indices]
        # The production correlation function is exercised with actual E5 embeddings.
        dbscan_result = correlate_tickets(corr_rows, provider=provider, similarity_threshold=0.78,
                                          maximum_window_seconds=3600, maximum_candidates=200, eps=0.22, min_samples=2)
        # Evaluate DBSCAN clusters only. `result.pairs` are threshold suggestions
        # emitted by the production correlator and must not be unioned into this
        # algorithm-specific comparison.
        dbscan_pairs = cluster_pairs(
            indices,
            [next((n for n, cluster in enumerate(dbscan_result.clusters)
                   if rows[index]["ticket_id"] in cluster), -1) for index in indices],
        )
        outputs.setdefault("corr03-e5-dbscan", {})[partition] = pair_metrics(indices, rows, dbscan_pairs)
        multi = set()
        complete_clusters = defaultdict(list)
        for i, left_index in enumerate(indices):
            left = rows[left_index]
            for right_index in indices[i + 1:]:
                right = rows[right_index]
                if not left["service"] or left["lane"] != right["lane"] or left["service"] != right["service"] or abs(left["created_at"] - right["created_at"]) > 3600:
                    continue
                overlap = len(vocab[left_index] & vocab[right_index]) / max(len(vocab[left_index] | vocab[right_index]), 1)
                if similarity[left_index, right_index] >= 0.78 and overlap >= 0.08:
                    multi.add(tuple(sorted((left_index, right_index))))
        outputs.setdefault("corr04-multisignal", {})[partition] = pair_metrics(indices, rows, multi)
        for lane_service in sorted({(rows[i]["lane"], rows[i]["service"]) for i in indices if rows[i]["service"]}):
            group = [i for i in indices if (rows[i]["lane"], rows[i]["service"]) == lane_service]
            if len(group) < 2:
                continue
            matrix = np.asarray([[1.0 - similarity[a, b] for b in group] for a in group])
            labels = AgglomerativeClustering(n_clusters=None, distance_threshold=0.22, metric="precomputed", linkage="complete").fit_predict(matrix)
            complete_clusters.update({(lane_service, cluster): [group[pos] for pos, label in enumerate(labels) if label == cluster]
                                      for cluster in set(labels) if cluster >= 0})
        complete_pairs = {tuple(sorted((a, b))) for members in complete_clusters.values()
                          for pos, a in enumerate(members) for b in members[pos + 1:]}
        outputs.setdefault("corr05-complete-link", {})[partition] = pair_metrics(indices, rows, complete_pairs)
    fingerprint = hashlib.sha256(json.dumps([{k: v for k, v in row.items() if k != "text"} | {"text_sha256": hashlib.sha256(row["text"].encode()).hexdigest()} for row in rows], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"dataset": "synthetic-only", "generator": "acss-correlation-challenge-v2",
            "seed": 2026, "ticket_count": len(rows), "incident_group_count": 20, "normal_ticket_count": 40,
            "partition_counts": {name: sum(row["partition"] == name for row in rows) for name in ("train", "validation", "test")},
            "dataset_fingerprint": fingerprint, "embedding_model": provider.model_id,
            "embedding_revision": provider.revision, "embedding_dimension": provider.dimension,
            "embedding_latency_ms_total": embedding_latency, "embedding_sample_count": len(texts),
            "configurations": parameters, "metrics": outputs,
            "automatic_grouping_enabled": False,
            "limitation": "thresholds are provisional; no business acceptance threshold; semantic suggestions require human review"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.model_path), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
