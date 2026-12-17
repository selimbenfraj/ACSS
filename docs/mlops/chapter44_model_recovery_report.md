# Chapter 44 — MLflow Model Recovery & Candidate Report

Generated UTC: `2026-12-16T00:57:35.818788+00:00`

> Read-only inspection. No training, registration, promotion, alias update, or serving activation was performed.

## Active local Tracking Server

Endpoint: `http://127.0.0.1:5000`. Experiments: **2**; registered models: **0**.

| Experiment | ID | Runs |
|---|---:|---:|
| `Default` | `0` | 0 |
| `acss-auto-triage` | `1` | 1 |

Runs and artifact hashes are recorded in the JSON report. The active server currently contains only its demonstrated Iris smoke run; it does not contain the Chapter 28, Chapter 33, or Chapter 29 candidates.

## Recovered candidates

| Candidate | Provenance | Artifacts | Loading | Validation / test evidence | Eligibility |
|---|---|---|---|---|---|
| A — Chapter 28 Word + Char TF-IDF / LinearSVC | verified from the Chapter 28 read-only SQLite store | available as local joblib plus hash-matching recovery-run copies | not loaded: joblib is pickle-based and outside the trusted skops policy | validation={'accuracy': 0.64, 'f1_macro': 0.6239026128897718, 'f1_weighted': 0.6271168346494708, 'precision_macro': 0.6467654021510404, 'precision_weighted': 0.628236458576884, 'recall_macro': 0.6165633742770024, 'recall_weighted': 0.64}; test={'accuracy': 0.6533333333333333, 'f1_macro': 0.6324058488613172, 'f1_weighted': 0.6460239420066621, 'precision_macro': 0.6416320972744451, 'precision_weighted': 0.6434068071344622, 'recall_macro': 0.6279533172835096, 'recall_weighted': 0.6533333333333333} | blocked: unsafe serialization, no active Registry version, no signature, and no Chapter 35 promotion evidence |
| B — Chapter 33 sigmoid-calibrated LinearSVC | verified in its separate Chapter 33 isolated SQLite store | available; documented selected artifact hash verified | loaded and validated on synthetic inputs | validation={'accuracy': 0.6483333333333333, 'f1_macro': 0.6176311058198013, 'f1_weighted': 0.6243482212751411, 'precision_macro': 0.6584476250904978, 'recall_macro': 0.6153029910096819}; test={'accuracy': 0.6633333333333333, 'f1_macro': 0.637600577862328, 'f1_weighted': 0.6472629995596448, 'precision_macro': 0.6606437124968941, 'recall_macro': 0.6340173549143389} | artifact technically recovered and synthetic inference validated; promotion blocked pending active-store registration, signature/evidence requirements, and explicit Chapter 35 approval |
| C — Chapter 29 XLM-R | historical execution documented; no corresponding run found in inspected stores | missing; Colab checkpoint is documented as lost | not attempted; no checkpoint available | MLflow metrics unavailable; historical documentation only | blocked: checkpoint missing and no test metrics |

## Registry state

The active local Registry has **0 registered models**. The Chapter 28 local store has 0 versions and 0 aliases. The isolated Chapter 33 store has 1 version(s) and 0 aliases. No Registry mutation was performed.

## Blockers and interpretation

- The Chapter 28 `joblib` artifact is present and hashed, but was not deserialized because joblib uses pickle-based loading and the artifact is not within the trusted skops policy.
- The Chapter 33 skops artifact matches its documented SHA-256 and loaded under the exact existing allowlist. Synthetic-only output-contract checks passed. Backend-image validation: status=passed, python=3.11.18, sklearn=1.7.2, skops=0.16.0. This does not validate its business quality or grant deployment approval.
- The Chapter 33 MLflow artifact metadata has no model signature or input example. The active Registry has no model version or champion alias; the isolated Chapter 33 version is not in the active server.
- Chapter 29's checkpoint remains documented as lost; no checkpoint was found in the inspected output locations, and no test metrics are available.
- Dataset license remains unverified and redistribution remains unapproved. No artifact is eligible for production promotion from this recovery alone.
- Historical Chapter 28 and Chapter 33 test metrics are retained as historical results only. They are not new evaluations and do not establish production acceptance.

## Preprocessing and signatures

- **A — Chapter 28 Word + Char TF-IDF / LinearSVC**: preprocessing — not inspected: joblib is pickle-based and outside the trusted skops policy; signature — not applicable; input example — not applicable.
- **B — Chapter 33 sigmoid-calibrated LinearSVC**: preprocessing — pii=PIIAnonymizer, features=FeatureUnion, classifier=LinearSVC; signature — not present in the recovered MLmodel metadata; input example — not present in the recovered artifact directory.
- **C — Chapter 29 XLM-R**: preprocessing — not available: checkpoint is missing; signature — not applicable; input example — not applicable.

Full run metadata, artifact sizes/hashes, trust checks, and source paths are in `chapter44_model_recovery_report.json`.
