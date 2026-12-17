# Chapter 33.5 — Inventaire des changements locaux préexistants

## Portée et règle de conservation

Inventaire du working tree au début de Chapter 33.5 : **21 fichiers suivis
modifiés et 42 fichiers non suivis**, aucun staged. L'inventaire est une carte
de revue et de futurs commits; il ne modifie ni ne déplace les éléments listés.

Depuis cet état initial, les seuls fichiers créés pour la stabilisation sont
`.gitignore` (règles de protection) et les notes
`chapter28_tracking_recovery_audit.md` et
`chapter33_5_working_tree_inventory.md`. Le `mlflow.db` racine fait partie des
42 fichiers non suivis initiaux; il est maintenant ignoré, mais reste présent
et doit être conservé hors commit.

Les fichiers partagés par plusieurs chapitres sont marqués **transversal**.
Leur contenu doit être revu par hunks avant de les affecter à des commits.

## Groupes fonctionnels et candidats de commit

| Groupe | Fichiers initiaux et rôle | Importance / dépendances / risque | Destination possible |
|---|---|---|---|
| **Synthetic classification et tracking — Ch. 3.0–3.4** | **M** `ai_engine/classification/service.py` (orchestration du service d'entraînement), `ai_engine/classification/tracking.py` (adaptateur de tracking), `scripts/register_synthetic_classification_candidate.py`, `scripts/synthetic_classification_baseline.py`, `scripts/track_synthetic_classification.py`, `tests/unit/test_classification.py`, `tests/unit/test_classification_service.py`, `tests/unit/test_synthetic_classification_baseline.py`, `tests/unit/test_synthetic_classification_tracking.py` | P1. Dépend des helpers `mlops/mlflow/`; garder les expériences synthétiques séparées du dataset expérimental. `test_classification.py` et le service sont transversaux. | Commits distincts baseline synthétique, tracking, puis candidate Registry; fixtures/SQLite temporaires uniquement. |
| **Splits et provenance — Ch. 23–26** | **M** `ai_engine/classification/data.py`, `scripts/train_classification.py`; **U** `ai_engine/classification/provenance.py`, `ai_engine/classification/splitting.py`, `scripts/create_classification_splits.py`, `docs/classification_dataset_splits.md`, `docs/multilingual_dataset_provenance.md`, `tests/unit/test_classification_provenance.py`, `tests/unit/test_classification_splitting.py`, `tests/unit/test_code_provenance.py`, `tests/unit/test_train_classification_cli.py` | P1. Dépend du manifeste v3, du contrat de split et des données externes. Les scripts réels ne doivent pas être exécutés en CI; aucune CSV n'est incluse dans le candidat. `data.py` contient aussi des éléments Ch. 33. | Commit split/provenance distinct; examiner `data.py` et le CLI par hunks. |
| **Baselines classiques — Ch. 27** | **U** `ai_engine/classification/baselines.py`, `scripts/train_text_baselines.py`, `tests/unit/test_classification_baselines.py` | P1 expérimental. Dépend des splits générés et des versions scikit-learn/pandas. Le script peut entraîner sur les données locales : CI doit rester synthétique. | Commit baseline, tests synthétiques séparés du script d'exécution réelle. |
| **Amélioration et analyse d'erreurs — Ch. 28** | **U** `ai_engine/classification/error_analysis.py`, `ai_engine/classification/model_improvement.py`, `scripts/analyze_classification_improvements.py`, `tests/unit/test_classification_error_analysis.py`, `tests/unit/test_classification_model_improvement.py` | P1 expérimental. Dépend du candidat Chapter 27, des splits et rapports locaux. Risque de lire/charger les données ou Joblib dans le script d'exécution. | Commit expérimentation Chapter 28; CI limitée aux fixtures synthétiques. |
| **XLM-R/Colab — Ch. 29** | **U** `ai_engine/classification/transformer.py`, `ai_engine/classification/transformer_inference.py`, `requirements-transformers-colab.txt`, `docs/chapter29_colab_runbook.md`, `docs/chapter29_execution_record.md`, `scripts/evaluate_xlmr_checkpoint.py`, `scripts/import_xlmr_colab_results_to_mlflow.py`, `scripts/package_chapter29_colab.py`, `scripts/train_xlmr_classification.py`, `tests/unit/test_classification_transformer.py`, `tests/unit/test_import_xlmr_colab_results.py` | P2 expérimental. Dépend de Transformers/PyTorch et éventuellement d'un checkpoint externe. Le checkpoint annoncé perdu; aucun téléchargement ni entraînement en CI. | Commit outils et documentation sans bundle, checkpoint ou artefact de poids. |
| **API HTTP — Ch. 30–30.1** | **M** `backend/app/api/v1/ai.py`, `backend/app/main.py`, `backend/app/schemas/ai.py`, `requirements-mlops-dev.txt`, `tests/integration/test_api.py`; **U** `backend/app/api/dependencies.py`, `backend/app/services/classification_service.py`, `docs/chapter30_classification_inference_api.md`, `tests/unit/test_ai_api.py` | P1. Dépend du contrat du service, FastAPI et client HTTP. Les tests doivent injecter des classifiers contrôlés; le Dummy demeure development-only. `main.py` contient aussi l'initialisation du lifecycle Ch. 31.2. | Commit endpoint, schémas, injection, tests et dépendance HTTP ensemble. |
| **Serving adapter et lifecycle — Ch. 31.1–31.2** | **M** `mlops/mlflow/registry.py`, `mlops/mlflow/serving.py`, `docs/classification_mlops_architecture.md`, `tests/unit/test_classification_registry.py`; **U** `backend/app/services/model_lifecycle.py`, `backend/app/services/sklearn_classifier.py`, `docs/chapter31_model_serving_architecture.md`, `tests/unit/test_sklearn_classifier.py`, `tests/unit/test_trusted_model_lifecycle.py` | P1. Dépend du format skops, tags de provenance, contrat de labels et Registry. Les fichiers MLflow et le test Registry sont transversaux Ch. 33; allowlist sklearn dépendante de versions. | Commit adapter puis resolver/lifecycle; découper les hunks de Registry/serving/docs/tests. |
| **Calibration — Ch. 33** | **U** `ai_engine/classification/calibration.py`, `scripts/train_chapter33_calibrated.py`, `tests/unit/test_classification_calibration.py`, `docs/chapter33_calibrated_classifier.md` | P1 expérimental; dépend du candidat Ch. 28, du split train strict et des types skops calibrés. Le script entraîne et évalue sur données autorisées : ne pas l'inclure dans les commandes CI. Les changements associés dans `data.py`, `serving.py`, `registry.py`, architecture et test Registry sont recensés dans leurs groupes transversaux. | Commit Chapter 33 séparé, tests synthétiques isolés, aucun artefact ou store. |
| **CI** | **M** `.github/workflows/model_validation.yml` | P1. Doit dépendre uniquement des suites isolées et ne jamais appeler les scripts de training/dataset. | Commit CI distinct après revue des sélections de tests et dépendances. |
| **Store local sans chapitre** | **U** `mlflow.db` (racine, base SQLite locale) | À préserver, ne pas versionner. La nouvelle règle `*.db` l'ignore; son contenu n'a pas été modifié par cette phase. | Aucun commit; sauvegarde locale distincte selon décision propriétaire. |

## Propositions de séquence de commits — non exécutées

Ces titres sont des candidats, pas une autorisation de staging. Les fichiers
transversaux doivent d'abord être découpés par hunks et les fichiers de données
et artefacts exclus explicitement.

1. `feat(mlops): add synthetic classification tracking` — service, adaptateur,
   scripts et tests synthétiques; Registry synthetic si hunks indépendants.
2. `feat(classification): add reproducible split tooling` — générateur, loader,
   provenance, CLI, tests synthétiques et documentation; aucune donnée générée.
3. `feat(classification): add text baselines` — configuration/classifieurs et
   tests synthétiques Chapter 27.
4. `feat(classification): add model improvement analysis` — candidates,
   diagnostics agrégés et tests Chapter 28.
5. `feat(classification): add Colab XLM-R workflow` — scripts, tests mockés et
   runbook; pas de checkpoints ni de téléchargement.
6. `feat(api): add classification inference endpoint` — API, dépendance
   d'injection, contrat HTTP et tests.
7. `feat(mlops): add trusted classifier serving lifecycle` — adapter, resolver,
   metadata checks et tests Registry isolés.
8. `feat(classification): add train-only calibrated model workflow` — code,
   test synthétique et protocole Chapter 33, sans store/artefact réel.
9. `ci: validate classification serving and calibration` — tests retenus et
   configuration CI, après vérification de leur isolation.
10. `docs: align ACSS project status and experiment records` — README et notes
    de Chapter 28/33.5; conserver les avertissements de licence.

Les règles `.gitignore` et documents Chapter 33.5 créés pendant la stabilisation
seraient des changements séparés à examiner avant staging. Aucun de ces commits
n'a été préparé dans l'index.


## Stabilization execution follow-up

The stabilization adds Git ignore rules, a Chapter 28 tracking recovery note,
targeted CI coverage, and factual README corrections. All 63 files from the
initial inventory remain present. Their fingerprints are unchanged except for
the intentional CI workflow and test dependency updates. Tests did not read ACSS
CSV files.

The 25 tracked CSV files were removed from the Git index using explicit paths
with `git rm --cached`. They remain on disk and are ignored. These removals are
staged but not committed. Removing them from the current index does not remove
their previous blobs from Git history.

Validation performed on 2026-12-14:

- Targeted Classification/PII/MLflow/Registry/API/Chapter 33 suite:
  **293 passed, 1 skipped**, 14 SQLAlchemy/MLflow deprecation warnings.
- Chapter 29 XLM-R contracts and results import with synthetic fixtures and a
  temporary SQLite store: **13 passed**, 1 SQLAlchemy deprecation warning.
- Total across the two runs: **306 passed, 1 skipped**. No ACSS-data training,
  model download, GPU, or remote tracking was used.
- Workflow YAML parsed and all 55 source/test paths in its commands exist.
  `git diff --check` and `git diff --cached --check` pass.
- GitHub-hosted execution remains to be confirmed after an approved commit.

Only the 25 data-file removals are staged. No commit or push was made. Kaggle
Version 8 licensing remains unverified; no dataset or model publication is
approved by these checks.


Chapter 34 implementation follow-up (2026-12-14):

- Added a pure final-test evidence gate in `mlops/evaluation/acceptance.py`;
  Registry threshold validation now reuses the same finite metric checker.
- Added synthetic unit coverage in `tests/unit/test_acceptance_gate.py` and
  included it in the targeted CI workflow.
- Targeted gate/metrics/Registry/tracking tests: **39 passed**, 8 dependency
  deprecation warnings.
- Latest full targeted workflow-equivalent run, including Chapters 27-34:
  **324 passed, 1 skipped**, 14 SQLAlchemy/MLflow deprecation warnings.
- The technical gate has no default metric floors and cannot promote a model.
  Business thresholds and production approval remain external decisions.

- After strict input-type checks were added to the Chapter 34 gate, the full
  targeted workflow-equivalent suite was rerun: **326 passed, 1 skipped**,
  14 SQLAlchemy/MLflow deprecation warnings. This is the latest result.
