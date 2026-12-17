# Chapter 51 — Anomaly Detection & Incident Intelligence

## Verdict

**PARTIALLY_COMPLETE — développement synthétique avancé, non prêt pour la production.** Les corrections temporelles, la taxonomie de service, le candidat Isolation Forest skops, le benchmark chronologique v2, le traitement worker borné, les suggestions de tickets, la récupération RAG et le suivi MLflow local isolé existent. Les tests ciblés passent. La Definition of Done complète n’est pas démontrée : les scénarios A–N n’ont pas tous été exécutés de bout en bout, le processus worker réel n’a pas été démontré après redémarrage, PostgreSQL/Docker ne sont pas validés, l’authentification agent est absente et les résultats de corrélation ne justifient aucun regroupement automatique.

Aucun entraînement sur ticket ACSS réel n’a été effectué. L’évaluation RAG est fondée sur des documents synthétiques isolés. Le candidat IF et les seuils sont développement/synthétique seulement.

## Architecture réellement implémentée

```mermaid
flowchart LR
  T[Ticket API / TicketRepository] --> E[Événements minimisés persistés]
  T --> S[Suggestion service versionnée]
  W[Processus anomaly worker explicite] --> C[Couverture déclarée + lot borné]
  E --> C
  C --> Z[Fenêtres UTC persistées et idempotentes]
  Z --> B[Baseline causale: fenêtres complètes seulement]
  B --> D[Z-score / MAD / EWMA + IF skops optionnel]
  D --> I[Candidat d'incident]
  I --> A[Alerte in-app idempotente]
  I --> Q[Suggestions de tickets non confirmées]
  H[Revue humaine de développement] --> L[Liens confirmés]
  I --> R[Retrieval RAG à la demande, sans génération]
  I --> F[API incidents] --> UI[Workspace React]
```

Les modules principaux sont `ai_engine/anomaly_detection/event_processor.py`, `feature_engineering.py`, `detector.py`, `correlation.py`, `service_taxonomy.py`, `backend/app/services/anomaly_worker.py`, `backend/app/repositories/ticket_repository.py` et `backend/app/api/v1/incidents.py`. La migration additive est `0005_anomaly_coverage_service`, précédée de `0004_anomaly_incidents`. Aucune migration n’a été appliquée à une base utilisateur/PostgreSQL.

## Fenêtres, couverture et service

Les fenêtres sont alignées UTC et leur durée est configurable (1 à 1440 minutes). Les scopes doivent être explicitement enregistrés; aucune expansion lane × service n’est créée. Le worker borne le backfill par `MAX_WINDOW_BACKFILL`, marque les intervalles récupérables, et utilise des contraintes uniques pour l’idempotence. Les statuts distinguent `COMPLETE`, `ZERO_VOLUME`, `MISSING_DATA`, `OPEN_WINDOW` et `INSUFFICIENT_HISTORY`. Une fenêtre vide n’est un zéro que lorsqu’une couverture a été déclarée. Cette déclaration prouve uniquement que la table d’événements ACSS a été interrogée après la période de tolérance; elle ne prouve pas qu’une source amont externe a livré toutes ses données.

La baseline n’emploie que des fenêtres antérieures et complètes, exclut les absences et n’inclut pas la fenêtre évaluée. Une couverture corrigée peut déclencher la correction d’une fenêtre préalablement manquante; une fenêtre déjà évaluée n’est pas réécrite à partir d’événements tardifs de façon implicite. Le worker garde un checkpoint persistant et le lock du processus limite un worker par URL DB locale; une coordination distribuée PostgreSQL n’a pas été validée.

`service_taxonomy.py` fournit des suggestions bilingues internes au développement. `RULE_SUGGESTED` n’est jamais une affectation confirmée. Les scopes confirmés/trusted sont utilisés pour le groupement; un ticket sans service reçoit un scope isolé et n’est pas fusionné dans `UNSPECIFIED`. L’API conserve séparément la suggestion et l’affectation revue. `actor_ref` reste une valeur déclarée par le client, sans authentification.

## Isolation Forest runtime

Le modèle v1 historique reste inchangé. L’évaluation corrigée a produit un nouvel artefact exclusivement synthétique :

- Chemin hors dépôt : `D:\acss\tmp\acss-ch51-if-synthetic-v2-release-seed42-20261217.skops`
- SHA-256 : `c38d6fe3911ef31aa393be6e2af52f2c2cb6ca995a79fe79b06a28b9c6b3c513`
- Format : skops; allowlist stricte : `sklearn.tree._tree.Tree`.
- Schéma : `acss-window-features-v2`; ordre : ticket_count, high_priority_ratio, negative_sentiment_ratio, reopen_rate.
- Manifest : `docs/anomaly_detector_config_v2.json`, provenance synthétique, seed 42, contamination 0.04, revision source `6ee9467`, working tree dirty.

`IsolationForestRuntimeProvider.from_environment` échoue fermé sur chemin/hash/manifest/schema/provenance incompatibles. Le processeur peut appeler le vrai modèle chargé une fois par runtime worker; son état est distinct de l’inférence statistique. Le score brut n’est jamais exposé comme probabilité. En absence du candidat, les détecteurs statistiques restent disponibles et l’état IF est `UNAVAILABLE`. Le test synthétique d’intégration couvre le chemin runtime. Ce modèle ne constitue ni un candidat approuvé pour la production, ni un modèle évalué sur données ACSS.

## Benchmark anomalie v2 — synthétique uniquement

Le générateur `acss-anomaly-challenge-v2` produit 21 jours, 5 minutes, 4 services sur deux lanes, soit 24 192 fenêtres; 32 ont une couverture manquante et 1 123 sont des zéros valides. Il contient saisonnalité, pics brefs/soudains, dégradation graduelle, incidents soutenus/faible volume et incidents simultanés. Les partitions chronologiques par service sont train `[0,3023]`, validation `[3024,4233]`, test `[4234,6047]`. IF a été ajusté uniquement sur les 12 080 fenêtres train complètes. Seed 42; empreinte dataset `804f57afa25290796fc216b614f6d6098888aa45d2b8350ea49a34ddbd880fb5`; empreinte du code d’entraînement `411d5585527ac062afba6f70ff833d802f400a1c8b77cd63e21133c1d3db7d9e`.

Politique de développement gelée sur la validation : `COMBINED_IF_AND_EWMA`, choisie par meilleur F1 puis moins d’alertes fausses/jour puis nom. Cela n’est pas une quality gate métier.

| Politique, test tenu à l’écart | TP | FP | FN | TN | Precision | Recall | F1 | Faux alertes/service-jour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Quorum statistique | 39 | 188 | 82 | 6935 | .172 | .322 | .224 | 7.47 |
| Isolation Forest seul | 121 | 293 | 0 | 6830 | .292 | 1.000 | .452 | 11.65 |
| EWMA seul | 86 | 383 | 35 | 6740 | .183 | .711 | .292 | 15.23 |
| IF + EWMA | 86 | 25 | 35 | 7098 | .775 | .711 | .741 | .994 |

La politique combinée détecte 5 incidents sur 6 (83,3 %), en manque un; délai médian constaté zéro fenêtre parmi les incidents détectés. 81 fenêtres supplémentaires signalées se trouvent à l’intérieur des incidents détectés; ce sont des fenêtres de signal répétées, pas un décompte d’alertes externes. IF a PR-AUC=1 sur ce générateur artificiel, mais précision .292 et 11.65 fausses alarmes/jour : cela souligne que l’AUC synthétique n’est pas un indicateur métier. Les métriques v1 documentées plus bas/historiquement ne sont pas modifiées.

## Corrélation sémantique

`scripts/evaluate_correlation_challenge_v2.py` utilise 120 tickets synthétiques (20 groupes incidents et 40 distracteurs), split par groupe : train 48, validation 36, test 36. Embeddings locaux `intfloat/multilingual-e5-small`, révision `4a4cddf9cf6d77a61cc1c73f824ec2127773db85`, dimension 384; aucun téléchargement. Empreinte dataset `b8aea48ec6536793f2f9a489dee8262fdf11f1efd80cd9c51bb87d13bce73a97`. Les identifiants vérité-terrain servent seulement aux métriques et ne sont pas fournis au modèle.

| Méthode | Test P | R | F1 | FP / merges incorrects | ARI |
|---|---:|---:|---:|---:|---:|
| CORR-01 service + temps | .316 | 1.000 | .480 | 65 | .299 |
| CORR-02 seuil E5 .78 | .316 | 1.000 | .480 | 65 | .299 |
| CORR-03 DBSCAN cosine eps .22 | .316 | 1.000 | .480 | 65 | .299 |
| CORR-04 multisignal E5 + Jaccard | .400 | 1.000 | .571 | 45 | .299 |
| CORR-05 complete-link | .252 | 1.000 | .403 | 89 | .331 |

La revue du benchmark a corrigé l’évaluation CORR-03 : seuls les clusters DBSCAN comptent maintenant, sans union avec les suggestions par seuil. Le nouveau calcul conserve les chiffres observés. La faible précision provient principalement de la règle de fenêtre service/temps qui produit beaucoup de paires candidates et de l’ambiguïté sémantique entre tickets ayant vocabulaire/service proches. Zéro fuite cross-lane sur le benchmark n’établit pas une sécurité d’autorisation générale. **Le groupement opérationnel automatique demeure désactivé**; seules des suggestions peuvent être présentées à revue humaine.

## Worker et état de santé

`backend/app/services/anomaly_worker.py` expose `run_cycle` et `run_worker`; l’API ne lance pas de scheduler. Le worker n’est actif que par invocation explicite, polling configurable, lot borné (≤500), lock mono-processus par base, backfill plafonné, retries consécutifs bornés à trois et arrêt contrôlé après échecs répétés. `scripts/run_anomaly_worker.py --once` est prévu pour un cycle ponctuel; le mode récurrent exige `ACSS_ANOMALY_WORKER_ENABLED=true`. Les journaux de cycle sont agrégés.

La table `acss_anomaly_worker_heartbeat` stocke disponibilité, dernier succès, retard, durée, nombre d’événements, échecs, état IF et code diagnostique non sensible. `GET /api/v1/incidents/worker/status` présente `NOT_CONFIGURED`, `AVAILABLE`, `STALE` ou `FAILED`, avec TTL de trois intervalles (minimum 90 s). La page incidents rafraîchit cet état. Les tests valident le cycle idempotent, le heartbeat et ses défaillances, mais pas encore le scénario complet processus externe → redémarrage OS → reprise DB réelle; la persistance sur PostgreSQL et coordination distribuée restent non vérifiées.

## Incidents, alertes, API et revue

Les fenêtres détectées créent/actualisent des candidats d’incident `SUSPECTED` et des alertes in-app via la logique persistée du processeur. Les suggestions tickets sont séparées des relations confirmées. Le lien réel ne naît qu’après revue explicite; rejet et confirmation sont versionnés et lane-contrôlés. Le test vérifie le refus d’un lien/service incompatible et l’isolation de lane sur la récupération RAG. Les opérations de revue sont development-gated; l’authentification/autorisation par identité agent manque. Aucun appel de notification externe, fermeture de ticket à la résolution, authentification réelle ou garantie de concurrence multi-instance PostgreSQL n’est démontré.

Routes : POST `/api/v1/incidents/process` (opération manuelle contrôlée), GET `/api/v1/incidents`, PATCH `/{id}/review`, PATCH `/{id}/tickets/{ticket_id}/review`, GET `/alerts`, POST `/alerts/{id}/acknowledge`, POST `/{id}/knowledge/retrieve`, GET `/worker/status`.

## RAG incident

L’endpoint de retrieval réutilise `RagService.retrieve` et `KnowledgeRepository`, applique le lane de l’incident et ne génère aucun texte. Il retourne les identifiants/version du document et chunk, provenance, score et extrait de connaissance autorisée. Le contexte de ticket est limité aux liens déjà confirmés. La démonstration locale séparée a indexé des runbooks fictifs pour chaque lane dans un répertoire Qdrant/SQLite neuf sous `D:\acss\tmp\acss-ch51-rag-synthetic-20261217-a9b4d2`, et a récupéré le runbook attendu avec E5 réel. Aucun Ollama n’est nécessaire à la détection ou au retrieval. Ce résultat synthétique ne prouve pas l’autorisation d’une base documentaire réelle ni la qualité de réponses générées.

## MLflow isolé

`scripts/track_anomaly_challenge_v2.py` a créé un store SQLite neuf hors dépôt : `D:\acss\tmp\acss-ch51-mlflow-synthetic-v2-20261217-7c82d1`. Expérience `acss-ch51-anomaly-synthetic-v2`, ID 1; run `930c7a0244764721aec1ecb3c0b8403e`. 40 métriques; rapport agrégé, manifeste et candidat skops journalisés. Un artefact a été téléchargé du run isolé et son SHA-256 comparé avec succès. Aucun modèle enregistré au Registry ni alias/champion. Le store partagé/historique et DagsHub n’ont pas été utilisés.

## Frontend et migrations

La page `frontend/src/features/incidents/IncidentsPage.tsx` ajoute provenance de service, suggestions confirmables/rejetables, alertes et heartbeat worker. Il s’agit d’un workspace de développement, pas d’une console multi-rôle. Migration additive `0005_anomaly_coverage_service` crée scopes, couverture, heartbeat, suggestions et ajoute les colonnes correspondantes. Les migrations ont seulement été testées sur bases SQLite isolées quand indiqué par les tests; aucune base utilisateur ni PostgreSQL n’a été migrée.

## Scénarios A–N et démonstrations vérifiées

| Scénario | État de preuve dans cette exécution |
|---|---|
| A VPN interne / B billing externe | Couvert comme fenêtres/services du benchmark synthétique; pas démontré par flux complet API-worker-alert. |
| C pic saisonnier / D dégradation graduelle / E incidents simultanés | Présents dans le générateur v2; métriques agrégées calculées. |
| F corrélation multilingue | Benchmark E5 réel exécuté; précision tenue à l’écart faible, pas de groupement automatique. |
| G doublons/événements tardifs | Tests d’intégration processeur présents/exécutés. |
| H historique insuffisant | États de fenêtre/test processeur couvert. |
| I IF indisponible | Test d’état indisponible et fallback statistique présent. |
| J tentative inter-lane | Tests d’isolation et route retrieval sans fuite présents. |
| K déduplication alerte | Comportement persistant testé via traitement idempotent; pas de notification externe. |
| L revue humaine | Tests API de revue exécutés; identité réelle absente. |
| M retrieval incident | Démo locale E5/Qdrant sur knowledge synthétique isolée; route API testée avec fake. |
| N redémarrage worker | Réexécution de cycles idempotents testée; redémarrage réel du processus/application non démontré. |

Ainsi, « scénario couvert par un test » n’équivaut pas à une démonstration opérationnelle A–N complète.

## Performances mesurées

- IF synthétique : ajustement 12 080 lignes CPU environ 0.260 s (sur le benchmark du 17-12-2026).
- E5 sur 120 textes synthétiques CPU : total mesuré environ 7.778 s (soit ~64.8 ms/texte en moyenne pour cet appel; pas un p95).
- Retrieval RAG E5/Qdrant isolé : environ 34.5 ms et 37.1 ms sur les deux requêtes synthétiques exécutées.
- Les mesures ne constituent pas une mesure de capacité de production; latence DB/worker/API complète non établie.

## Tests et validations

- Tests ciblés après ajout heartbeat: `tests/unit/test_anomaly_detection_core.py`, `tests/unit/test_anomaly_service_taxonomy.py`, `tests/integration/test_anomaly_event_processing.py`, `tests/integration/test_anomaly_incident_api.py`, `tests/integration/test_anomaly_worker.py` : **29 passed**. Après pytest, le nettoyage de répertoire temporaire Windows a émis `PermissionError [WinError 5]` dans le callback atexit; le processus de test lui-même s’est terminé avec succès.
- Les runs benchmark v2 et tracking isolé sont consignés ci-dessus. La réévaluation corrélation après correction CORR-03 a été exécutée avec cache E5 local en mode hors ligne.
- Les validations globales (full backend, full frontend, Ruff global, compileall, pip check, OpenAPI, Alembic head et diff checks) sont à exécuter avant de considérer le patch stabilisé; aucun statut n’est revendiqué ici pour celles non exécutées.
- Docker/PostgreSQL : non testés dans cette phase; aucune validation d’infrastructure n’est revendiquée.

## Validation finale Chapter 51 — 17 décembre 2026

La validation complète a été relancée sur le working tree courant. Résultats : suite backend `652 passed, 2 skipped, 42 warnings` en 249,48 s; tests anomalies ciblés `30 passed`; frontend `20 tests passed`, build et lint réussis; test navigateur local `8 passed`; Ruff sur les sources Python (`ai_engine backend mlops scripts tests`) réussi; compileall, `pip check`, génération OpenAPI (35 routes) réussis. Une base SQLite neuve a été migrée jusqu’à `0005_anomaly_coverage_service`.

Ruff à la racine reste en échec à cause de 9 problèmes de notebooks (dont plusieurs fichiers notebook vides ou JSON invalide). Les 10 constats du script de démonstration Chapter 51 ont été corrigés, et le périmètre Python est maintenant propre. Les notebooks n’ont pas été modifiés.

Docker Compose parse avec succès, mais l’Engine reste inaccessible : refus d’accès au named pipe `npipe:////./pipe/docker_engine`; `com.docker.service` est arrêté et les diagnostics WSL répondent `E_ACCESSDENIED`. Le port PostgreSQL local accepte TCP mais l’authentification sans secret échoue (`fe_sendauth: no password supplied`). Aucun secret n’a été consulté. Par conséquent, aucun conteneur, volume, base PostgreSQL ou worker processus réel n’a été démarré ou modifié. PostgreSQL, les migrations PostgreSQL et le redémarrage worker restent bloqués.

Le benchmark anomalie synthétique v2 reproduit l’empreinte `804f57afa25290796fc216b614f6d6098888aa45d2b8350ea49a34ddbd880fb5`, le choix validation `COMBINED_IF_AND_EWMA` et le test held-out : précision 0,7748, rappel 0,7107, F1 0,7414; 5 incidents détectés sur 6. Le benchmark corrélation hors ligne reproduit CORR-03 à précision 0,316, rappel 1,0, F1 0,480 et 65 merges incorrects. Le regroupement automatique demeure désactivé.

La matrice détaillée des scénarios A–N et les commandes/résultats vérifiés figurent dans [`docs/operations/chapter51-validation/`](operations/chapter51-validation/). A–E restent `NOT_RUN` comme scénarios spécifiques de bout en bout; les autres états sont limités à leur périmètre synthétique/SQLite indiqué dans la matrice. Le redémarrage réel N est `BLOCKED` par l’indisponibilité Docker/PostgreSQL.

**Statut final Chapter 51 : PARTIALLY_COMPLETE. Production readiness : BLOCKED. Chapter 52 : NOT_STARTED.**

## Limites et blocages

1. Les jeux de benchmark sont synthétiques et petits; ils ne donnent aucun seuil métier.
2. La corrélation est à faible précision et automatique reste désactivée.
3. Les conditions de collecte externe ne sont pas observées; coverage n’est qu’un état de la table ACSS.
4. `actor_ref` n’est pas une identité authentifiée; production reste fail-closed.
5. Le worker mono-processus utilise un lock local; aucun ordonnancement durable/distribué ni test réel de reprise PostgreSQL.
6. Pas de base de connaissances d’entreprise autorisée; RAG démontré uniquement sur runbooks synthétiques.
7. Pas de validation Docker/PostgreSQL ni application de migration existante.
8. Aucun seuil, politique de sévérité ou modèle synthétique n’est approuvé pour production.
9. Scénarios A–N complets et full regression finale encore à établir.

**Décision : PARTIALLY_COMPLETE.** Le cœur de développement chapitre 51 a été sensiblement complété, mais la Definition of Done demandant toutes les démonstrations et la full regression n’est pas satisfaite. Production readiness : **BLOCKED**. Chapitre 52 n’est pas commencé.

## Mise à jour après résolution partielle des bloqueurs

Docker Desktop est maintenant joignable via le contexte `desktop-linux` depuis la commande diagnostique autorisée. Les conteneurs ACSS existants `backend`, `mlflow` et `mlflow-db` étaient healthy; ils n’ont pas été redémarrés ni modifiés. Les volumes MLflow historiques ont été inspectés en lecture seule et laissés intacts.

Une base PostgreSQL temporaire Chapter 51, avec répertoire de données dédié sous `D:\\acss\\tmp`, a été créée depuis l’image locale PostgreSQL 16. La migration `0004_anomaly_incidents` → `0005_anomaly_coverage_service` et les vérifications de schéma PostgreSQL ont réussi. Aucun test ni écriture n’a ciblé la base historique MLflow.

Cette intégration a découvert deux défauts corrigés : le worker pouvait tenter une couverture avant l’activation d’un scope dont l’instant n’était pas aligné sur la fenêtre; le processeur comparait une colonne JSON à `{}`, expression non portable sur PostgreSQL. Le worker avance maintenant à la première fenêtre complète autorisée et le processeur sélectionne les fenêtres `OPEN_WINDOW` par statut. **31 tests ciblés SQLite worker/événements/API/anomalies ont ensuite réussi.**

Un smoke test PostgreSQL a exécuté deux processus OS séparés (`scripts/run_anomaly_worker.py --once`), PID 27904 puis 41336. Le premier a traité 80 événements synthétiques; après vieillissement artificiel du heartbeat de 600 secondes et ajout de deux événements, le second a traité 82 événements cumulés et rétabli l’état `AVAILABLE`. Aucun incident ni aucune alerte n’a été créé dans ce jeu d’essai; l’idempotence incident/alerte pendant ce redémarrage n’est donc pas démontrée. Le test complet du processus N reste **BLOCKED/incomplet**.

La suite backend complète a été interrompue à la demande de l’utilisateur après le démarrage d’une nouvelle exécution; elle ne fournit pas de résultat final. Ne pas réutiliser les résultats antérieurs comme validation après les correctifs PostgreSQL.

Le statut demeure **PARTIALLY_COMPLETE** : les scénarios A–E n’ont toujours pas leurs assertions opérationnelles dédiées, et N n’a pas démontré persistance incident/alerte et statut API pendant l’arrêt. Production readiness reste **BLOCKED**; Chapter 52 reste **NOT_STARTED**. Le journal détaillé est dans [`docs/operations/chapter51-validation/validation_record.md`](operations/chapter51-validation/validation_record.md).
