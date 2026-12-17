# Chapter 37 — Observabilité et monitoring du modèle

## Statut et périmètre

Cette couche observe le serving FastAPI local. Elle ne valide pas la qualité métier d'un modèle et n'implémente ni détection de dérive ni collecte de labels de référence. Le classifier synthétique de développement reste un placeholder ; aucune affirmation de serving réel n'est faite par ce chapitre.

## Architecture

```mermaid
flowchart LR
    HTTP[FastAPI request] --> MW[ObservabilityMiddleware]
    MW -->|route, méthode, statut, durée| RT[MonitoringRuntime]
    AI[ClassificationService] -->|version réelle, label allowlisté, durée| RC[MonitoringRequestContext]
    RC --> MW
    RT --> MC[MetricsCollector]
    RT --> Q[Queue bornée]
    Q --> WR[Thread writer]
    WR --> DB[(SQLite agrégé dédié)]
    API[Monitoring API] --> MC
    API --> DB
```

backend/app/main.py démarre et arrête le runtime dans le lifespan FastAPI, installe le middleware et monte le router /api/v1/monitoring. Le service de classification et son contrat HTTP ne sont pas remplacés.

## Collecte et métriques

ObservabilityMiddleware est un middleware ASGI : il mesure le temps monotone, observe le statut HTTP et lit le modèle de route route.path. Il ne lit ni les corps, ni les headers. Les routes inconnues sont regroupées sous /unmatched ; méthodes hors allowlist deviennent OTHER. Les annulations sont comptées avec le statut synthétique 499 et CLIENT_DISCONNECT ; les exceptions non interceptées sont comptées en 5xx puis propagées.

MetricsCollector utilise un verrou, des compteurs depuis le démarrage et un échantillon de latences borné (5 000 observations par défaut, fenêtre glissante de 900 secondes). Les percentiles p50/p95/p99 suivent la méthode nearest-rank sur les observations encore dans cette fenêtre. Sans observation, la latence vaut null. Le taux d'erreur des requêtes compte tous les statuts HTTP >= 400, y compris les 4xx.

Les statistiques du modèle sont indexées par le nom et la version reportés par le résultat réellement utilisé par ClassificationService, et non par une version supposée depuis une configuration. Seules les classes de SUPPORTED_LABELS sont conservées. Le nombre de versions en mémoire est plafonné à 32. Le chargement du modèle est mesuré au démarrage et séparé des requêtes de prédiction.

## Persistance

MonitoringRuntime pousse des événements contenant uniquement des dimensions contrôlées et des sommes de compteurs dans une queue bornée de 10 000 éléments. Un thread effectue des écritures groupées. La queue pleine incrémente un compteur de pertes ; une erreur de stockage fait passer le monitoring en état dégradé sans faire échouer la classification. Les logs du worker exposent uniquement le type d'exception.

SQLiteMonitoringStore écrit des agrégats par minute dans .monitoring/acss-monitoring.sqlite3 par défaut, configurable avec ACSS_MONITORING_DB. Le chemin mlflow.db est explicitement refusé. Les tests remplacent le chemin par une base temporaire. Les compteurs en mémoire repartent de zéro après redémarrage ; les agrégats SQLite restent lisibles. La latence historique persistée comprend sommes et nombres, donc permet une moyenne, mais pas les percentiles historiques. Les percentiles exposés sont uniquement ceux de la fenêtre mémoire du processus courant.

Il n'existe pas encore de politique automatique de rétention : le nombre de lignes persistées peut croître dans le temps. Les filtres temporels et limites API bornent les lectures, pas la taille physique de la base.

## API de monitoring

Toutes les réponses ont des schémas Pydantic stricts (extra=forbid) et ne présentent que des agrégats :

| Endpoint | Contenu |
|---|---|
| GET /api/v1/monitoring/summary | Compteurs depuis le démarrage, latences glissantes, chargement du modèle, état de stockage et compteurs par modèle |
| GET /api/v1/monitoring/requests | Agrégats historiques par route, méthode et statut |
| GET /api/v1/monitoring/latency | Latence glissante en mémoire et agrégats historiques des requêtes |
| GET /api/v1/monitoring/models | Versions, chargements, prédictions et classes observées |
| GET /api/v1/monitoring/predictions | Comptes par classe et volumes par minute/version |
| GET /api/v1/monitoring/errors | Types/statuts/route agrégés et compteurs courants |
| GET /api/v1/monitoring/health | État du stockage monitoring et readiness du classifier |

Les filtres since_minutes et limit sont bornés. Si le stockage est indisponible, les endpoints retournent des listes historiques vides et indiquent l'état dégradé ; le résumé en mémoire reste disponible. /health, /health/live, /ready et /health/ready conservent leur sémantique existante : liveness du processus contre readiness du classifier.

## Protection des données

Aucun ticket, corps HTTP, header, token, identifiant de ticket, réponse de classification complète ou stack trace n'est persisté par cette couche. Les logs d'erreurs de monitoring contiennent le type d'erreur seulement. Les valeurs de modèle/version sont limitées par validation de caractères/longueur, et les labels sont allowlistés. Cela réduit le risque de fuite par les dimensions de monitoring, sans constituer une garantie générale d'anonymisation de l'application.

## Concepts à distinguer

- **Observability** : signaux techniques (requêtes, latences, statuts, erreurs) permettant de comprendre le fonctionnement du service.
- **Model monitoring** : suivi de l'état de chargement, de la version et des volumes de prédictions.
- **Model performance** : qualité prédictive comparée à des labels de référence fiables ; non calculée ici.
- **Data drift** : changement de distribution des entrées au fil du temps ; non calculé ici, et les entrées ne sont pas conservées.
- **Concept drift** : changement de la relation entre entrées et labels ; non mesurable sans labels de référence et absent de cette implémentation.

Une distribution de classes prédites est un signal de volume, jamais une mesure d'accuracy, de précision, de rappel ou de F1.

## Tests

Les tests synthétiques couvrent le collecteur, percentiles/fenêtre bornée, capacité versions, stockage et filtrage SQLite, refus du chemin MLflow, redémarrage, dégradation, middleware (statuts et annulation), endpoints HTTP et absence de payload dans le schéma/base. Ils utilisent des stores temporaires et aucun dataset, modèle ou service externe.

Commande ciblée :

```powershell
.\\.venv\\Scripts\\python.exe -m pytest -q tests\\unit\\test_monitoring_metrics.py tests\\unit\\test_monitoring_storage.py tests\\unit\\test_monitoring_middleware.py tests\\integration\\test_monitoring_api.py
```

## Configuration et limites

- ACSS_MONITORING_DB : chemin du fichier SQLite dédié (facultatif).
- Queue persistante : capacité maximale de 10 000 événements, avec pertes comptabilisées en cas de saturation.
- Les compteurs en mémoire sont propres au processus ; avec plusieurs workers, ils ne sont pas fusionnés. SQLite agrège les événements des processus qui partagent le fichier, sous les limites de concurrence SQLite.
- Les endpoints ne sont pas protégés par authentification dans cette implémentation ; leur exposition doit rester conforme aux contrôles d'accès de l'environnement de déploiement.
- Pas de rétention automatique, alerting, dashboard, drift detection, collecte de labels, ni métrique de qualité en production.
- Aucun test Docker/PostgreSQL, DagsHub, MLflow distant, modèle Chapter 29 ou modèle réel n'a été nécessaire.

## Préparation du Chapter 38 — Production Reliability

Le travail suivant pourra traiter les sondes de disponibilité, les timeouts et budgets de latence, l'arrêt/drain propre du worker, la rétention des agrégats, les limites multi-processus, la politique d'accès aux endpoints de monitoring et les tests de charge. Aucune de ces évolutions n'est implémentée ici.
