# Chapter 40 — Intégration finale et validation end-to-end

## Statut

Le backend est prêt pour l'intégration du frontend au niveau du contrat API et
des tests automatisés synthétiques. Cela ne valide ni un modèle métier en
production, ni le déploiement Docker local. Aucun champion de production n'a été
confirmé. La validation runtime Docker reste reportée : Compose ne démarre pas
PostgreSQL/MLflow tant que le secret existant `MLFLOW_DB_PASSWORD` n'est pas
disponible pour authentifier la base PostgreSQL conservée.

Les tests de ce chapitre n'utilisent que des valeurs synthétiques, des doubles
de classifier et des bases SQLite temporaires. Ils ne chargent aucun CSV, ne
téléchargent aucun modèle et ne contactent pas de service distant.

## Architecture et responsabilités

```mermaid
flowchart LR
    Client[Frontend / client HTTP] --> Schema[ClassificationRequest]
    Schema --> API[POST /api/v1/ai/classify]
    API --> Service[ClassificationService unique]
    Service --> Classifier[Classifier contract]
    Classifier --> PII[PIIAnonymizer dans le pipeline sklearn de confiance]
    PII --> Vectorizer[TF-IDF / preprocessing du pipeline]
    Vectorizer --> Estimator[Classifieur]
    Estimator --> Service
    Service --> Response[ClassificationResponse]
    API --> Context[MonitoringRequestContext]
    Middleware[ObservabilityMiddleware] --> Runtime[MonitoringRuntime]
    Context --> Middleware
    Runtime --> Collector[MetricsCollector]
    Runtime --> Queue[Queue bornée / writer]
    Queue --> SQLite[(SQLite agrégé dédié)]
    MonitorAPI[API monitoring protégée par clé configurée] --> Runtime
```

`backend/app/main.py` possède le lifespan FastAPI et ne crée qu'un
`ClassificationService` par processus. `backend/app/services/model_lifecycle.py`
résout explicitement le mode et construit l'adaptateur. En mode `development`,
le `SyntheticClassifier` reste un placeholder qui renvoie toujours une classe
et une confiance fictive de `0.5`. En mode `mlflow`, le loader Chapter 31/35
doit valider le modèle champion et son pipeline complet ; une erreur interrompt
le démarrage, sans fallback dummy.

Pour un pipeline réel, l'anonymisation est exécutée par `PIIAnonymizer` dans le
pipeline sklearn chargé et validé par le resolver MLflow. L'API ne transforme
pas séparément le texte avant l'adaptateur, ce qui évite une divergence entre
entraînement et inférence. Le dummy de développement ne prédit pas à partir du
texte et ne constitue pas un test de qualité du modèle.

## Cycle d'une requête

1. FastAPI valide le JSON contre `ClassificationRequest` (`text` obligatoire,
   longueur maximale de 10 000 caractères, champs supplémentaires interdits).
2. Pour le modèle réel, le pipeline chargé exécute le prétraitement PII, puis
   la vectorisation et l'estimateur. `ClassificationService` valide le label et
   la confiance dans `[0, 1]`.
3. `ClassificationResponse` expose uniquement `label`, `confidence`,
   `model_name` et `model_version`.
4. La route ajoute des annotations agrégées à l'état de requête. Le middleware
   mesure le chemin de route (template), la méthode, le statut et la durée ; il
   ne lit ni le corps entrant ni le corps de réponse.
5. `MonitoringRuntime` envoie des agrégats à SQLite via une file bornée. Une
   panne de persistance dégrade le monitoring, mais ne fait pas échouer une
   classification valide.

Les réponses de validation de `/api/v1/ai/classify` sont volontairement
génériques (`422`, `{"detail":"Invalid classification request"}`) afin que
Pydantic ne renvoie pas la valeur rejetée, qui peut contenir du texte de ticket.
Les autres contrats FastAPI ne sont pas modifiés.

## Contrats API

### Classification

`POST /api/v1/ai/classify`

Requête :

```json
{"text": "Description synthétique du ticket"}
```

Réponse `200` :

```json
{
  "label": "Incident",
  "confidence": 0.5,
  "model_name": "acss-synthetic-dummy",
  "model_version": "0.0.0-dummy"
}
```

Ces valeurs illustrent le dummy de développement et ne sont pas des scores de
modèle. Les erreurs principales sont : `422` pour une requête invalide, `503`
si le service est indisponible ou non prêt, et `502` si le classifier produit
une sortie qui ne respecte pas son contrat. Les erreurs n'incluent pas le texte
ni les détails d'exception du modèle.

### Santé et readiness

| Route | Réponse attendue | Sens |
|---|---|---|
| `GET /health/live` et `GET /health` | `200`, `{"status":"live"}` | Processus actif, sans garantir le modèle |
| `GET /ready` et `GET /health/ready` | `200` si chargé, sinon `503` | Readiness du classifier configuré |

En mode MLflow, une configuration champion absente, un modèle non approuvé ou
un artefact invalide empêche le démarrage. La liveness n'est pas un signal de
disponibilité du modèle.

### Monitoring

Les routes sous `/api/v1/monitoring/` exposent uniquement des compteurs et
agrégats (`summary`, `requests`, `latency`, `models`, `predictions`, `errors`,
`health`). Si `ACSS_MONITORING_API_KEY` est configurée, elles nécessitent
`X-ACSS-Monitoring-Key`; en `staging` et `production`, cette clé est obligatoire
et doit contenir au moins 32 caractères. Liveness et readiness restent
publiques pour les sondes. En développement sans clé, les endpoints de
monitoring sont accessibles au processus local ; ne publiez pas ce mode sur un
réseau non fiable.

Le frontend consomme l'API ACSS seulement ; il ne doit jamais se connecter
directement au serveur ou au Registry MLflow.

## Configuration consolidée

`backend/app/config.py::ACSSSettings` lit et valide la configuration du
processus sans imprimer les secrets. `main.py` capture les paramètres pour le
lifespan ; le même objet configure le lifecycle du modèle et le stockage du
monitoring. `mlops/mlflow/config.py::MlflowConfig` reste la source canonique du
tracking URI MLflow afin d'éviter une deuxième configuration MLflow.

| Variable | Rôle | Valeur par défaut / règle |
|---|---|---|
| `ACSS_ENVIRONMENT` | `development`, `test`, `staging`, `production` | Dev par défaut ; prod si mode mlflow |
| `ACSS_CLASSIFIER_MODE` | Sélection du classifier | `development` ou `mlflow`; aucun fallback |
| `ACSS_MODEL_NAME` | Registered Model explicite | Requis en mode mlflow |
| `ACSS_MODEL_VERSION` / `ACSS_MODEL_ALIAS` | Sélection immuable/configurée | Exactement un ; alias autorisé: `champion` |
| `MLFLOW_TRACKING_URI` | Backend client MLflow | Géré par `MlflowConfig`, local par défaut |
| `ACSS_MONITORING_API_KEY` | Authentification monitoring | Facultative en dev/test, obligatoire en staging/prod |
| `ACSS_MONITORING_DB` | SQLite d'agrégats | `.monitoring/acss-monitoring.sqlite3` |
| `ACSS_MONITORING_BUSY_TIMEOUT_MS` | Attente SQLite | 5000; de 1 à 30000 |
| `ACSS_MONITORING_RETENTION_DAYS` | Rétention | 0 (désactivée); de 0 à 36500 |
| `ACSS_MONITORING_RETENTION_BATCH_SIZE` | Taille de nettoyage | 1000; de 1 à 10000 |
| `ACSS_MONITORING_SHUTDOWN_TIMEOUT_SECONDS` | Drain du writer | 10; de 0 à 60 |
| `ACSS_CORS_ALLOWED_ORIGINS` | Origines frontend, séparées par virgules | Vide = aucun accès cross-origin ; jamais `*` |

Les erreurs de configuration nomment la variable concernée mais ne réaffichent
pas ses valeurs. Le mot de passe PostgreSQL n'est pas lu par la configuration
FastAPI et `.env` n'est pas modifié par ce chapitre.

## CORS et OpenAPI

`create_app()` configure CORS avec une liste explicite d'origines HTTP(S), les
méthodes API courantes et les seuls headers `Authorization`, `Content-Type` et
`X-ACSS-Monitoring-Key`. Les credentials navigateur sont désactivés. Une liste
vide désactive les origines cross-origin ; le wildcard `*` est refusé.
`/openapi.json` et `/docs` décrivent le request/response de classification et
les routes de santé/monitoring. Les schémas Pydantic existants restent la source
de vérité des payloads.

Exemple pour un frontend local (à configurer dans l'environnement du processus,
pas dans ce dépôt) :

```powershell
$env:ACSS_CORS_ALLOWED_ORIGINS = "http://localhost:3000"
```

## Sécurité et limites

- Aucun texte brut, corps HTTP, token, header d'authentification ou exemple de
  prédiction n'est persisté dans les agrégats.
- Les logs utilisent des catégories d'erreurs et des identités de modèle ; ils
  n'incluent pas les textes ou les messages d'exception du classifier.
- La protection PII couvre les règles déterministes existantes. Elle n'est pas
  une garantie d'anonymisation complète, notamment pour les noms, organisations
  et identifiants métier non pris en charge.
- Les percentiles historiques ne sont pas fournis par SQLite; les percentiles
  de latence restent limités à la fenêtre mémoire du processus.
- Aucun classifier de production ou champion n'est confirmé.
- Le démarrage de PostgreSQL/MLflow et la persistance du volume monitoring dans
  Docker n'ont pas été validés dans Chapter 40 ; le secret d'authentification
  existant de PostgreSQL reste à restaurer avant le test runtime.
- DagsHub distant et dashboard frontend ne sont pas configurés/implémentés.

## Tests

Les tests d'intégration Chapter 40 utilisent `TestClient`, des doubles
synthétiques, l'anonymiseur existant et SQLite temporaire. Ils couvrent la
réponse nominale, les entrées rejetées (dont la non-réflexion du contenu), les
erreurs classifier/chargement, la configuration MLflow fail-closed, la panne de
stockage, les agrégats sans PII, l'authentification monitoring, la liveness,
readiness, OpenAPI et CORS. Les tests n'attestent ni la qualité métier du dummy,
ni le chargement d'un champion réel.
