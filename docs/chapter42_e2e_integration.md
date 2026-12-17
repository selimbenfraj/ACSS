# Chapter 42 — Intégration E2E frontend/backend

## Architecture réelle

```mermaid
flowchart LR
  Browser[React + TypeScript] -->|JSON /api/v1/ai/classify| API[FastAPI]
  Browser -->|health + monitoring aggregates| API
  API --> Input[ClassificationRequest validation]
  Input --> Service[ClassificationService]
  Service --> Dev[Dummy development-only classifier]
  Service --> Output[ClassificationResponse validation]
  API --> Metrics[Aggregate monitoring runtime]
  Browser -->|Monitoring key in memory| Protected[Protected monitoring endpoints]
  Protected --> Metrics
```

`frontend/src/services/apiClient.ts` centralise l'origine `VITE_API_BASE_URL`, les requêtes JSON, le délai maximal de 12 secondes, l'annulation par `AbortSignal` et les erreurs HTTP. Une réponse de classification est contrôlée à l'exécution (`label`, `confidence` finie dans `[0,1]`, `model_name`, `model_version`) avant affichage. Les détails serveur arbitraires ne sont pas réaffichés dans l'interface.

`ClassificationPage` appelle `POST /api/v1/ai/classify` avec `{ "text": "..." }`. Elle bloque les soumissions vides et les doubles soumissions, limite l'entrée à 10 000 caractères comme le schéma backend, permet l'annulation, et affiche le résultat retourné par l'API. `acss-synthetic-dummy` est explicitement présenté comme fictif et limité au développement; son label `Incident` et sa confiance `0.5` ne sont pas des prédictions métier.

Le backend garde le `ClassificationService` existant comme orchestration unique. `backend/app/main.py` expose `/health/live` et `/ready`; la readiness reflète le service configuré et ne signifie pas approbation de production. Les routes `/api/v1/monitoring/*` utilisent la clé `X-ACSS-Monitoring-Key` lorsqu'elle est configurée. Le frontend garde cette valeur dans le contexte React et dans la mémoire du client API seulement; aucun stockage navigateur n'est utilisé.

## Contrats utilisés

| Appel | Requête | Réponse consommée |
| --- | --- | --- |
| `POST /api/v1/ai/classify` | `{text: string}` | `{label, confidence, model_name, model_version}` |
| `GET /health/live` | aucune | `{status: "live"}` |
| `GET /ready` | aucune | `{status: "ready"}` ou HTTP 503 |
| `GET /api/v1/monitoring/summary` | clé optionnelle/configurée | compteurs agrégés du processus |
| `GET /api/v1/monitoring/requests` | clé + fenêtre/limite | agrégats par endpoint, méthode et statut |
| `GET /api/v1/monitoring/latency` | clé + fenêtre/limite | latences agrégées |
| `GET /api/v1/monitoring/models` | clé + fenêtre/limite | agrégats par modèle/version |
| `GET /api/v1/monitoring/predictions` | clé + fenêtre/limite | distributions et timeline agrégées |
| `GET /api/v1/monitoring/errors` | clé + fenêtre/limite | erreurs agrégées |
| `GET /api/v1/monitoring/health` | clé | état stockage/modèle |

Les interfaces TypeScript sont dans `frontend/src/types/api.ts`; les routes et modèles FastAPI sont dans `backend/app/api/v1/`, `backend/app/schemas/` et `backend/app/main.py`. Une réponse 401/403 est signalée comme refus d'accès. Les données de tickets, corps de requêtes et valeurs de confiance ne font pas partie des agrégats de monitoring.

## Démarrage local reproductible — PowerShell

Depuis deux terminaux, à la racine `D:\acss\ACSS` :

**Terminal backend**

```powershell
$env:ACSS_ENVIRONMENT = "development"
$env:ACSS_CLASSIFIER_MODE = "development"
$env:ACSS_CORS_ALLOWED_ORIGINS = "http://localhost:5173"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Le mode development est un dummy de câblage uniquement. Il ne charge aucun modèle réel et renvoie une sortie fictive. Les métriques de monitoring sont stockées dans le chemin local configuré par `ACSS_MONITORING_DB`, par défaut `.monitoring/acss-monitoring.sqlite3`; seuls les agrégats sont enregistrés.

**Terminal frontend**

```powershell
Set-Location frontend
npm ci
if (-not (Test-Path .env.local)) { Copy-Item .env.example .env.local }
npm run dev -- --host 127.0.0.1 --port 5173
```

`frontend/.env.example` configure `VITE_API_BASE_URL=http://localhost:8000`. Ouvrir <http://localhost:5173>, puis choisir **Classify ticket**. Le backend doit retourner la réponse de développement fictive et l'interface doit l'identifier comme telle. Vérifier séparément <http://localhost:8000/health/live> et <http://localhost:8000/ready>.

En développement local sans `ACSS_MONITORING_API_KEY`, les endpoints monitoring ne demandent pas de clé. Pour tester l'authentification, configurer une clé de développement non réutilisée sur le backend et saisir la même valeur dans **Settings**. La clé de test de ce chapitre est synthétique; ne pas la réutiliser hors tests.

## Tests

Depuis `frontend/` :

```powershell
npm ci
npm run build
npm run test
npm run lint
npm run test:e2e
```

`npm run test:e2e` démarre automatiquement un FastAPI development-only et Vite sur des ports libres, utilise une base SQLite de monitoring unique sous le répertoire temporaire du système, exécute Playwright, puis arrête les deux processus lancés par le runner. Il ne lit aucune donnée ACSS, n'entraîne aucun estimateur, ne contacte aucun MLflow/DagsHub et n'accède à aucun service distant. Sur Windows, Playwright utilise Chrome déjà installé; sur un environnement sans Chrome, installer Chromium Playwright (`npx playwright install chromium`) avant la suite E2E.

Les tests E2E couvrent le chargement et la navigation, une classification HTTP réelle contre le backend dummy, une erreur API contrôlée, un endpoint indisponible simulé, une vraie réponse 401 de monitoring, une réponse 403 contrôlée, l'authentification en mémoire, les états vides et la santé réelle du backend. Les réponses monitoring utilisées pour l'état vide et les réponses 403/503 sont des fixtures synthétiques contrôlées; elles ne sont pas des mesures réelles.

## Limites connues

- Aucun modèle ML réel n'est activé ou certifié pour servir des prédictions dans cette validation.
- Les E2E valident l'API FastAPI en mode development, pas Docker, PostgreSQL, MLflow Registry ni un déploiement de production.
- La réponse 403 est simulée dans le navigateur, car le backend actuel fournit une authentification par clé avec refus 401, sans rôles ni autorisations qui produiraient 403.
- Les tests ne valident ni calibration de confiance ni qualité métier.
- La configuration CORS doit lister explicitement l'origine frontend si frontend et backend utilisent des ports distincts.
