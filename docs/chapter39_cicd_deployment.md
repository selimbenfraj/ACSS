# Chapter 39 — CI/CD & déploiement contrôlé

## Sommaire

- [Architecture](#architecture)
- [Image Backend](#image-backend)
- [Compose et services](#compose-et-services)
- [Dépendances runtime](#dépendances-runtime)
- [Healthchecks](#healthchecks)
- [CI GitHub Actions](#ci-github-actions)
- [CD manuel et approbations](#cd-manuel-et-approbations)
- [Versionnement et traçabilité](#versionnement-et-traçabilité)
- [Environnements et secrets](#environnements-et-secrets)
- [Déploiement et rollback](#déploiement-et-rollback)
- [Commandes locales](#commandes-locales)
- [Validation et limites](#validation-et-limites)

## Architecture

La CI et le CD sont séparés. La CI valide les changements sur `Aziz`, `main` et
les pull requests vers `main`. Elle ne publie aucune image. Le CD ne démarre que
sur `workflow_dispatch`, attend une protection GitHub Environment avec reviewers,
vérifie un run CI réussi pour le SHA demandé et utilise un runner dédié
`self-hosted, acss-deployment`. Il n'existe pas de cible cloud configurée dans
le repository.

```mermaid
flowchart LR
  Dev[Développeur] --> Git[Git: Aziz / main / PR]
  Git --> CI[GitHub Actions CI]
  CI --> Q[Qualité + dépendances]
  CI --> T[Tests unitaires et intégration]
  CI --> MV[Validation Classification / MLOps]
  CI --> Build[Build Backend sans push]
  Build --> Smoke[Utilisateur + readiness + healthcheck]
  Human[Déclenchement manuel + reviewers] --> CD[Workflow CD]
  CI -->|SHA validé| CD
  CD --> Gate[Validation configuration et image]
  Gate --> Compose[Docker Compose: service backend uniquement]
  Compose --> Ready[Readiness vérifiée]
  Ready -->|échec| Rollback[Image précédente si disponible]
```

Le workflow `model_validation.yml` est réutilisable depuis `ci.yml` et peut aussi
être lancé manuellement. Cela évite deux workflows `push` qui répètent les mêmes
tests de classification et de serving.

## Image Backend

`backend/Dockerfile` est un build multi-stage Python 3.11 :

1. Le stage `builder` installe les dépendances runtime dans `/opt/venv`.
2. Le stage `runtime` copie uniquement le venv et les modules Python nécessaires
   au backend, au pipeline de classification et au resolver MLflow.
3. Le processus tourne avec l'UID/GID non-root `10001:10001`, expose le port
   `8000` et reçoit `SIGTERM`.

Le contexte est fermé par `.dockerignore` (deny by default). Les sources requises
sont réincluses explicitement. `.env`, jeux de données, checkpoints, modèles,
stores MLflow, environnements virtuels, notebooks et caches ne font pas partie du
contexte autorisé. Le Dockerfile ne copie pas ces éléments.

Le processus Uvicorn utilise une commande exec et une période d'arrêt supérieure
au délai maximal d'arrêt du worker de monitoring (60 secondes). Compose accorde
75 secondes avant arrêt forcé.

## Compose et services

Le fichier Compose conserve `mlflow-db`, `mlflow`, les volumes existants
`mlflow_db_data` et `mlflow_artifacts`, ainsi que le secret PostgreSQL existant.
Le nouveau service `backend` :

- se construit depuis le contexte racine avec `backend/Dockerfile` ;
- dépend du healthcheck MLflow, sans exposer PostgreSQL ;
- publie l'API uniquement sur `127.0.0.1:${ACSS_BACKEND_PORT:-8000}` ;
- utilise `http://mlflow:5000` dans le réseau Compose, jamais `localhost` pour
  joindre le conteneur MLflow ;
- conserve les agrégats monitoring dans un nouveau volume nommé
  `monitoring_data` ;
- ne partage pas le volume SQLite de MLflow.

Le backend n'est pas rattaché à un mode Registry réel par défaut : `.env.example`
sélectionne explicitement le mode `development`. Le CD force `mlflow` et échoue
si la configuration du modèle réel est incomplète ou si le modèle ne passe pas
les validations existantes.

## Dépendances runtime

`backend/requirements.txt` fixe FastAPI, Uvicorn et skops et référence
`requirements-mlops.txt` pour MLflow, scikit-learn et phonenumbers.
`requirements-ci.txt` ajoute les dépendances de test nécessaires sans installer
Jupyter ni les extras de notebook/visualisation. PyTorch et
TensorFlow ne sont pas installés dans cette image : le serving backend actuel
charge le modèle sklearn via le loader existant.

Les versions Python utilisées par les images Backend et MLflow sont alignées sur
Python 3.11. Le tag de base `python:3.11-slim` n'est toutefois pas épinglé par
digest ; il peut donc recevoir des mises à jour amont. L'image de production
déterministe devra être produite par le build CI validé puis promue sans
reconstruction lorsque l'on disposera d'un registre autorisé.

## Healthchecks

Les endpoints applicatifs sont ceux du Chapter 38 :

| Endpoint | Sens |
| --- | --- |
| `/health` et `/health/live` | Liveness du processus, indépendamment du modèle |
| `/ready` et `/health/ready` | Readiness après chargement réussi du classifier |

Le healthcheck Docker utilise `/ready`, pas uniquement la liveness. Un backend
en mode MLflow dont le modèle est absent, non autorisé ou invalide n'est pas
healthy ; le démarrage en mode MLflow reste fail-closed. Le endpoint ne renvoie
pas de secret ni de détails du resolver. En development, le dummy existant peut
faire passer la readiness, mais sa métadonnée `development_only` et sa
confidence fictive interdisent de l'interpréter comme un modèle métier.

## CI GitHub Actions

`ci.yml` comprend les jobs suivants :

| Job | Contrôle |
| --- | --- |
| `code-quality` | Ruff, `compileall`, contrats YAML et tests statiques du Chapter 39 |
| `dependencies` | Installation des requirements de test/runtime puis `pip check` |
| `unit-tests` | Tests unitaires généraux non couverts par la suite spécialisée, plus configuration et Chapter 39 |
| `integration-tests` | Suite `tests/integration` locale et synthétique |
| `model-validation` | Workflow réutilisable Classification, PII, Registry, serving, Chapters 34–38 |
| `docker-build` | BuildKit, labels OCI, build sans push, inspection de l'image et smoke test Docker |
| `image-static-validation` | Validation statique du Dockerfile, de Compose, des workflows et du contexte |

Les deux jobs de tests utilisent uniquement fixtures synthétiques, stores
temporaires et la configuration development/test. Ils ne chargent pas les CSV,
ne requièrent pas d'identifiants, et ne contactent pas DagsHub ou MLflow distant.
Le job Docker du runner GitHub teste réellement l'image dans son daemon éphémère ;
ce résultat n'est pas une validation du daemon Docker de la machine locale.

## CD manuel et approbations

`.github/workflows/deploy.yml` ne possède que le trigger manuel `workflow_dispatch`.
Il propose `deploy` ou `rollback`, un environnement `staging` ou `production` et
un SHA complet. Le job :

1. exige le runner dédié `acss-deployment` ;
2. vérifie par l'API GitHub qu'un reviewer est configuré pour l'environnement ;
3. recherche un run CI réussi pour le SHA demandé ;
4. exige les secrets de serving et vérifie leur présence sans afficher leur valeur ;
5. pour `deploy`, construit localement `acss-backend:<sha>` depuis ce commit sans
   push ;
6. valide le label OCI du SHA et l'utilisateur non-root ;
7. déploie uniquement le service `backend` et attend readiness + healthcheck.

Le repository doit configurer les environnements `staging` et `production` avec
au moins un reviewer obligatoire avant que le workflow ne puisse déployer. Sans
cette règle, le workflow s'arrête. Il n'y a pas de credentials cloud ni de
publication Docker configurés. Un runner dédié et isolé est requis ; ne pas
utiliser le runner d'un poste de travail contenant des modifications locales.

## Versionnement et traçabilité

La CI tague localement son image avec le SHA Git complet. Les labels OCI incluent
la révision, la branche/ref, la date UTC de build, le dépôt source, Python 3.11,
le numéro du run GitHub et `unreleased`. `unreleased` est un indicateur d'absence
de version applicative officielle, pas une release ACSS. Aucun tag `latest` n'est
utilisé.

Le CD reconstruit l'image depuis le SHA CI validé sur le runner dédié ; il ne
publie pas l'image. Cela vérifie le SHA source, mais ne garantit pas le digest
binaire identique entre deux builds tant que l'image n'est pas promue depuis un
registre d'artefacts approuvé.

## Environnements et secrets

| Environnement | Mode permis | Contrôles |
| --- | --- | --- |
| `development` | `development` | Dummy explicitement fictif ; port local ; aucune valeur métier revendiquée |
| `test` | `development` | Fixtures synthétiques et SQLite temporaire ; aucune connexion externe |
| `staging` | `mlflow` uniquement | Modèle explicitement sélectionné, modèle non synthétique, clé monitoring d'au moins 32 caractères |
| `production` | `mlflow` uniquement | Mêmes contrôles stricts, Registry/provenance et readiness fail-closed |

Le code backend accepte désormais `staging` comme environnement protégé : comme
`production`, il exige le mode MLflow et une clé monitoring conforme. Le CD lit
les secrets depuis le GitHub Environment (`ACSS_MODEL_NAME`, la version
immuable `ACSS_MODEL_VERSION` sans alias, `ACSS_MONITORING_API_KEY` et
`MLFLOW_DB_PASSWORD`). `ACSS_DEPLOYMENT_STATE_PATH` est une variable d'environnement
GitHub pointant vers un fichier persistant hors du workspace de checkout.

Les valeurs de production ne sont pas fournies par ce repository. Ne pas les
inventer, ne pas placer de secret dans `.env.example`, et ne jamais inclure `.env`
dans l'image. En Compose, le URI MLflow interne est `http://mlflow:5000`; pour
l'exécution Windows hors conteneur, le client local conserve son URI hôte
`http://localhost:5000`. Le premier ne rend pas automatiquement le MLflow Windows
accessible à un conteneur.

## Déploiement et rollback

Le script `scripts/deploy_backend_compose.py` gère uniquement le service backend.
Il exige un tag local `acss-backend:<sha-complet>` et vérifie le label OCI
`org.opencontainers.image.revision`. Il attend simultanément l'état Docker
`healthy` et une réponse HTTP 200 de `/ready`.

Avant le déploiement, il mémorise la version active et ses sélecteurs non secrets
du modèle et de l'environnement. Au rollback, il réapplique ces sélecteurs. Si la nouvelle image ne
devient pas ready, il restaure l'image antérieure et vérifie à nouveau son état.
Si aucune image précédente n'est connue, le service backend est arrêté en cas
d'échec plutôt que laissé tourner comme s'il était sain. Les références
`current`/`previous` et le dernier résultat sont enregistrés atomiquement dans
`.deployment/backend.json` et `.deployment/backend-last-attempt.json` ; ce dossier
est ignoré par Git. Les images et volumes ne sont jamais supprimés. Le rollback
Docker ne modifie pas le Model Registry MLflow.

Si le rollback échoue, le script tente de restaurer l'image courante et rapporte
l'échec ; l'opérateur doit vérifier manuellement le service. L'image précédente
doit rester présente sur le runner et conserver son label OCI de SHA.
Pour restaurer un modèle versionné, l'opérateur doit préparer dans l'environnement
GitHub les mêmes sélecteurs de modèle que ceux enregistrés pour l'image précédente
(notamment l'ancienne version MLflow) avant l'approbation du rollback. Une rotation
de la clé monitoring peut également nécessiter une coordination avec l'application
précédente ; cette clé n'est jamais persistée dans le fichier d'état.

## Commandes locales

Ces commandes sont préparées pour une machine où Docker Engine et les secrets
requis sont disponibles. Elles n'ont pas été exécutées pendant la préparation si
le daemon local reste inaccessible.

PowerShell depuis `D:\acss\ACSS` :

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env } else { Write-Host '.env conservé' }
docker compose config --quiet
docker compose build backend
docker compose up -d --build
docker compose ps
docker compose logs --tail 100 backend mlflow mlflow-db
Invoke-WebRequest http://127.0.0.1:8000/health/live
Invoke-WebRequest http://127.0.0.1:8000/ready
docker compose stop backend mlflow mlflow-db
```

Avant `docker compose up`, fournir `MLFLOW_DB_PASSWORD` au processus PowerShell
depuis un gestionnaire de secrets local. Ne pas saisir sa valeur littérale dans
un script versionné. Le `.env.example` ne contient pas ce secret.

Pour utiliser un tag local de commit plutôt que le tag de développement :

```powershell
$env:ACSS_IMAGE_REVISION = (git rev-parse HEAD).Trim()
$env:ACSS_IMAGE_BRANCH = (git branch --show-current).Trim()
$env:ACSS_BACKEND_IMAGE = "acss-backend:$env:ACSS_IMAGE_REVISION"
```

Après au moins un déploiement réussi par le script, un rollback local explicite
utilise le SHA `previous` enregistré :

```powershell
python scripts\deploy_backend_compose.py rollback `
  --commit-sha <SHA_COMPLET_PREVIOUS> `
  --state-file .deployment\backend.json
```

Le workflow CD attend le chemin persistant configuré dans
`ACSS_DEPLOYMENT_STATE_PATH`. Le port par défaut est 8000 ; adapter l'URL de
readiness si `ACSS_BACKEND_PORT` est changé. Le build CI/CD renseigne aussi
branche, date UTC, source et identifiant du workflow ; le build local conserve
`unknown` pour toute métadonnée non fournie.

La vérification Ruff CI exclut actuellement cinq fichiers préexistants ayant des
violations hors Chapter 39 (`anomaly_metrics.py`, `01_data_preparation.py`,
`analyze_classification_improvements.py`, `train_demo_classifier.py` et
`test_xlmr_mlflow_adapter.py`). Le lint des chemins modifiés dans ce chapitre
passe ; ces exclusions restent une limite explicite du contrôle global.

## Validation et limites

Les tests Chapter 39 valident statiquement Dockerfile, `.dockerignore`, Compose,
workflows, configuration staging, références d'image, vérification des labels,
résultat de déploiement et rollback à l'aide de doubles synthétiques.

Un build local, un démarrage local, l'état réel des healthchecks et l'exécution
GitHub Actions ne peuvent être revendiqués qu'après sortie de commande positive.
Le CD demeure inactif tant qu'un runner dédié, les environnements protégés, le
chemin d'état persistant et les secrets de modèle réel ne sont pas configurés.
Le serving dépend toujours d'un modèle autorisé et chargeable via le contrat du
Chapter 36 ; aucun modèle synthétique ne peut satisfaire cette condition.
