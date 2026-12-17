# Chapter 38 — Fiabilité de production

## Périmètre et statut

Ce chapitre renforce le backend et la couche locale de monitoring. Les tests utilisent des classifieurs synthétiques et des bases temporaires. Aucun modèle, jeu de tickets, registre partagé, service MLflow distant ou conteneur n'est utilisé par les tests.

La disponibilité du backend, du modèle, du monitoring et de MLflow sont des états distincts :

- **Backend** : le processus HTTP répond à la liveness.
- **Modèle** : la readiness est vraie uniquement après le chargement réussi du classifier configuré.
- **Monitoring** : peut être dégradé sans rendre la classification indisponible.
- **MLflow** : n'est nécessaire qu'au démarrage si le mode explicite de serving MLflow est choisi.

## Architecture et lifecycle

```mermaid
sequenceDiagram
    participant ASGI as FastAPI lifespan
    participant Mon as MonitoringRuntime
    participant DB as SQLite monitoring
    participant Loader as Chapter 36 resolver
    participant API as HTTP API
    ASGI->>Mon: start, init asynchrone bornée
    Note over Mon,DB: panne SQLite => état monitoring dégradé, serving continue
    ASGI->>Loader: résolution/chargement explicite si mode mlflow
    Loader-->>ASGI: classifier validé et version concrète
    ASGI->>API: readiness true après chargement
    API->>Mon: compteurs locaux et agrégats
    Mon->>DB: queue bornée, écritures groupées
    ASGI->>Mon: stop et drain borné
    Mon-->>ASGI: succès ou persistance incomplète signalée
```

Le lifespan démarre le runtime monitoring avant le classifier, avec une attente d'initialisation SQLite plafonnée. L'erreur de stockage est journalisée sans contenu d'exception. Une erreur du loader en mode MLflow reste fail-closed : l'application ne passe pas en readiness et le startup échoue avec un message contrôlé. En développement, une erreur de chargement laisse la liveness active et la readiness à 503. Aucun fallback implicite n'est ajouté.

Le classifier est construit au démarrage une fois par processus. Les erreurs d'inférence restent encapsulées par ClassificationService; aucune nouvelle tentative de prédiction ni changement de modèle n'est fait. L'adaptateur expose une prédiction en lecture seule; les tests concurrents couvrent le service synthétique. Aucun verrou global ne sérialise toutes les requêtes.

Les échecs de résolution du modèle/Registry sont agrégés sous MODEL_RESOLUTION_ERROR; les autres échecs du loader sous MODEL_LOAD_ERROR. Les erreurs de promotion Registry hors du chemin de serving ne sont pas émises par ce backend et ne sont donc pas présentées comme surveillées.

## Résilience d'inférence et timeouts

Le contrat HTTP de classification reste inchangé. Les erreurs client, erreurs de sortie du modèle et indisponibilités gardent leurs statuts contrôlés; les entrées ne sont pas ajoutées aux logs. Une erreur ne remplace pas le classifier chargé.

Les appels sklearn sont synchrones et exécutés par le mécanisme de threadpool FastAPI. Python ne peut pas interrompre sûrement une prédiction synchrone déjà en cours. Aucun timeout applicatif d'inférence artificiel n'est donc annoncé. La limite d'entrée existante borne les caractères, et les timeouts SQLite bornent les attentes de stockage. Un timeout de requête global devra être fourni par un serveur/proxy d'exécution capable d'annuler la requête sans laisser croire que le calcul CPU est annulé.

## SQLite monitoring

Le store est limité à monitoring_minute_aggregates; son chemin par défaut reste .monitoring/acss-monitoring.sqlite3. Le nom mlflow.db est refusé et aucune opération ne contacte ou ne modifie MLflow.

Chaque accès utilise une connexion fermée dans un bloc finally et une transaction courte. Le mode WAL permet des lecteurs pendant les écritures ; ACSS_MONITORING_BUSY_TIMEOUT_MS contrôle l'attente de verrou (défaut 5000 ms, bornes 1–30000). Les indexes couvrent les filtres de minute/événement et de minute/erreur. Le worker traite les événements par lots et la queue reste bornée. En cas d'écriture échouée, le lot est comptabilisé comme perdu; les requêtes de classification continuent et le statut du monitoring devient dégradé. Un événement ultérieur réessaie l'initialisation/écriture; les événements perdus ne sont pas rejoués.

### Rétention explicite

La rétention automatique est désactivée par défaut (ACSS_MONITORING_RETENTION_DAYS=0). Si une durée positive est configurée, le script scripts/maintain_monitoring_storage.py peut être exécuté manuellement ou par un ordonnanceur contrôlé. Chaque transaction supprime au plus ACSS_MONITORING_RETENTION_BATCH_SIZE lignes expirées (défaut 1000, maximum 10000), exclusivement dans la table d'agrégats de monitoring.

Exemple PowerShell pour une maintenance opérée volontairement :

```powershell
$env:ACSS_MONITORING_RETENTION_DAYS = "30"
$env:ACSS_MONITORING_RETENTION_BATCH_SIZE = "1000"
python -m scripts.maintain_monitoring_storage --max-batches 10
```

La commande supprime au maximum dix lots lors de cette invocation. Elle ne s'exécute jamais depuis une requête HTTP ou le thread de serving. L'opérateur doit planifier son exécution. Aucun journal, dataset ou store MLflow n'est ciblé.

## Cohérence multi-processus

Le middleware conserve des compteurs et percentiles en mémoire par processus. Les réponses l'indiquent explicitement (counter_scope=process_local) pour les résumés, les percentiles courants, la readiness et le modèle actif.

Les endpoints historiques lisent les agrégats SQLite (aggregation_scope=shared_sqlite_best_effort). Ils peuvent agréger les processus qui partagent effectivement le même fichier local, après écriture asynchrone. Ils ne garantissent pas une vision globale si les workers utilisent des chemins différents, si le stockage est dégradé ou si la queue a perdu des événements. L'API expose l'état du stockage et n'additionne plus les compteurs locaux aux agrégats persistés. Les percentiles persistés ne sont pas reconstruits à partir de moyennes minute.

Le test multi-instance lance deux runtimes synthétiques sur un même fichier temporaire, avec lectures concurrentes, et compare les sommes persistées aux événements envoyés. Ce test vérifie le scénario local partagé; il ne constitue ni une preuve de cohérence distribuée ni un benchmark de charge.

## Authentification des endpoints

Toutes les routes /api/v1/monitoring/* exigent l'en-tête X-ACSS-Monitoring-Key dès qu'une clé est configurée. La comparaison est effectuée sur des condensats de taille fixe avec hmac.compare_digest. Les erreurs 401 n'incluent jamais la clé. Les logs ne l'enregistrent pas.

- En développement sans clé, l'API monitoring reste ouverte pour le travail local.
- ACSS_ENVIRONMENT=production exige une clé d'au moins 32 caractères et ACSS_CLASSIFIER_MODE=mlflow; sinon le démarrage échoue.
- Si ACSS_CLASSIFIER_MODE=mlflow et ACSS_ENVIRONMENT absent, l'environnement est considéré comme production. Pour un test local MLflow isolé, déclarer explicitement ACSS_ENVIRONMENT=development.
- ACSS_ENVIRONMENT accepte development, test, production.
- /health, /health/live, /ready et /health/ready restent publics. Ils n'exposent ni secret ni détail de modèle; readiness ne donne qu'un statut.

La clé doit être injectée par le gestionnaire de secrets ou l'environnement d'exécution, jamais committée dans .env.example, l'image ou le code.

## Arrêt et récupération

À l'arrêt ASGI, le runtime cesse d'accepter de nouveaux événements et demande au writer de vider la queue. ACSS_MONITORING_SHUTDOWN_TIMEOUT_SECONDS borne l'attente (défaut 10 secondes, maximum 60). Si le drain dépasse la limite, ou si des événements ont été perdus, le runtime renvoie un état d'échec et logue seulement le nombre d'événements en attente/perdus et le nombre d'erreurs. Il ne prétend pas rendre durables les événements perdus.

Les transactions SQLite rendent un lot atomique : un échec pendant un lot annule ce lot, et une écriture ultérieure peut reprendre. Les tests utilisent un trigger synthétique pour simuler un échec au milieu d'un lot, puis vérifient qu'une transaction suivante fonctionne. Cela ne garantit pas la récupération après corruption arbitraire ou panne matérielle.

## Docker et déploiement

Le docker-compose.yml présent ne démarre que PostgreSQL et le serveur MLflow; il ne définit pas un service backend ACSS. mlops/Dockerfile sert le serveur MLflow, tandis que backend/Dockerfile est vide. Le healthcheck Compose existant concerne donc MLflow/PostgreSQL, pas la readiness de l'API de classification. Aucun Dockerfile API ni healthcheck backend n'est inventé dans ce chapitre faute de manifeste de dépendances/runtime backend dédié. La validation Docker doit être rapportée selon l'accès effectif au daemon.

La configuration MLflow existante conserve son processus, ses volumes et ses secrets. Le Chapter 38 ne démarre pas de conteneur et ne modifie aucun volume.

## Tests et configuration

Les tests ajoutés couvrent l'authentification, la configuration production fail-closed, les erreurs de stockage fail-open et récupération, WAL partagé, lectures/écritures concurrentes, transactions rollback, rétention par lot, arrêt/drain, accès concurrent au service synthétique et absence de régression HTTP.

Configuration ajoutée dans .env.example avec valeurs locales sans secret :

| Variable | Valeur par défaut | Rôle |
|---|---:|---|
| ACSS_ENVIRONMENT | development | Mode d'exécution |
| ACSS_MONITORING_API_KEY | vide | Clé privée des endpoints monitoring |
| ACSS_MONITORING_DB | .monitoring/acss-monitoring.sqlite3 | Fichier dédié aux agrégats |
| ACSS_MONITORING_BUSY_TIMEOUT_MS | 5000 | Attente maximale d'un verrou SQLite |
| ACSS_MONITORING_RETENTION_DAYS | 0 | 0 désactive la purge |
| ACSS_MONITORING_RETENTION_BATCH_SIZE | 1000 | Lignes maximales par transaction |
| ACSS_MONITORING_SHUTDOWN_TIMEOUT_SECONDS | 10 | Attente bornée au shutdown |

## Limites restantes

- L'API monitoring peut rester ouverte en développement si aucune clé n'est configurée; ne pas exposer ce mode publiquement.
- SQLite sur disque partagé réseau ou conteneurs sans volume commun n'est pas une base distribuée. Plusieurs processus doivent pointer vers le même fichier sur un disque local supportant WAL.
- Les mesures en mémoire restent par worker et sont explicitement étiquetées.
- Les écritures sont asynchrones et best-effort; pertes/erreurs sont visibles mais les événements échoués ne sont pas rejoués.
- Aucun timeout ne peut interrompre de façon sûre une prédiction CPU synchrone.
- Pas de benchmark de charge réel, Docker Engine non présumé disponible, pas de production backend containerisé dans le dépôt.
- Pas de collecte de labels, métriques de qualité, drift detection, alerting, dashboard ou rétention périodique déjà planifiée.
- Les classifieurs réels restent soumis aux limites de thread safety de leur implémentation; seul l'adaptateur sklearn en lecture seule est visé. Aucun modèle réel n'a été sollicité dans les tests.

## Préparation du Chapter 39 — CI/CD et déploiement

La prochaine étape pourra définir un environnement de déploiement reproductible avec image backend, dépendances runtime séparées, secrets d'exécution, healthcheck de readiness, configuration, artefacts autorisés et pipeline CI/CD. Cette préparation n'ajoute pas ici de service Docker ni ne publie d'image.
