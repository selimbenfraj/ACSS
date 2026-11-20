# Guide de préparation technique — ACSS

> **Périmètre de l’audit.** Ce guide décrit le code présent dans le checkout
> `Aziz` au moment de l’analyse. Il distingue le code implémenté du code testé
> synthétiquement, de la validation de déploiement et de l’usage de données
> métier réelles. Aucun CSV, chemin `data/splits/`, notebook, entraînement réel,
> ou fichier applicatif n’a été ouvert ou modifié pour produire ce guide. Le
> seul fichier créé pour cette mission est celui-ci.

## Table des matières

1. [ACSS et méthode de lecture](#1-acss-et-méthode-de-lecture)
2. [Architecture constatée](#2-architecture-constatée)
3. [Cartographie des dossiers](#3-cartographie-des-dossiers)
4. [Classification : explication du code](#4-classification--explication-du-code)
5. [MLOps : tracking, Registry et monitoring](#5-mlops--tracking-registry-et-monitoring)
6. [Scripts, Docker, dépendances et CI](#6-scripts-docker-dépendances-et-ci)
7. [Parcours d’exécution détaillés](#7-parcours-dexécution-détaillés)
8. [Choix d’architecture et alternatives](#8-choix-darchitecture-et-alternatives)
9. [Sécurité, confidentialité et gouvernance](#9-sécurité-confidentialité-et-gouvernance)
10. [État réel, preuves et dette technique](#10-état-réel-preuves-et-dette-technique)
11. [Questions d’entretien avec réponses](#11-questions-dentretien-avec-réponses)
12. [Exercices de débogage et conception](#12-exercices-de-débogage-et-conception)
13. [Examen blanc — 20 questions](#13-examen-blanc--20-questions)
14. [Corrigé séparé](#14-corrigé-séparé)
15. [Glossaire](#15-glossaire)
16. [Les 15 notions à défendre](#16-les-15-notions-à-défendre)
17. [Chapitres à réviser ensemble](#17-chapitres-à-réviser-ensemble)

---

## 1. ACSS et méthode de lecture

ACSS signifie **AI-Powered Dual-Lane Customer Support System**. L’architecture
cible décrite dans [README.md](../README.md) prévoit un workflow de tickets à
deux parcours, avec trois capacités IA : classification/triage, aide à la
rédaction basée sur la recherche documentaire (RAG), et détection d’anomalies
de volume.

Le checkout actuel ne correspond pas encore à cette application cible. Il
contient une chaîne de classification TF-IDF fonctionnelle sur des exemples
synthétiques, une couche commune de tracking/évaluation MLflow et quelques
helpers de monitoring. Il ne contient pas de service backend FastAPI
exécutable, de pipeline RAG exécutable, ni d’algorithme de détection
d’anomalies exécutable.

### Comment interpréter les statuts de ce guide

| Statut | Sens utilisé ici |
| --- | --- |
| **Implémenté** | Le code correspondant existe et son flux est lisible. Cela ne signifie pas automatiquement qu’il a été testé. |
| **Testé synthétiquement** | Des tests utilisent des données construites pour le test ou des stores temporaires. Cela ne valide pas les tickets ACSS. |
| **Implémenté, bout en bout non vérifié** | Les interfaces existent, mais le service réel, les données autorisées, ou l’infrastructure cible n’ont pas été exécutés ensemble. |
| **Partiel** | Une fonction utilitaire existe, mais pas le pipeline ou la boucle opérationnelle autour d’elle. |
| **Non implémenté** | Le fichier est absent ou fait zéro octet, ou aucune logique correspondante n’a été trouvée. |

### État Git examiné

La branche examinée est `Aziz`, affichée synchronisée avec `origin/Aziz` au
moment de la lecture. Le working tree contient déjà de nombreux fichiers
modifiés et non suivis issus des phases de développement précédentes. Ils ont
été préservés. Aucun commit ou changement Git n’a été effectué. Pour cette
mission, le guide est l’unique fichier créé.

---

## 2. Architecture constatée

### Diagramme de l’architecture réelle

Les lignes pleines représentent une chaîne implémentée; les lignes pointillées
représentent des interfaces, des utilitaires isolés ou une cible encore absente.

```mermaid
flowchart LR
    subgraph Data[Préparation des données]
      Raw[CSV bruts — non consultés ici]
      Prep[scripts/01_data_preparation.py]
      Splits[data.py — validation des CSV train/validation/test]
      Synth[synthetic_classification_baseline.py — corpus synthétique]
      Raw -. exécution manuelle .-> Prep
      Prep -. exports préparés .-> Splits
      Synth --> SplitFn[create_synthetic_splits]
    end

    subgraph Classification[Classification implémentée]
      SplitFn --> Train[train_classification_model]
      Splits -. après validation/gouvernance .-> Train
      Train --> Pipe[PIIAnonymizer → TF-IDF → LinearSVC / LogisticRegression]
      Pipe --> Eval[evaluate_classifier]
      Pipe --> Persist[save_classifier / load_classifier — joblib]
      Pipe --> Infer[ClassificationInferenceService]
      Infer --> Resolve[resolver injecté]
    end

    subgraph MLOps[MLOps partiellement opérationnel]
      Eval --> Adapter[log_classification_result]
      Adapter --> Track[MLflow Tracking helpers]
      Track --> SQLite[(SQLite local)]
      Track --> Artifacts[(Artifact store local)]
      Track --> Logged[Logged Model — optionnel]
      Logged --> Registry[Model Registry — explicite]
      Registry --> Alias[candidate / champion — mutation explicite]
      Alias --> Resolve
      Postgres[(PostgreSQL Docker)] -. déploiement pas validé .-> Track
    end

    subgraph Missing[Non implémenté ou incomplet]
      API[FastAPI / backend — fichiers vides]
      RAG[RAG — modules Python vides]
      AD[Anomaly detector — modules Python vides]
      Serve[Serving production, auth, monitoring]
    end
    Infer -. future adapter .-> API
    RAG -. aucune intégration pipeline .-> Track
    AD -. métriques seules .-> Track
    API -. absent .-> Serve
```

### Dépendances principales

1. `scripts/synthetic_classification_baseline.py` crée des objets texte/label
   fictifs et des splits.
2. `ai_engine/classification/preprocessing.py` assemble les transformateurs
   sklearn.
3. `train.py` ajuste le pipeline uniquement avec le partitionnement que
   l’appelant lui transmet.
4. `evaluate.py` prédit sur un autre split et appelle les métriques partagées
   de `mlops/evaluation/classification_metrics.py`.
5. `service.py` orchestre entraînement, validation et provenance. Son tracking
   est optionnel.
6. `ai_engine/classification/tracking.py` adapte le résultat de classification
   aux helpers génériques de `mlops/mlflow/tracking.py`.
7. `registry.py` enregistre une Logged Model déjà créée puis modifie des alias
   uniquement quand une fonction explicite est appelée.
8. `mlops/mlflow/serving.py` sait résoudre un modèle versionné/aliasé dans
   MLflow; `inference.py` fournit ensuite le contrat indépendant du framework
   HTTP.

### Points d’entrée

| Entrée | Rôle réel | Données / effets |
| --- | --- | --- |
| `scripts/01_data_preparation.py::main` | Charge des CSV bruts et exporte des tables nettoyées. | Accède à `data/raw/`; ne pas exécuter sans autorisation. Le dossier de sortie est créé à l’import. |
| `scripts/train_classification.py::main` | Charge les splits réels par défaut, entraîne LinearSVC, valide, sauvegarde le pipeline. | Le chemin par défaut vise `data/splits/multilingual_type`; ce script n’a pas été lancé. |
| `scripts/synthetic_classification_baseline.py::main` | Entraîne et évalue un baseline entièrement généré en mémoire. | Synthétique; écrit un modèle uniquement dans un dossier temporaire. |
| `scripts/track_synthetic_classification.py::main` | Compare LinearSVC et LogisticRegression sur données synthétiques et logue deux runs. | Modifie le tracking local configuré; ne crée pas de modèle Registry. Déjà exécuté dans une session précédente, détaillé au chapitre 10. |
| `scripts/register_synthetic_classification_candidate.py::main` | Entraîne synthétique, logue le modèle, l’enregistre puis affecte l’alias `candidate`. | Effet durable sur le Registry local; ne pas exécuter simplement pour « tester » sans vouloir ce changement. |
| `scripts/train_demo_classifier.py::main` | Démo MLflow basée sur le jeu Iris livré avec scikit-learn. | Ce n’est pas le modèle ACSS ni le corpus synthétique de classification. Peut enregistrer si `--register` et un seuil sont fournis. |
| `backend/app/main.py` | **Aucun point d’entrée** : fichier vide. | Pas d’application FastAPI réelle dans ce checkout. |
| `mlops/mlflow_server_entrypoint.py::main` | Point d’entrée serveur Docker MLflow et PostgreSQL. | Lit le mot de passe monté comme secret; Docker n’a pas été validé de bout en bout. |

---

## 3. Cartographie des dossiers

| Dossier | Contenu constaté | État |
| --- | --- | --- |
| `ai_engine/classification/` | Chargement/validation des splits, preprocessing, PII, entraînement, évaluation, persistance, tracking et contrat d’inférence. | Partie IA la plus complète; preuves synthétiques, données métier non validées. |
| `ai_engine/rag/` | `document_loader.py`, `document_cleaner.py`, `chunker.py`, `embeddings.py`, `vector_store.py`, `retriever.py`, `generator.py`, `prompt_templates.py`, `rag_pipeline.py`. | Fichiers Python à zéro octet dans le checkout examiné. |
| `ai_engine/anomaly_detection/` | `feature_engineering.py`, `detector.py`, `train.py`, `evaluate.py`, `event_processor.py`. | Fichiers Python à zéro octet. |
| `ai_engine/sentiment/` | `evaluate.py`, `predictor.py`. | Fichiers à zéro octet. |
| `ai_engine/common/`, `ai_engine/orchestration/` | logger, model loader, preprocessing, router, support pipeline. | Fichiers Python à zéro octet. |
| `backend/app/` | Répertoires API, schemas, services, repositories, models, sécurité, configuration et database. | Tous les fichiers Python examinés font zéro octet; `backend/requirements.txt` aussi. Les dossiers ne constituent pas une application. |
| `mlops/evaluation/` | Métriques classification, retrieval, anomalies. | Implémenté comme fonctions pures appelées avec des observations. |
| `mlops/mlflow/` | Configuration, tracking, Registry, résolution modèle, entrée du serveur. | Tracking local exercé; Registry partiellement testé; pas de validation PostgreSQL/Docker de bout en bout. |
| `mlops/pipelines/` | Helper générique de logging, investigateur retraining, adaptateur XLM-R. | Helpers implémentés; pas de pipeline XLM-R d’entraînement. |
| `mlops/monitoring/` | Seuils d’investigation et adaptateur Evidently. | Partiel; `latency.py` et `model_performance.py` vides; pas de scheduler/dashboard/monitoring live. |
| `scripts/` | Préparation legacy, entraînement classification, baselines synthétiques, tracking, registration, démo, autres placeholders. | Les effets des scripts diffèrent fortement; lire avant d’exécuter. |
| `tests/unit/` | Tests classification, PII, MLOps, synthétiques et quelques modules historiques. | Couverture réelle surtout Classification/MLflow; `test_rag.py` et `test_anomaly.py` vides. |
| `tests/integration/` | `test_database.py`, `test_api.py`. | Les deux fichiers sont vides. |
| `.github/workflows/` | CI config Compose et validation MLOps. | Aucun workflow ne lance les tests complets de classification/inférence. |
| `docs/` | Contrats MLOps, PII, classification, Registry, baseline et ce guide. | Documentation développée pendant les phases, à comparer au code; certaines parties du README sont obsolètes. |
| `notebooks/` | Neuf notebooks d’exploration, engineering, classification, split, RAG et anomalies. | Seuls les noms ont été inventoriés. Les cellules/sorties n’ont pas été lues, car elles peuvent contenir du contenu de tickets non autorisé. |
| `data/` | Répertoire de données. | Aucun fichier de données consulté. |

---

## 4. Classification : explication du code

### Dépendances/imports des modules actifs

| Module | Imports structurants et raison |
| --- | --- |
| `data.py` | `dataclass`/`Path` structurent les splits; `pandas` lit et valide CSV sans faire du parsing manuel. |
| `pii/patterns.py` | `re` compile les motifs candidats. |
| `pii/anonymizer.py` | `ipaddress` valide IP; `phonenumbers` parse/valide téléphones; `BaseEstimator`/`TransformerMixin` rendent la classe compatible sklearn; collections/dataclass structurent spans et validation. `patterns.py` utilise `re`. |
| `preprocessing.py` | dataclasses/typing/numeric validation portent config; `TfidfVectorizer`, `Pipeline`, `LinearSVC`, `LogisticRegression` construisent les étapes; `PIIAnonymizer` est intégré comme première étape. |
| `train.py` | `time.perf_counter` mesure fit; `math.isfinite` protège métadonnée durée; sklearn `Pipeline` type résultat; data et config donnent labels/constructeur. |
| `evaluate.py` | `Real`/`math.isfinite` valident métriques; Pipeline prédit; la fonction partagée évite deux implémentations de métriques. |
| `predict.py` | `joblib` persiste; classes sklearn valident la structure; `check_is_fitted` bloque sauvegarde/chargement non fitted; `Path` gère chemins. |
| `service.py` | dataclass/`replace` construisent résultat immuable; `subprocess` récupère Git HEAD/status; module n’importe tracking qu’à la demande pour pouvoir exécuter sans MLflow. |
| `classification/tracking.py` | `TYPE_CHECKING` évite import runtime circulaire du résultat service; wrappers tracking génériques mutualisent run/metrics/artefacts/model. |
| `inference.py` | dataclasses/Protocol définissent contrat agnostique; sklearn `Pipeline` et `PIIAnonymizer` valident modèle chargé; aucune dépendance FastAPI/MLflow. |
| `mlops/mlflow/config.py` | `os.environ` lit configuration process; `Path` résout store local; `make_url` extrait base de URI SQLAlchemy SQLite. |
| `mlops/mlflow/tracking.py` | MLflow fournit client/run/logging; JSON encode configs; `math`/`Real` valident métriques; regex et dictionnaire sensible réduisent fuite; `PurePosixPath` et `PureWindowsPath` contrôlent artifacts sur les deux OS; SQLAlchemy parse SQLite. |
| `registry.py` | MLflow client/status/exceptions opèrent sur Registry; JSON stocke snapshot/rollback intent; `math`/`Real` contrôlent thresholds; helpers génériques config/safe metadata centralisent conventions. |
| `serving.py` | MLflow charge/résout; `yaml` lit la metadata `MLmodel` sans désérialiser le Pipeline; `Path` lit fichier local téléchargé; sklearn/PII vérifient pipeline. |
| `scripts/synthetic_classification_baseline.py` | `train_test_split` génère partitions synthétiques; `Counter` résume distributions; `TemporaryDirectory` isole fichier modèle; pathlib/json préparent/sérialisent le rapport; imports classification font baseline. |
| `scripts/track_synthetic_classification.py` | `MlflowClient` vérifie sorties; helpers classification font fit/évaluation/log; `Path` ouvre uniquement artefacts JSON agrégés; le script génère splits synthétiques. |
| `scripts/01_data_preparation.py` | `Path` forme des chemins; `re` nettoie/masque; pandas transforme tables/CSV; NumPy est importé mais n’est pas nécessaire dans le flux affiché. |
| `scripts/train_classification.py` | `argparse` expose chemins; `Path` gère chemins Windows/relatifs; `json` affiche config; imports IA sont faits dans `main`. |
| `mlops/pipelines/xlmr_mlflow_adapter.py` | dataclasses/Mapping/Sequence définissent entrée/resultat; `Real`/`math` valident mesures; helpers MLflow délèguent tracking, évaluation et registration. |

Les modules vides ne possèdent pas d’imports ou de classes à expliquer. Les
fichiers de test utilisent pytest, fixtures `tmp_path`/`monkeypatch`, et clients
temporaire/mockés afin de vérifier comportements sans service externe ou
données ACSS.

### 4.1 `ai_engine/classification/data.py` — frontière d’entrée des splits

**Pourquoi :** transformer trois CSV préparés en objets Python typés et refuser
les structures qui rendent une évaluation invalide.

| Symbole | Entrée → sortie | Logique et erreurs |
| --- | --- | --- |
| `TextClassificationSplit` (ligne 18) | `texts: tuple[str,...]`, `labels: tuple[str,...]` | Petit conteneur immuable pour sklearn. La classe n’effectue pas elle-même de validation. |
| `ClassificationSplits` (ligne 26) | `train`, `validation`, `test` | Conteneur immuable des trois partitions. |
| `_LoadedSplit` (ligne 35) | Données publiques + sets privés d’IDs/textes | Sert aux contrôles de fuite, sans exposer ces sets au résultat public. |
| `_load_split(path, split_name)` (ligne 43) | chemin → `_LoadedSplit` | Vérifie existence, lit avec pandas et dtype string, refuse CSV vide/illisible, colonnes absentes, valeurs manquantes, textes/labels blancs, IDs dupliqués, labels inconnus ou manquants. Les erreurs de parsing sont remplacées par un message générique. |
| `load_classification_splits(data_dir=DEFAULT_DATA_DIR)` (ligne 103) | répertoire → `ClassificationSplits` | Charge train/validation/test; calcule les intersections d’IDs et de textes entre les partitions et lève `ValueError` si une fuite exacte existe. Le chemin par défaut pointe vers `data/splits/multilingual_type`. |

Labels autorisés, dans `EXPECTED_LABELS` : `Incident`, `Request`, `Problem`,
`Change`. Colonnes obligatoires : `ticket_id`, `ticket_text`, `type`. Le loader
ne détermine pas la provenance, ne génère pas les splits, n’anonymise pas le
texte et ne connaît pas le format brut d’origine. Il interdit le chevauchement
exact inter-splits mais ne détecte pas les quasi-doublons ni la fuite sémantique.

**Entretien :** le loader réel n’a pas été exécuté dans cette analyse et aucun
CSV n’a été ouvert. Des tests utilisent des fichiers temporaires synthétiques;
cela prouve les règles du loader, pas la qualité ou la conformité des CSV ACSS.

### 4.2 `ai_engine/classification/pii/` — anonymisation avant vectorisation

#### `patterns.py`

Compile trois motifs candidats : email, URL (`http`, `https`, `www`) et
séquence candidate d’adresse IP. Les expressions trouvent des candidats; elles
ne constituent pas seules une preuve de validité. Les IP passent ensuite par
`ipaddress.ip_address`; les téléphones ne sont pas une regex de ce fichier.

#### `anonymizer.py`

| Symbole | Responsabilité | Erreurs / limites |
| --- | --- | --- |
| `PIIMatch(start, end, category)` (ligne 33) | Span immuable et triable. | Ne stocke pas la valeur détectée. Les offsets restent liés au texte d’entrée. |
| `PIIAnonymizer(default_phone_region="TN")` (ligne 41) | Transformer sklearn sans vocabulaire appris. | TN sert aux formats nationaux; les formats avec `+` sont parsés internationalement. |
| `.version` (ligne 60) | Retourne la version sérialisée du ruleset ou `unversioned`. | `1.0.0` n’est pas une preuve de couverture PII. |
| `.fit(X, y=None)` (ligne 64) | Valide le type des valeurs et la région téléphonique; retourne `self`. | N’apprend aucun état depuis validation/test. Lève `TypeError` ou `ValueError`. |
| `.transform(X)` (ligne 82) | Anonymise chaque string, dans l’ordre d’entrée. | Appelle `check_is_fitted` sur `default_phone_region`, mais ce paramètre existe dès le constructeur; ce contrôle ne prouve donc pas strictement qu’un `.fit()` a eu lieu. Le transformer est stateless et n’apprend pas d’état. Refuse les non-strings/nulls. |
| `.detect(text)` (ligne 88) | Retourne les spans et catégories détectés. | URL d’abord pour les zones imbriquées, puis email, IP validée et téléphone `phonenumbers`; résout les chevauchements selon priorité URL > email > IP > téléphone. Retourne des offsets seulement, jamais les valeurs. |
| `.anonymize_text(text)` (ligne 142) | Remplace les spans par `[EMAIL]`, `[PHONE]`, `[URL]`, `[IP]`. | Reconstruit par segments non chevauchants et conserve le texte autour. Les noms/organisations/IDs métier ne sont pas couverts. |
| `._validate_texts(X)` (ligne 155) | Convertit un iterable en liste et vérifie les types. | Refuse directement `str`, `bytes`, mappings et valeurs non-string. Les itérables sont matérialisés en mémoire. |

Les tests PII utilisent des spans et valeurs fictifs, y compris formats
multilingues, chevauchements, faux positifs métier, idempotence, joblib,
vocabulaire et absence d’exposition dans logs/erreurs. Ils ne mesurent pas le
rappel sur des tickets réels. Les noms de personnes, organisations et
identifiants structurés inconnus restent explicitement hors couverture; aucun
NER n’est présent.

### 4.3 `preprocessing.py` — paramètres et composition sklearn

| Symbole | Paramètres importants | Résultat / comportement |
| --- | --- | --- |
| `TfidfSvmConfig` (ligne 19) | `max_features=50000`, `ngram_range=(1,2)`, `min_df=2`, `max_df=1.0`, `sublinear_tf=True`, `class_weight="balanced"`, `c=1`, `random_state=42`. | Dataclass gelée; `__post_init__` valide types/plages; `to_dict()` rend le tuple JSON-compatible. Malgré son nom, des valeurs sont partagées avec LogisticRegression. |
| `ClassificationEstimatorConfig` (ligne 73) | `estimator` LinearSVC ou LogisticRegression, config TF-IDF, `logistic_max_iter=1000`. | Valide le sélecteur; `to_dict()` renvoie config et paramètres effectifs du classifieur. LinearSVC max_iter vaut 1000; LogisticRegression utilise `lbfgs`. |
| `build_tfidf_svm_pipeline(config=None)` (ligne 114) | Configuration TF-IDF facultative. | Fonction de compatibilité qui force `LinearSVC`. |
| `build_classification_pipeline(config=None)` (ligne 123) | Configuration de l’estimateur. | Construit `Pipeline([("pii", PIIAnonymizer), ("tfidf", TfidfVectorizer), ("classifier", modèle)])`. Il ne fit rien. |

**Pourquoi un Pipeline sklearn ?** L’ordre des transformations est attaché au
modèle sérialisé. L’appel à `.fit(train_texts, train_labels)` ajuste le
`TfidfVectorizer` sur train seulement; `.predict()` applique le même
anonymiseur et la même représentation à l’inférence. Cela évite de séparer
manuellement les traitements train et production.

Le `TfidfVectorizer` utilise ses réglages sklearn par défaut pour analyzer,
token pattern, lowercasing et normalisation; aucun tokenizer/stemmer français,
anglais ou arabe spécifique n’est construit. `class_weight="balanced"` est
transmis au classifieur; il pondère les classes d’après les effectifs train.
Dans `TfidfSvmConfig`, `random_state` est transmis au classifieur, pas au
vectorizer. La config porte donc des champs communs/legacy, pas uniquement
TF-IDF.

**Piège :** le TF-IDF ne fait pas de compréhension sémantique. `ngram_range`
permet des unigrammes/bigrammes, `sublinear_tf` transforme la fréquence des
termes, et `max_features` borne le vocabulaire. Les chaînes à faible fréquence
peuvent être absentes. Le modèle appris inclut la représentation sparse et le
classifieur linéaire.

### 4.4 `train.py` — entraînement

| Symbole | Contrat |
| --- | --- |
| `TrainingResult` (ligne 21) | Résultat historique LinearSVC : pipeline, `TfidfSvmConfig`, durée, nombre d’exemples. |
| `ClassificationTrainingResult` (ligne 31) | Résultat générique : pipeline, `ClassificationEstimatorConfig`, durée et taille. |
| `train_classification_model(train_texts, train_labels, config=None)` (ligne 40) | Refuse ensembles vides/mal alignés, textes ou labels invalides et présence d’autre chose que les 4 labels attendus. Construit le pipeline, mesure uniquement `model.fit(...)` avec `time.perf_counter()`, vérifie durée finie et retourne résultat. Erreurs principales : `ValueError`, `RuntimeError`. |
| `train_classifier(train_texts, train_labels, config=None)` (ligne 82) | Wrapper de compatibilité qui transforme `TfidfSvmConfig` en config `LinearSVC`, appelle la fonction générique et renvoie `TrainingResult`. |

La fonction ne reçoit aucun split de validation/test : elle ne peut donc pas
les mélanger au fit. La reproductibilité dépend des paramètres effectifs et
des bibliothèques; le split doit être reproductible séparément.

### 4.5 `evaluate.py` et `mlops/evaluation/classification_metrics.py`

`evaluate_classifier(model, texts, labels)` (ligne 24 dans `evaluate.py`) valide
non-vacuité, longueurs, textes et labels attendus, appelle `model.predict`, puis
`evaluate_classification`. Il vérifie que les cinq métriques obligatoires sont
présentes et finies.

`evaluate_classification(y_true, y_pred)` (`mlops/evaluation/classification_metrics.py:15`)
exige des séquences non vides de même taille, calcule accuracy, macro
precision/recall/F1, weighted F1, classification report et confusion matrix.
Les labels sont le tri de l’union des classes véritables et prédites; les
divisions par zéro sont traitées avec `zero_division=0`.

- **Macro** : même poids à chaque classe; révèle une faiblesse sur une classe
  minoritaire.
- **Weighted** : poids proportionnel au nombre d’exemples véritables; mesure
  davantage la performance moyenne de la distribution observée.
- **Accuracy** : intuitive, mais peut masquer le déséquilibre.

Les résultats synthetic-v1 ne définissent aucune quality gate métier.
Les phrases synthetic-v1 sont rédigées à la main et beaucoup commencent par
le nom explicite de la classe (`Incident`, `Request`, `Problem`, `Change`).
Le modèle peut donc apprendre un indice lexical très direct; split stratifié
sans chevauchement ne rend pas ces exemples représentatifs ni difficiles.

### 4.6 `predict.py` — persistance locale et prédiction simple

| Fonction | Entrée / sortie | Contrôles et risque |
| --- | --- | --- |
| `save_classifier(model, path)` (ligne 17) | Pipeline → chemin absolu du fichier sauvegardé. | Vérifie les noms et types des étapes `pii`, `tfidf`, `classifier`, `check_is_fitted`, crée le parent, puis `joblib.dump`. Lève type/erreur de modèle. |
| `load_classifier(path)` (ligne 40) | chemin → pipeline fitted. | Vérifie fichier, appelle `joblib.load`, vérifie ensuite seulement le type, les étapes et le fitted state. `FileNotFoundError`, `ValueError`. |
| `predict_text(model, text)` (ligne 64) | Pipeline + un texte → label string. | Refuse non-string/vide/blanc puis `model.predict([text])`. Le helper ne journalise pas le texte. |

Le fichier local est un **artefact joblib**, qui sérialise le pipeline sklearn
complet, comprenant l’anonymiseur, le vocabulaire TF-IDF et le classifieur.
Joblib s’appuie sur la sérialisation Python/pickle pour des objets complexes.
**Ne jamais charger un joblib non fiable** : du code peut être exécuté au
chargement, et le contrôle de type survient après `joblib.load`. Utiliser
uniquement un artefact d’origine contrôlée.

Pour MLflow, un autre chemin utilise la flavor sklearn et `skops`; le tracking
adapter autorise seulement `ai_engine.classification.pii.anonymizer.PIIAnonymizer`.
Le resolver vérifie avant dé-sérialisation le format `skops` et la liste exacte
des types fiables. Un modèle `joblib` local et un modèle `skops` MLflow ne sont
donc pas le même mécanisme de chargement.

### 4.7 `service.py` — orchestration entraînement/validation

| Symbole | Fonctionnement |
| --- | --- |
| `ClassificationServiceResult` (ligne 23) | Transporte `training`, métriques validation, provenance/version dataset, seed, code revision/dirty state, tailles et run_id optionnel; propriétés `.model` et `.config` délèguent au résultat d’entraînement. |
| `get_code_provenance()` (ligne 47) | Lance `git rev-parse --short HEAD` puis `git status --porcelain` en lecture seule. Retourne revision propre, `+dirty` ou des valeurs `unavailable`; masque les erreurs subprocess. |
| `run_classification_service(...)` (ligne 73) | Valide types des splits et provenance/version, entraîne sur train, évalue sur validation, obtient provenance Git, construit le résultat et appelle lazy `log_classification_result` si `tracking=True`. |

`tracking=False` est le défaut. Le service **ne reçoit pas le test set**, ne
sélectionne pas un modèle et ne l’enregistre/promeut pas. Le paramètre
`test_size` est une métadonnée seulement.

### 4.8 `classification/tracking.py` — adaptateur spécifique

- `_metrics(result)` extrait les 5 métriques contractuelles et les convertit
  en floats.
- `_report_artifact(...)` sélectionne provenance/version, labels et résultats
  agrégés.
- `log_classification_result(...)` ouvre un run dans l’expérience
  `acss-auto-triage`; logue paramètres et tags (estimator, TF-IDF, anonymiseur,
  provenance, split sizes, seed, code state), métriques de validation,
  configuration et reports JSON. `test_metrics` est facultatif. `log_model`
  est faux par défaut; s’il est activé, logue le pipeline `skops` sans
  `input_example`, avec uniquement le type PII autorisé. Retourne le run ID.

Les artefacts sont agrégés; le module ne reçoit pas les textes pour les placer
dans les artefacts. Les garde-fous génériques MLflow sont décrits au chapitre 5.

### 4.9 `inference.py` — interface Python indépendante du framework HTTP

| Symbole | Responsabilité |
| --- | --- |
| `InferenceInputError`, `ModelResolutionError`, `ModelLoadingError`, `PredictionError` | Séparent validation, sélection/résolution, chargement/compatibilité, prédiction. `ModelLoadingError` hérite de `ModelResolutionError`, mais est catché séparément. |
| `ModelSelection(model_name, version=None, alias=None)` | Dataclass immuable. Exige exactement un version ou alias; normalise version numérique en string canonique. |
| `ResolvedModel`, `ModelResolver` | Protocoles structuraux injectés : aucune dépendance de ce module à MLflow ou FastAPI. |
| `PredictionResponse`, `BatchPredictionResponse` | Label(s) et identité modèle/provenance/anonymiseur; aucun texte source, texte transformé ou vocabulaire. |
| `ClassificationInferenceService.__init__` | Exige résolveur appelable, allowlist de provenance, version anonymiseur attendue et limites. Valeurs par défaut proposées : 10 000 caractères, 128 éléments batch. |
| `.predict(selection, text)` | Valide le texte, résout l’identité demandée, contrôle la provenance/le pipeline/anonymiseur, prédit un label, retourne réponse métadonnée. Erreurs classées; contenu non renvoyé. |
| `.predict_batch(selection, texts)` | Exige une séquence non vide dans la limite; valide tous les éléments avant résolution; rejette tout le batch si un élément est invalide; fait une prédiction par lot et préserve l’ordre. |
| `._validate_text` / `._resolve` / `._response` | Sous-étapes de validation, de vérification structurale/metadata et de construction de réponse. |

Les limites sont des garde-fous techniques provisoires, pas une décision produit.
Il n’existe aucune convention antérieure dans le code examiné; un propriétaire
backend doit confirmer les limites avant exposition à une API.

---

## 5. MLOps : tracking, Registry et monitoring

### 5.1 Configuration — `mlops/mlflow/config.py`

`MlflowConfig` contient l’URI, les noms d’expérience et le répertoire local.
`from_env()` consulte `MLFLOW_TRACKING_URI`, `ACSS_MLFLOW_LOCAL_STORE` et les
variables de noms d’expériences; elle ne charge pas `.env` elle-même.
Sans URI externe, elle forme `sqlite:///.../.mlflow/mlflow.db`. `experiment_name`
traduit `auto_triage`, `rag`, `anomaly` en noms `acss-*` et lève une erreur sur
clé inconnue. `get_config()` retourne cette configuration.

### 5.2 Notions MLflow

| Objet | Sens et rôle dans ACSS |
| --- | --- |
| **Experiment** | Conteneur de runs apparentés, ici `acss-auto-triage`, `acss-rag-drafting`, `acss-anomaly-detection`. |
| **Run** | Une exécution/trial identifié par `run_id`, avec statut, paramètres, métriques, tags, artefacts et éventuellement Logged Model. |
| **Parameters** | Configuration utilisée, principalement des valeurs textuelles immuables dans le run. Exemple : estimator, seed, version dataset. |
| **Metrics** | Mesures numériques calculées, horodatées/étapées. Ici validation/test et métriques réelles; helper exige nombres finis. |
| **Tags** | Métadonnées indexables/searchables : composant, provenance, modèle et état code. Tags ne sont pas un coffre secret. |
| **Artifacts** | Fichiers JSON, modèles, rapports. Doivent être exempts de tickets, données personnelles et prompts confidentiels. |
| **Logged Model** | Artefact de modèle attaché à un run, créé par une flavor MLflow. Pas nécessairement enregistré dans le Registry. |
| **Registered Model** | Nom stable dans le Registry (ex. nom du modèle classification) sous lequel on gère des versions. |
| **Model Version** | Enregistrement versionné immuable avec source URI/run, statut, tags et aliases associés. |
| **Alias** | Pointeur mutable tel que `candidate` ou `champion`; ce n’est pas un état/version séparé. Changer d’alias modifie la cible. |

Un **run** est une exécution; un **Logged Model** est un artefact suivi; un
**Registered Model** regroupe des **Model Versions**; un **alias** pointe vers
l’une d’elles. Ce sont des objets différents.

### 5.3 Tracking générique — `mlops/mlflow/tracking.py`

| Fonction | Entrée → sortie / exceptions |
| --- | --- |
| `configure_tracking(config=None)` | Crée les parents SQLite si besoin, configure le tracking URI global MLflow et le retourne. Les processus partagent le client global MLflow. |
| `_local_artifact_location(config)` | Retourne une URI fichier locale pour SQLite, sinon `None`. |
| `ensure_experiment(component, config=None)` | Récupère ou crée l’expérience et fixe l’expérience active. Traite une course de création si le nom vient d’être créé ailleurs. Peut propager erreurs de store. |
| `_as_param_value(value)` | Convertit `None`, dict/list/tuple ou scalaires vers chaîne sérialisée. |
| `validate_safe_metadata(key, value)` | Refuse clés suspectes (password/token/ticket/email/text/etc.), longues valeurs et emails simples; inspecte mappings/listes imbriqués. Heuristique, pas détecteur PII complet. |
| `log_parameters(parameters)` | Valide puis appelle `mlflow.log_params`. |
| `log_metrics(metrics, step=None)` | Valide le nom, type numérique non-bool et finitude; convertit en float et appelle MLflow. |
| `log_json_artifact(value, artifact_file)` | Valide les métadonnées et un chemin relatif sans `..`, puis `mlflow.log_dict`. |
| `log_artifact(path, artifact_path=None)` | Vérifie existence; choisit log d’un fichier ou dossier. Fichier manquant → `FileNotFoundError`. |
| `start_experiment_run(component, run_name, parameters, tags)` | Context manager : configure/récupère l’expérience, valide tags, démarre run, logue paramètres, `yield` run; le context MLflow termine ou marque failed selon exception. |
| `log_sklearn_model(...)` | Délègue à flavor sklearn; enregistrement seulement si option explicitement fournie. `input_example` est à manier avec prudence. |
| `log_transformers_model(...)` | Importe optionnellement `mlflow.transformers`, exige `task`, logue modèle fourni. Sans dépendance → `RuntimeError`; n’entraîne pas le modèle. |

### 5.4 Pipeline training helper et XLM-R

- `mlops/pipelines/training_pipeline.py::log_training_evaluation(metrics,
  json_artifacts=None, file_artifacts=None)` exige un run actif, transmet les
  métriques/artifacts aux helpers. Il ne calcule aucune mesure.
- `XLMRTrainingMetadata` et `XLMRLoggingResult` sont des dataclasses dans
  `mlops/pipelines/xlmr_mlflow_adapter.py`.
- `_validate_metadata` vérifie identifiant dataset/modèle/optimizer, learning
  rate fini positif, batch/epochs/max sequence length positifs et label
  mapping non vide.
- `log_xlmr_training_result(...)` exige les cinq métriques classification,
  durée finie, rapport/matrice non vides; ouvre run, logue configuration et
  artefacts agrégés, appelle flavor Transformers et peut ensuite enregistrer
  explicitement si nom + seuils sont fournis.
- Ce fichier **n’implémente pas** chargement dataset, tokenisation, entraînement
  XLM-R, calcul des métriques, vérification d’un label mapping réel ou
  téléchargement de modèle. Les tests mocks n’exécutent pas Transformers.
- Une incohérence de nommage existe : adaptateur XLM-R tague
  `acss.model_family` (underscore) alors que le contrat commun annonce
  `acss.model.family` (point); l’adaptateur ne remplit pas toutes les tags
  communes et ne vérifie pas PII pour le contenu du modèle fourni.

### 5.5 Registry — `mlops/mlflow/registry.py`

| Symbole | Flux / règles |
| --- | --- |
| `validate_metrics(metrics, minimums)` | Exige un dictionnaire de seuils non vide; chaque métrique requise doit exister, être numérique finie et atteindre son minimum. Absence ≠ zéro. `ValueError` si échec. |
| `_model_versions_for_name(client, name)` | Recherche versions; refuse les caractères de filtre `'` et `\`. |
| `_recover_existing_registration(...)` | Cherche la version du même run; unique correspondance seulement, vérifie source, model ID, tags, métriques, statut READY; répare les tags absents. Conflit/ambiguïté → erreur, aucune suppression. |
| `register_run_model(run_id, model_name, minimums, ...)` | Lit métriques du run (pas valeurs fournies par appelant), les valide; exige exactement un Logged Model `model` READY; ajoute metadata source, URI model-id; pré-vérifie reprise idempotente; enregistre et tague la Model Version. Ne crée aucun alias. `await_registration_for` pilote l’attente MLflow; statut non-ready → erreur/retry après disponibilité. |
| `_get_alias_version(client, name, alias)` | Retourne version ou `None` si alias inexistant; autres erreurs remontent. |
| `_load_validation_metrics(version)` / `_require_ready_version(...)` | Relisent snapshot JSON et statut READY. Données absentes/invalides échouent. |
| `_sync_lifecycle_tags(...)` | Lit alias actuels puis tague les versions `Production`, `Staging` ou `Archived`. Opération séparée de l’assignation d’alias. |
| `promote_model(name, version, minimums, alias, approval_record)` | Autorise `candidate`/`champion`, revalide métriques. Pour champion, vérifie provenance version/run identique, refuse synthetic et exige chaîne approval record; tague référence, affecte alias, resynchronise lifecycle tags. |
| `rollback_champion(name, target_version, reason)` | Exige cible READY validée, champion existant, cible plus ancienne, motif safe; écrit intention, change alias, resynchronise tags, écrit raison, supprime intention. Retry possible après certains échecs avec même intention. |

**Important :** enregistrement/metadata/alias ne sont pas une transaction
atomique. L’idempotence couvre le retry séquentiel reconnaissable; elle ne
garantit pas l’unicité face à deux processus concurrents. Il n’existe pas de
lock distribué. `approval_record` est une référence textuelle, pas une
authentification humaine ni une preuve que l’approbation est valide. Les tests
de rollback utilisent un état mocké en mémoire; aucune expérience ne crée un
champion réel.

### 5.6 Résolution MLflow — `mlops/mlflow/serving.py`

`ResolvedClassificationModel` transporte nom, version, run source, provenance,
famille, version anonymiseur et pipeline.
`resolve_classification_model(name, version=None, alias=None,
allow_synthetic=False, expected_anonymizer_version="1.0.0")` exige exactement
une sélection, trouve une version READY, vérifie tags et run source, compare
provenance, refuse synthetic par défaut. Avant load, télécharge le fichier
`MLmodel` comme YAML non exécuté et exige flavor sklearn `skops` avec une seule
trusted type : `PIIAnonymizer`. Il charge ensuite le modèle, vérifie le type
Pipeline et le transformer/version. Les erreurs de résolution et de chargement
sont des catégories distinctes.

`predict_resolved_model(resolved, text)` refuse chaîne vide/blanche, prédit un
label; exceptions d’exécution remplacées par erreur générique. Ne journalise
pas l’entrée. Cette fonction est un helper Python, pas un serveur API.

### 5.7 Évaluation RAG/anomalie — fonctions, sans pipeline

- `evaluate_retrieval(relevant_by_query, retrieved_by_query, k, ...)`
  (`mlops/evaluation/rag_metrics.py:9`) calcule Recall@K, MRR, nDCG@K depuis
  IDs documents jugés pertinents et récupérés. Déduplique les résultats dans
  l’ordre, coupe à K, refuse un ensemble vide ou query sans jugement pertinent.
  Citation correctness, groundedness et latency moyenne ne sont renvoyées que
  si valeurs explicitement observées. Ne génère ni ne juge des réponses LLM.
- `evaluate_anomalies(y_true, y_pred, detection_latencies_seconds=None)`
  (`mlops/evaluation/anomaly_metrics.py:11`) calcule précision/rappel/F1
  binaire avec anomalie positive 1, FPR s’il existe des négatifs, et latence
  moyenne uniquement si mesures passées. Exige labels véritables/predits non
  vides alignés. Ce n’est pas un algorithme d’anomalie.
- `investigations_required(observed, thresholds=None)` compare les observations
  à `MonitoringThresholds`; manquantes/non finies génèrent un motif. Ne lance
  pas d’entraînement.
- `create_data_drift_report(reference_data, current_data, output_path)` appelle
  Evidently si installé et sauvegarde HTML; aucune collecte/scheduling n’est
  implémentée. Pas exécuté ici, car aucune donnée n’a été fournie.
- `retraining_investigation_reasons(...)` délègue aux règles de seuils et
  retourne les raisons. Aucun retraining.

---

## 6. Scripts, Docker, dépendances et CI

### 6.1 Scripts importants

| Fichier | Logique réelle et prudence |
| --- | --- |
| `scripts/01_data_preparation.py` | `load_datasets()` lit deux CSV sous `data/raw`. `clean_text` nettoie retours/lignes/espaces; `normalize_categories` normalise colonnes; `anonymize_text` regex email/téléphone seulement; `prepare_multilingual` nettoie, supprime doublons et compose subject/body mais n’anonymise pas; `prepare_customer` supprime nom/email en colonnes et masque email/téléphone dans champs connus; `create_common_schema` aligne certaines colonnes; `generate_quality_report` écrit CSV de qualité; `export_datasets` écrit préparés/model-ready; `main` chaîne tout. **Effets** : création de `data/processed` lors de l’import, puis lecture et écritures lors de `main`. Non lancé. |
| `scripts/train_classification.py` | Parse `--data-dir`/`--output`, charge les splits du monde réel par défaut, entraîne LinearSVC, évalue validation, sauvegarde pipeline, affiche métriques/config. Ne mesure pas test final. Non lancé. |
| `scripts/synthetic_classification_baseline.py` | Définit 48 exemples fictifs (4 labels × 3 langues × 4 phrases), identifiants SYNTH, PII fictives. Stratification par label/langue en 24/12/12, contrôles de chevauchement ID/texte. Entraîne LinearSVC, valide, évalue test gelé, contrôle vocabulaire, joblib temp et parité reload. |
| `scripts/track_synthetic_classification.py` | Fit les deux estimateurs train, sélectionne avec macro F1 validation puis accuracy puis LinearSVC, évalue test seulement après sélection, logue les deux runs et test uniquement pour le choisi; vérifie tags, params, métriques/artifacts et absence de marqueurs source. Pas Registry. |
| `scripts/register_synthetic_classification_candidate.py` | Rejoue dataset synthétique, logue modèle `skops`, enregistre modèle, assigne `candidate` de manière explicite. Minimum `f1_macro=0.0` est seulement mécanique, pas seuil ACSS. Opération mutative durable. |
| `scripts/train_demo_classifier.py` | Utilise `sklearn.datasets.load_iris`, LogisticRegression, split stratifié. Logue exemple numérique Iris, métriques et modèle; option registration requiert explicitement un seuil. Ce n’est ni ticket synthétique ni validation ACSS. |
| `scripts/train_all_models.py`, `scripts/prepare_data.py`, `scripts/ingest_knowledge.py`, `scripts/seed_database.py` | Inventoriés; les scripts ciblés à ce nom ne fournissent pas le pipeline IA annoncé dans le checkout (les principaux fichiers sont placeholders/vides). Vérifier taille avant d’inférer fonction du nom; non lancés. |

### 6.2 Docker et PostgreSQL

`docker-compose.yml` décrit **deux services seulement** : `mlflow-db`
(PostgreSQL 16) et `mlflow`. Les secrets sont passés via
`POSTGRES_PASSWORD_FILE`/secret monté; le mot de passe vient de
`MLFLOW_DB_PASSWORD`. Volumes nommés : `mlflow_db_data`, `mlflow_artifacts`.
Le port de MLflow se lie à `127.0.0.1`.

`mlops/Dockerfile` installe Python 3.11, MLflow et psycopg2; exécute en user
non-root `mlflow`. `mlops/mlflow_server_entrypoint.py` lit le secret,
`build_backend_store_uri` utilise `sqlalchemy.engine.URL.create` pour encoder
les composants URI, puis appelle le CLI MLflow en processus pour éviter de
placer l’URI complète dans les arguments du processus.

Configuration statique et URI ont fait l’objet de tests antérieurs. Cela ne
prouve pas la disponibilité Docker/Engine, le démarrage PostgreSQL, la santé
des conteneurs, la persistance après redémarrage, ni connexion serveur. Dans
le contexte Codex de ce projet, l’accès Docker a déjà échoué par permissions
du named pipe Windows; aucun déploiement Docker n’est considéré validé.

### 6.3 Dépendances

- `requirements-mlops.txt` : MLflow 3.17.2, psycopg2-binary 2.9.11,
  scikit-learn 1.7.2, phonenumbers 9.0.43.
- `requirements-mlops-dev.txt` ajoute pytest et inclut requirements MLOps.
- `requirements-monitoring.txt` ajoute Evidently, optionnel.
- `requirements-transformers.txt` pose une plage Transformers; PyTorch doit
  être choisi selon CPU/CUDA, et n’est pas installé par le coeur MLOps.
- `requirements-dev.txt` liste les bibliothèques data science/notebook.
- `backend/requirements.txt` est vide, cohérent avec le backend non implémenté.

### 6.4 GitHub Actions

- `.github/workflows/ci.yml` se déclenche sur push et PR, mais son job valide
  principalement l’entrypoint/config Compose et `tests/unit/test_compose_config.py`.
- `.github/workflows/model_validation.yml` cible `Aziz` au push et PR vers
  `main`, avec `contents: read`; les chemins et tests listés couvrent surtout
  `mlops/`, la démo Iris, tests métriques/tracking/XLM-R.
- Les fichiers `ai_engine/classification/**`, `tests/unit/test_classification*.py`,
  `test_pii_anonymizer.py` et les tests du baseline ne figurent pas dans ce
  workflow observé. Ainsi la nouvelle chaîne de classification/inférence
  n’est pas couverte par le workflow model-validation actuel; un changement CI
  sera nécessaire si l’équipe veut l’exécuter sur PR.

---

## 7. Parcours d’exécution détaillés

### 7.1 Chargement/validation (sans ouvrir les CSV ici)

```mermaid
sequenceDiagram
  participant CLI as train_classification.py
  participant Loader as load_classification_splits
  participant Split as _load_split
  participant FS as CSV file system
  CLI->>Loader: load_classification_splits(data_dir)
  loop train, validation, test
    Loader->>Split: path + split_name
    Split->>FS: is_file / read_csv(dtype=string)
    FS-->>Split: DataFrame
    Split->>Split: colonnes, missing, blanks, IDs, labels
    Split-->>Loader: texte/labels + sets privés IDs/textes
  end
  Loader->>Loader: comparer IDs/textes entre splits
  Loader-->>CLI: ClassificationSplits ou exception
```

Entrée : trois CSV préparés, colonnes `ticket_id`, `ticket_text`, `type`.
Sortie : tuples de textes/labels. Erreurs : fichiers absents, CSV invalide,
schema/missing labels invalides, doublons d’ID, overlaps inter-splits. Les
exceptions n’affichent pas de valeur de ticket ou d’ID.

### 7.2 Préparation ancienne et anonymisation

```mermaid
flowchart TD
  A[01_data_preparation.main] --> B[load_datasets]
  B --> C[prepare_multilingual]
  B --> D[prepare_customer]
  C --> E[clean_text + normalize_categories + ticket_text]
  D --> F[drop direct columns]
  F --> G[anonymize_text email/phone regex]
  G --> H[common schema + exports + quality reports]
```

Exemple fictif : `prepare_customer` reçoit un champ sujet/description, nettoie
les retours et espaces, remplace certaines formes d’email/téléphone par des
placeholders et construit `ticket_text`. **Le même niveau d’anonymisation ne
s’applique pas à `prepare_multilingual`**, et la regex legacy ne détecte pas
URL/IP/noms/organisations. Le composant de production classification
`PIIAnonymizer` est plus riche, mais ne doit pas être confondu avec ce script.
Le script n’a pas été exécuté; les entrées réelles n’ont pas été consultées.

### 7.3 Construction, fit et évaluation

```mermaid
sequenceDiagram
  participant S as run_classification_service
  participant T as train_classification_model
  participant B as build_classification_pipeline
  participant P as sklearn Pipeline
  participant E as evaluate_classifier
  S->>T: training_data.texts, labels, config
  T->>B: config
  B-->>T: PII → TF-IDF → classifier
  T->>P: fit(train_texts, train_labels)
  P-->>T: fitted pipeline
  T-->>S: model, duration, sample_count, effective config
  S->>E: model, validation.texts, validation.labels
  E->>P: predict(validation_texts)
  E-->>S: 5 metrics + report + confusion matrix + labels
  S-->>S: code provenance + dataset metadata
```

La séparation des splits se fait dans le script/test qui fournit les données.
`train_classification_model` ne lit pas de validation/test. Le pipeline ajuste
TF-IDF dans son `.fit` sur train; l’anonymiseur est stateless. L’évaluation
calcule les métriques après prédiction sur validation. `run_classification_service`
peut ensuite retourner le tout ou appeler l’adaptateur MLflow.

Exemple d’objet de configuration :

```python
config = ClassificationEstimatorConfig(
    estimator="LinearSVC",
    tfidf=TfidfSvmConfig(max_features=5_000, ngram_range=(1, 2)),
)
```

L’exemple ne lit aucune donnée par lui-même; il construit simplement les
paramètres effectifs.

### 7.4 Sauvegarde et chargement local

```mermaid
flowchart LR
  M[Fitted sklearn Pipeline] --> Save[save_classifier]
  Save --> Joblib[joblib.dump — artifact local]
  Joblib --> Load[load_classifier]
  Load --> Deserialize[joblib.load]
  Deserialize --> Validate[type/steps/check_is_fitted]
  Validate --> Predict[predict_text ou Pipeline.predict]
```

L’objet sérialisé contient l’étape PII, le vocabulaire et poids IDF du
vectorizer fitted, et le classifieur fitted. Ce n’est pas le CSV source ni un
jeu d’exemples. Joblib n’est pas sûr pour un artifact non fiable. Les tests
locaux synthétiques comparent les prédictions avant/après reload. Le contrôle
`load_classifier` qui teste type et étapes se produit **après** désérialisation.

En parallèle, le tracking MLflow utilise `skops` pour le chemin Registry; le
trusted-type allowlist strict ne rend pas l’origine globale du fichier fiable,
mais limite les types customs qu’il peut charger. Version anonymiseur
`1.0.0` est aussi vérifiée; un artefact historique sans état versionné peut
être classé `unversioned` par l’anonymiseur local.

### 7.5 Tracking MLflow

```mermaid
sequenceDiagram
  participant Adapter as log_classification_result
  participant H as start_experiment_run
  participant ML as MLflow client
  participant DB as SQLite metadata
  participant Art as artifact location
  Adapter->>H: component, parameters, tags
  H->>ML: configure URI + ensure experiment
  ML->>DB: create/retrieve experiment
  H->>ML: start run + log parameters
  Adapter->>ML: validation metrics, tags, aggregate JSON
  ML->>DB: run/params/metrics/tags
  ML->>Art: JSON reports/config
  ML-->>Adapter: run_id
```

`Experiment` nom stable, `Run` avec ID, paramètres et tags. Métriques validation
sont calculées par l’évaluation, non inventées par tracking. Les artifacts
contiennent reports/configurations agrégés et n’ont pas de textes source. La
fonction d’adaptateur peut aussi logger le modèle, mais ce n’est pas son défaut.

### 7.6 Enregistrement et alias

```mermaid
flowchart TD
  A[run_id + model_name + minimums] --> B[validate_metrics sur le run]
  B --> C[trouver un Logged Model READY]
  C --> D{version matching déjà enregistrée ?}
  D -->|identité et métriques concordent| E[retourner version existante / réparer tags absents]
  D -->|conflit ou plusieurs versions| X[échouer — réconciliation manuelle]
  D -->|aucune| F[register models:/model_id]
  F --> G[tag provenance, métriques, lifecycle]
  G --> H[version READY sans alias]
  H --> I[promote_model explicite]
  I --> J[candidate ou champion, opérations séparées]
```

Une registration peut échouer après création mais avant tous les tags; le retry
séquentiel peut réparer les tags manquants si l’identité correspond. Deux
processus simultanés restent une course potentielle.

### 7.7 Promotion/rollback

Promotion : charger version READY → revalider snapshot et minimums → si
`champion`, vérifier provenance, refuser synthetic, exiger approval record →
écrire alias → synchroniser tags lifecycle. Alias et tags ne sont pas
transactionnels.

Rollback : version cible READY + métriques présentes → champion existant →
vérifier cible plus ancienne → tag d’intention → changer champion → synchroniser
lifecycle → raison → enlever intention. Le test de reprise utilise un mock
d’alias et simule un échec de tag. Ce n’est pas une validation d’un rollback
réel sur service PostgreSQL.

### 7.8 Résolution et inférence

```mermaid
sequenceDiagram
  participant Client as Caller/backend futur
  participant Core as ClassificationInferenceService
  participant Resolver as injected resolver / MLflow serving
  participant Model as sklearn Pipeline
  Client->>Core: ModelSelection(version OU alias) + texte(s)
  Core->>Core: valider forme, contenu, taille
  Core->>Resolver: sélection explicite
  Resolver->>Resolver: modèle READY, provenance, source run, anonymiseur, skops
  Resolver-->>Core: modèle + métadonnées
  Core->>Core: vérifier allowlist provenance et identité demandée
  Core->>Model: predict(texts)
  Model->>Model: PII → TF-IDF → classifieur
  Model-->>Core: label(s)
  Core-->>Client: labels + identité/provenance anonymiseur
```

Batch : le code valide tous les éléments avant la résolution, refuse liste
vide, non-string, blanc, trop long ou taille dépassée; si un item échoue, aucun
résultat partiel n’est retourné. La séquence de labels garde l’ordre d’entrée.
Version explicite doit correspondre exactement au modèle résolu; aucun fallback.

### 7.9 FastAPI

`backend/app/main.py`, `backend/app/api/v1/ai.py`, `backend/app/schemas/ai.py`,
`backend/app/api/router.py`, leurs fichiers voisins et
`tests/integration/test_api.py` sont vides dans le checkout. Il n’existe donc
pas de flux FastAPI à reconstituer, ni de schéma HTTP effectif, startup hook,
dependency injection ou test API opérationnel. `ClassificationInferenceService`
est une interface Python future, pas un endpoint.

---

## 8. Choix d’architecture et alternatives

### TF-IDF + LinearSVC

- **Pourquoi ici :** rapide, peu coûteux, interprétable au niveau vocabulaire,
  et adapté comme baseline de classification texte. Pas de téléchargement de
  poids ni GPU requis.
- **Alternative LogisticRegression :** probabilités `predict_proba` possibles,
  pratiques si l’UX exige un score ou abstention calibrée. Résultat synthétique
  comparé, mais aucun seuil métier évalué.
- **Alternative XLM-R :** utile si contexte multilingue/sémantique/orthographe
  est important; coût CPU/GPU, dépendances et provenance modèle plus lourdes.
  L’adaptateur MLflow existe, entraînement/évaluation XLM-R non présent.
- **TF-IDF faiblesse :** vocabulaire lexical, OOV, formes flexionnelles et
  paraphrases; n’encode pas la structure de langue comme un modèle contextuel.

### Pipeline sklearn et séparation des rôles

Le preprocessing est un `TransformerMixin` dans le même Pipeline pour que
train/prédiction partagent les règles. Une alternative serait transformer les
CSV hors ligne avant le modèle, mais il faudrait garantir les mêmes versions
et éviter qu’un preprocessing serving diverge. Service fait orchestration;
tracking reste optionnel et séparé pour que ML fonctionne indépendamment.

### Macro vs weighted

Macro montre la moyenne par classe sans pondérer par support, utile en
déséquilibre. Weighted reflète la distribution observée et peut être dominée
par la classe majoritaire. Les deux sont complémentaires; aucune ne constitue
seule une gate produit.

### SQLite vs PostgreSQL

SQLite local simplifie les tests isolés sans service externe. PostgreSQL
supporte un service partagé multi-processus et Compose fournit un chemin de
déploiement. Test SQLite ne prouve ni concurrence transactionnelle du Registry
sur toutes configurations, ni santé/permissions/persistance Docker. La
configuration des expériences/artifact roots existantes peut différer du
nouveau défaut : lors de l’exécution précédente, DB était
`.mlflow/mlflow.db`, mais l’expérience existante pointait ses artifacts vers
`mlruns/1`; MLflow ne migre pas automatiquement l’artifact location d’une
expérience déjà créée.

### PII déterministe vs NER

Regex/parsers sont explicables, rapides, testables, sans modèle additionnel;
ils manquent les noms, organisations et formats inconnus. Un NER peut élargir
la couverture mais introduit langue, modèle, données d’entraînement,
faux-positifs, coût et nouveau risque de confiance. Aucun NER ni garantie
d’anonymisation totale n’est présent.

### Registry aliases

Les versions immuables avec aliases rendent les déploiements lisibles et
facilitent rollback. Une alternative est une config deployment qui pointe vers
une version fixe; elle est plus explicite/reproductible mais demande une
modification de config pour chaque rollout. Quelle que soit l’approche,
alias mutation + tags doivent être orchestrés/monitorés comme opérations
partielles, pas comme transaction.

---

## 9. Sécurité, confidentialité et gouvernance

1. **Données synthétiques ≠ données métier.** Le jeu synthétique a 48 phrases
   écrites à la main, 4 classes, 3 langues et split équilibré 24/12/12. Il
   valide la logique et sérialisation; ses scores parfaits ne disent rien sur
   les tickets réels.
2. **Données réelles.** Aucune autorisation explicite, durée de conservation,
   suppression, seuils d’acceptation ou publication de métriques n’a été
   vérifiée dans le code. Aucun CSV ni split réel consulté ici.
3. **PII.** Le transformer détecte email, téléphone validé, URL, IPv4/IPv6;
   ne couvre pas noms, organisations et IDs métier. Regex ne garantit pas
   absence de PII. La préparation legacy anonymise de façon moins complète et
   pas le dataset multilingue.
4. **Logging.** L’allowlist de paramètres/tag et le helper détectent des
   patterns probables; l’arbitraire du contenu de modèle/config n’est pas
   inspecté exhaustivement. Ne jamais logger ticket brut/anonymisé,
   prompt/document ou exemple de prédiction.
5. **Artefacts.** Pipeline stocke vocabulaire appris. Même anonymisé, vocabulaire
   rare peut révéler des fragments sensibles si l’anonymisation rate. Les
   reports actuels sont agrégés; la politique d’accès/rétention de l’artifact
   store doit être définie avant donnée réelle.
6. **Serialization.** `joblib.load` d’un fichier non fiable peut exécuter du
   code. MLflow `skops` applique type allowlist stricte, mais origine, contrôle
   d’accès, checksum et compatibilité runtime restent requis.
7. **Provenance.** Tags identifient run/dataset/code et état dirty; tag ne
   vérifie pas par lui-même la vérité de la provenance ni l’autorisation du
   dataset.
8. **Avant évaluation réelle :** approbation responsable des données, but et
   champ autorisés, personnes/environnement autorisés, conservation et
   suppression, politique de métriques agrégées, langues/catégories et
   annotation, seuils explicites, volumes minimaux, règle de décision et plan
   d’incident sont nécessaires.

---

## 10. État réel, preuves et dette technique

### Tableau de statut

| Domaine | Statut factuel |
| --- | --- |
| Préparation legacy | Implémentée, mais jamais exécutée ici; accès raw et anonymisation partielle; effet de création de dossier à l’import. |
| Loader splits Classification | Implémenté; tests utilisent fichiers temporaires; CSV ACSS et distributions réelles non vérifiés dans cette analyse. |
| PII + TF-IDF + LinearSVC | Implémenté; testé synthétiquement; aucun fit réel autorisé/vérifié. |
| LogisticRegression | Configurée dans même pipeline, comparée sur dataset synthétique. |
| Rapports métriques classification | Implémentés à partir des vrais labels fournis; tests synthétiques. |
| Persistance joblib | Implémentée et parity test synthétique; artifact non fiable dangereux. |
| MLflow local | Client, helpers et expérimentations synthétiques exécutés. Ce n’est pas PostgreSQL/Docker. |
| Modèle Registry | Code d’enregistrement/reprise/alias; synthetic candidate existe d’une phase antérieure dans le store local partagé; tests de rollback mockés. Champion non créé. |
| Inference Python | Contract service et resolver MLflow testés sur modèle synthétique/temp SQLite; aucun API ou service d’application. |
| XLM-R | Adapter de logging seulement; pas d’entraînement ni de téléchargement de poids vérifié. |
| RAG | Métriques retrieval implémentées; pipeline IA absent. |
| Anomaly detection | Métriques binaires et thresholds seulement; détecteur/feature engineering/training absents. |
| Monitoring | Rapport Evidently facultatif et seuils unitaires; aucun feed, dashboard, scheduler, latency collector. |
| Backend/FastAPI | Non implémenté : fichiers Python à zéro octet et requirements vides. |
| Docker/production | Compose et Dockerfile existent, validation statique antérieure; Engine/services/postgres/persistence E2E non vérifiés dans ce contexte. |
| CI | Tests MLOps génériques/Compose, pas suite classification/PII/inférence dans workflow observé. |

### Tests réellement exécutés — provenance de preuve

Lors de la tâche Phase 3.5 précédente, le résultat terminal rapporté était
**85 tests ciblés réussis, 14 avertissements de dépréciation** (MLflow,
SQLAlchemy/Starlette et écriture YAML), avec Ruff et `compileall` réussis.
Les tests visés incluaient classification, service, inference, Registry, PII,
tracking baseline synthétique, tracking MLflow et metrics. Ils sont tests
unitaires/intégration de composant, pas production. Dans le présent audit
lecture seule, aucun test n’a été relancé.

Une exécution antérieure de `scripts/track_synthetic_classification.py` a
créé deux runs FINISHED synthétiques dans `acss-auto-triage` : LinearSVC
`d8eec4d251dc46389d2ec1f0432c2067` et LogisticRegression
`ef4f0ba29ddc4ef1a7242a13e782badf`; résolution REST directe sur le serveur
local a été vérifiée pour ces IDs. Cela valide un chemin client→SQLite local,
pas Docker/PostgreSQL. Les métriques étaient à 1.0 sur ce dataset jouet et ne
sont pas résultats ACSS. Aucun Registry/alias n’a été utilisé par ce script de
tracking.

### Dette technique à expliquer en entretien

- README décrit encore un snapshot avec classification vide; il est en retard
  sur le code de `Aziz` pour classification et contrat d’inférence.
- Les docs d’architecture citent ce qui est visé; vérifier le code pour savoir
  si l’intégration a réellement été faite.
- Les workflow paths CI ne couvrent pas la nouvelle classification/PII.
- Tagging convention XLM-R diverge du contrat commun.
- `script 01` est monolithique, peu typé, imprime les colonnes, a effet à
  l’import et ne partage pas le PII transformer sklearn.
- Idempotence Registry n’est que séquentielle; alias/tags ne sont pas atomiques.
- Approval record n’est pas authentifié.
- Backend API, observabilité, auth, rate limits, version pinning serve,
  model cache/lifecycle et service health inexistants.
- Limites de requêtes 10 000/128 sont propositions techniques codées; le
  produit doit les approuver.
- Aucun critère d’acceptation métier sur données réelles; aucune validation
  production.

---

## 11. Questions d’entretien avec réponses

### 11.1 Pourquoi placer PII avant TF-IDF ?

Le vectorizer apprend son vocabulaire pendant `fit`. Si une adresse, un email
ou identifiant passe avant la vectorisation, il peut devenir une feature ou
un token dans l’artefact. Pipeline rend la même transformation appliquée au
train et à la prédiction. Cela réduit les fuites connues mais ne prouve pas
l’absence de toute PII, car règles et catégories restent incomplètes.

### 11.2 Comment démontres-tu qu’il n’y a pas de fuite validation/test dans fit ?

`train_classification_model` ne reçoit que `train_texts/train_labels`, puis
`model.fit` ajuste toute la Pipeline. La validation arrive ensuite à
`evaluate_classifier`. Les tests contrôlent le vocabulaire et le comportement
de pipeline. Il faut aussi vérifier les splits par IDs/textes; le loader le
fait pour doublons exacts inter-splits. Je ne prétends pas avoir inspecté les
CSV réels.

### 11.3 Pourquoi macro-F1 et weighted-F1 ?

Macro-F1 donne le même poids aux classes, utile si déséquilibrées. Weighted
F1 pondère par support et reflète mieux le volume observé. Présenter les deux
et matrice/report évite de cacher une classe faible. Un score synthétique ne
constitue pas un seuil métier.

### 11.4 Pourquoi `LinearSVC` ?

Baseline efficace sur vecteurs TF-IDF sparse, faible coût d’entraînement et
pas de modèle lourd. Sa marge fonctionne souvent bien pour classification
texte classique. `LinearSVC` n’offre pas directement `predict_proba`; pour
probabilités calibrées, comparer LogisticRegression ou calibration sur un
jeu dédié.

### 11.5 Que sérialise joblib ?

Le Pipeline fitted entier : transformer PII, vocabulaire/idf du vectorizer et
estimateur. `joblib` convient aux objets numpy/sklearn mais son chargement
exécute une désérialisation non sûre sur fichier hostile. L’API doit charger
uniquement un artefact authentifié/contrôlé; MLflow path utilise `skops` avec
une allowlist étroite.

### 11.6 Quelle différence entre run, Logged Model et Registry version ?

Run porte paramètres/metrics/tags/artifacts d’une exécution. Logged Model
représente l’artefact modèle lié à un run. Registration crée une version sous
un nom stable du Registry; alias mutable peut pointer sur cette version. Un
run réussi n’est pas nécessairement un modèle Registry, et une version n’est
pas automatiquement champion.

### 11.7 Comment une expérience retrouve-t-elle ses runs ?

Configuration choisit URI, helpers assurent l’expérience, `start_experiment_run`
démarre le run, logue params/tags et le termine à la sortie du context manager.
Les métriques passent par validation finitude; artifacts par chemin safe.
Ensuite `MlflowClient` recherche par nom d’expérience ou run ID. L’UI est une
vue; elle ne change pas le stockage sous-jacent.

### 11.8 Est-ce que `register_run_model` fixe candidate ?

Non. Il valide le run, enregistre le Logged Model et met des tags. L’alias
nécessite `promote_model(..., alias="candidate")`, appel explicite séparé.
La création de champion a d’autres préconditions et une approbation référencée,
mais la chaîne de référence n’est pas authentifiée.

### 11.9 Que veut dire rollback fiable ici ?

La fonction conserve les versions et écrit une intention avant l’alias. Elle
peut reprendre certains échecs avec même cible/motif. Les appels backend
restent séparés et concurrents peuvent intervenir. Les tests actuels mockent
l’alias; je ne présente pas cela comme rollback PostgreSQL transactionnel.

### 11.10 RAG est-il prêt à intégrer ?

Non. `evaluate_retrieval` calcule Recall@K/MRR/nDCG depuis des jugements,
mais `ai_engine/rag` est vide. Il manque ingestion, version corpus/index,
embeddings, retrieval, génération, évaluations explicites et adapter MLflow.

### 11.11 Anomalie est-elle implémentée ?

Pas comme détecteur. `evaluate_anomalies` calcule precision/recall/F1 si labels
et `investigations_required` compare mesures/seuils. Les modules detector,
features, train et event processor font zéro octet.

### 11.12 Quel est le risque PII principal ?

Le vocabulaire TF-IDF et les erreurs/observabilité peuvent révéler du texte si
les règles manquent une valeur. Les regex ne détectent pas noms, organisations,
IDs inconnus ni toute forme multilingue. Il faut validation gouvernée/annotée
sur échantillon autorisé, agrégation des comptes et aucune conservation de
texte brut; cette validation reste bloquée en l’absence d’approbation.

### 11.13 SQLite suffit-il pour production ?

Il suffit pour certains tests locaux mono-processus. PostgreSQL est plus
adapté au service partagé et concurrence, mais Compose ne prouve pas son
fonctionnement. Il faut validation connectivité, santé, access control,
artifact storage, restart/persistence et opérations concurrentes.

### 11.14 Que signifie un working tree dirty dans provenance ?

Le commit HEAD n’identifie pas seul les modifications non commitées. Le service
tague `git:<short>+dirty` et état `working-tree-modified`; il ne prétend pas
qu’un run est reproductible depuis un commit clean inexistant.

### 11.15 Pourquoi l’API est absente alors qu’un contrat existe ?

Le contrat `ClassificationInferenceService` fournit une interface de Python
portable et un resolver injectable; `backend/app/main.py` et routes sont vides.
Un contrat réduit le couplage et peut être testé sans FastAPI. Une étape
future doit ajouter schémas/auth/log redaction/startup model resolver et tests
API sans autoriser par défaut un alias/jeu synthétique.

---

## 12. Exercices de débogage et conception

### Exercice A — fuite de vocabulaire

**Symptôme :** token synthétique d’email apparaît dans `tfidf.vocabulary_`.

1. Examiner `PIIAnonymizer.detect` / pattern qui aurait manqué la forme.
2. Vérifier ordre des étapes dans `build_classification_pipeline`.
3. Vérifier l’objet entraîné vient du Pipeline complet, pas d’un vectorizer fit
   séparé.
4. Ajouter un test synthétique ciblé et agrégé, jamais imprimer un ticket.
5. Incrémenter version anonymiseur si règles changent; tester ancien artefact.

### Exercice B — macro-F1 manquant

**Cause à rechercher :** mauvais clé ou métrique non calculée au moment du run.
`validate_metrics` refuse une valeur absente. Ne pas loguer 0 en remplacement.
Tracer provenance de la métrique et le split calculé; corriger l’évaluateur ou
arrêter la registration.

### Exercice C — registration duplicate

**Cause :** crash après création de version avant tags, puis retry. Inspecter
run ID, source model-id, tags et statut READY. Retry avec même inputs; helper
peut retrouver et compléter tags. Si plusieurs versions identiques ou conflit,
arrêter et réconcilier; ne pas supprimer/écraser automatiquement. Deux processus
concurrents nécessitent lock externe ou clé idempotence transactionnelle.

### Exercice D — modèle load fail

Vérifier version READY, fichier `MLmodel`, format skops, liste trusted-types,
version anonymiseur et versions Python/sklearn. Ne pas élargir à tous les types
ou basculer vers pickle pour faire disparaître l’erreur.

### Exercice E — UI ne montre pas run

Vérifier même tracking URI, même experiment id, backend DB, artifact location,
run ID et statut. L’UI peut pointer vers un autre backend même si l’endpoint
health répond. Vérifier run ID directement à l’API/client plutôt que d’inférer
que UI active = bon backend.

### Scénario architecture — endpoint de classification

1. Garder modèle/inference core indépendants de FastAPI.
2. Injecter un resolver configuré par version ou alias explicite, jamais
   fallback champion/candidate.
3. Définir provenance allowlist et limites avec data owner/backend owner.
4. Schéma Pydantic valide types/volume; ne logue ni corps requête ni réponse.
5. Mapper erreurs contractuelles vers statuts HTTP convenus sans echo de texte.
6. Tests API utilisent modèle synthetic en temp store/test resolver; déploiement
   exige identité de modèle approuvée et infrastructure validée.

### Scénario architecture — observabilité sans PII

Mesurer durée avec horloge monotone, taille de batch et statut, version modèle,
sans requête/texte/prédiction. Agréger labels de façon gouvernée. Appliquer
sampling/retention et contrôler access. Comparer observations à seuils
explicitement approuvés; les alertes demandent investigation et ne déclenchent
pas automatiquement retraining.

---

## 13. Examen blanc — 20 questions

Réponds sans lire le corrigé, puis compare avec la section suivante.

1. Quelles sont les trois partitions et quelle fonction ajuste TF-IDF ?
2. Pourquoi l’anonymiseur se trouve avant TF-IDF dans le même sklearn Pipeline ?
3. Quels contrôles `load_classification_splits` réalise-t-il, et lesquels ne réalise-t-il pas ?
4. Que mesure la durée retournée par `train_classification_model` ?
5. Différence entre macro-F1 et weighted-F1 ?
6. Pourquoi ne faut-il pas remplacer une métrique manquante par zéro ?
7. Quel contenu précis trouve-t-on dans le modèle joblib ?
8. Pourquoi `load_classifier` n’est-il pas sûr pour un fichier non fiable malgré ses vérifications de type ?
9. Quels éléments sont stockés sur un MLflow Run ?
10. Différence entre Logged Model et Registered Model Version ?
11. `register_run_model` affecte-t-il l’alias `candidate` ?
12. Quelles règles supplémentaires s’appliquent à l’alias `champion` ?
13. Pourquoi l’enregistrement ou la promotion ne sont-ils pas transactionnels ?
14. Quelle garantie d’idempotence existe et quelle garantie n’existe pas ?
15. Quelles protections le MLflow model resolver applique avant de charger ?
16. Un test SQLite de Registry prouve-t-il la persistance Docker/PostgreSQL ?
17. Que fait réellement le code RAG ?
18. Que fait réellement le code anomaly detection ?
19. FastAPI est-il présent ? Quelle preuve vérifie-t-on au lieu de se fier au nom des fichiers ?
20. Que peux-tu conclure d’une accuracy de 1.0 sur synthetic-v1 ?

---

## 14. Corrigé séparé

1. Train, validation, test. Le Pipeline est ajusté par
   `train_classification_model` → `model.fit`; TF-IDF apprend alors sur
   l’entrée train seulement.
2. Pour conserver le même prétraitement à l’entraînement et à l’inférence, et
   empêcher le vocabulaire d’apprendre les valeurs détectables avant masque.
3. Colonnes, types string, valeurs absentes/blanches, labels, IDs dupliqués,
   intersections exactes inter-splits. Pas fuzzy duplicates, provenance,
   autorisation, qualité sémantique ou détection complète PII.
4. Temps de `model.fit` uniquement, chronométré par `perf_counter`, pas
   préparation/validation/MLflow.
5. Macro pondère classes également; weighted pondère par support.
6. Zéro est une mesure différente d’absence de mesure; cela biaise comparaison
   et peut faire passer des gates.
7. Transformer PII et version, état fitted TF-IDF (vocabulary/idf), estimateur
   fitted et paramètres Pipeline.
8. `joblib.load` désérialise avant le contrôle du type; pickle-compatible peut
   exécuter du code.
9. Run ID/status/experiment, parameters, metrics, tags, artifacts et modèles
   logués éventuels.
10. Logged Model est l’artefact lié à un run; Registered Model est un nom
    registry qui contient des versions immuables.
11. Non. Registration ne crée pas d’alias; `promote_model(..., alias=...)` le
    fait explicitement.
12. Provenance run/version égale et non-synthetic, métriques passent seuils,
    référence approval non vide. Référence pas authentifiée par helper.
13. Ce sont plusieurs appels backend: créer version, écrire tags, déplacer
    alias, synchroniser lifecycle tags; échec peut laisser état partiel.
14. Retry séquentiel d’un même run/name/source/métriques peut retrouver et
    réparer tags; pas de lock distribué ni d’unicité garantie en concurrence.
15. Version/alias explicite, READY, source/provenance tags et run cohérents,
    provenance allowlist (synthetic off par défaut), `skops`, PII-only
    trusted-type, modèle Pipeline et version anonymiseur.
16. Non. Docker/Postgres, réseau, volumes, health/persistence doivent être
    testés réellement; Docker Engine inaccessible dans contexte d’exécution.
17. Les modules AI RAG sont vides. Seule `evaluate_retrieval` calcule métriques
    sur jugements déjà fournis.
18. Les modules AI detector/train/features sont vides. Métriques binaires et
    helpers de seuils seulement.
19. Non. `main.py`, routes, schemas et tests API font zéro octet; un contrat
    Python d’inférence n’est pas une API.
20. Seulement que le petit corpus synthétique rend la séparation facile dans
    cette expérience; rien de fiable sur performance ACSS réelle.

---

## 15. Glossaire

| Terme | Définition courte |
| --- | --- |
| **Artifact** | Fichier immuable associé à un run ou modèle. |
| **Alias** | Pointeur mutable Registry vers une version. |
| **Batch** | Plusieurs textes prédits en un même appel vectorisé. |
| **Candidate** | Alias de modèle à examiner; pas preuve de validation business. |
| **Champion** | Alias conventionnel de version approuvée; dans ce code, contrôles explicites mais approbation non authentifiée. |
| **Confusion matrix** | Comptes croisés vrai label/prédiction. |
| **Dataset leakage** | Information du split validation/test influe sur entraînement/sélection. |
| **F1 macro** | Moyenne non pondérée des F1 par classe. |
| **F1 weighted** | Moyenne F1 pondérée par support de classe. |
| **Idempotence** | Répéter la même opération ne crée pas un nouvel effet. Garantie ici séquentielle et limitée. |
| **Logged Model** | Modèle logué dans un run, pas nécessairement registry. |
| **MLflow Experiment** | Conteneur logique de runs. |
| **Model Registry** | Noms de modèle et versions enregistrées. |
| **nDCG@K** | Mesure de ranking qui pondère l’ordre des documents pertinents. |
| **PII** | Donnée pouvant identifier une personne. |
| **Precision** | Part des prédictions positives qui sont correctes. |
| **Recall** | Part des éléments positifs véritables retrouvés. |
| **Run** | Une exécution expérimentale traçable. |
| **SQLite/PostgreSQL** | Bases relationnelles locales légère / serveur multi-client. |
| **TF-IDF** | Représentation sparse pondérant terme par fréquence document/corpus. |
| **Tokenizer** | Convertit texte en unités; scikit-learn tokenise par règles dans TfidfVectorizer, XLM-R nécessite tokenizer dédié. |
| **Provenance** | Origine/version des données, du code et du modèle. |
| **Rollback** | Retour explicite à une version précédente; alias change mais historique doit rester. |

---

## 16. Les 15 notions à défendre

1. Distinguer code présent, test synthétique, validation réelle et déploiement.
2. Savoir dérouler le Pipeline `PII → TF-IDF → estimateur`.
3. Expliquer pourquoi `fit` reçoit seulement train.
4. Lire/soutenir les contrôles de splits sans prétendre qu’ils inspectent les
   données réelles.
5. Expliquer macro-F1 vs weighted-F1 et l’absence de métrique.
6. Connaître ce qu’un joblib contient et le risque pickle.
7. Distinguer expérience, run, logged model, registered model, version, alias.
8. Expliquer tracking URI, SQLite local, experiment/artifact location.
9. Dérouler registration et rappeler qu’elle ne promeut pas automatiquement.
10. Identifier les appels Registry non transactionnels et la limite de
    concurrence.
11. Savoir que l’approbation string n’est pas une identité vérifiée.
12. Décrire les règles PII et les catégories non prises en charge.
13. Décrire le contrat d’inférence explicite et les erreurs/batch atomique.
14. Dire clairement que RAG/anomaly/FastAPI sont incomplets malgré certains
    noms et helpers.
15. Ne jamais présenter scores synthétiques, tests unitaires ou SQLite local
    comme preuve de qualité métier ou production.

---

## 17. Chapitres à réviser ensemble

Ordre suggéré pour une préparation orale :

1. **Flux classification** — entraînement, validation, test, modèle sklearn.
2. **PII et sécurité** — spans, overlap, version, risques joblib/skops.
3. **MLflow Tracking** — suivre un run en expliquant les tags/params/metrics/artifacts.
4. **Registry** — registration, alias, approval, idempotence, rollback.
5. **Inférence** — contrat, injection resolver, erreurs, atomicité batch.
6. **Tests et CI** — couverture existante, isolation SQLite, limites des mocks.
7. **Architecture honnête** — expliquer les placeholders RAG/anomalie/backend.
8. **Docker et production** — décrire l’architecture écrite, puis les vérifications
   manquantes sans les déclarer validées.
9. **Gouvernance** — présenter la liste de conditions avant tout dataset réel.
10. **Examen blanc** — répondre d’abord aux 20 questions sans consulter le corrigé.

### Éléments non expliqués faute d’implémentation ou d’accès

- Logique interne des notebooks non lue; seuls leurs noms sont inventoriés,
  afin d’éviter d’exposer des sorties pouvant contenir des données.
- Valeurs, colonnes effectives, classes équilibrées et hashes des CSV non
  vérifiés dans cette mission.
- Aucun code RAG, anomalie, sentiment ou backend à expliquer : fichiers vides.
- Aucun flux API/FastAPI, aucune auth ou schéma HTTP présent.
- Aucun entraînement XLM-R ni test Transformers réel.
- Aucune preuve Docker/PostgreSQL/persistance/production de bout en bout.
- Aucun seuil business, approbation data owner ou politique de conservation
  confirmés.

### Incohérences/documentation à garder en tête

- `README.md` contient des passages qui décrivent l’ancien snapshot et
  qualifient la classification comme placeholder; ce n’est plus vrai pour le
  pipeline classique sur `Aziz`, mais cela reste vrai pour le backend API.
- `docs/classification_mlops_architecture.md` peut être lu comme si données
  réelles étaient prêtes; leur contenu n’a pas été audité dans cette mission.
- `XLMRLoggingResult`/tags et contrat commun ne sont pas totalement alignés.
- L’emplacement d’artifacts d’une expérience créée auparavant peut ne pas être
  le nouvel emplacement proposé par `MlflowConfig`.
- Les champs `max_text_chars` / `max_batch_size` sont des propositions de
  protection ressource, non standards approuvés par les owners.
