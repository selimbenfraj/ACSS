# Chapter 33 — Chapter 28 LinearSVC avec calibration contrôlée

## Objectif et périmètre

Ce chapitre reconstruit le candidat Chapter 28 `word_char_3_5` depuis son code
et les partitions approuvées. Il ne charge jamais `selected_pipeline.joblib`.
Le nouvel estimateur est un `CalibratedClassifierCV` sigmoid, `ensemble=False`,
autour du pipeline complet `PIIAnonymizer → FeatureUnion(word, char) → LinearSVC`.
L'anonymiseur et les vectoriseurs sont ainsi clonés et ajustés dans chaque fold
out-of-fold; les features d'une ligne tenue à l'écart d'un fold ne sont pas
apprises par le preprocessing de ce fold.

## Protocole de données

- Source : dataset Kaggle Multilingual Customer Support Tickets, version 8.
- L'approbation du propriétaire autorise l'expérimentation académique interne.
- Licence : UNKNOWN / UNVERIFIED. Redistribution du dataset, des dérivés et des
  modèles : NOT APPROVED en attente de vérification de licence.
- Le manifeste v3 est vérifié avant entraînement. Le script lit les octets du
  manifeste et de `train.csv`, vérifie le SHA-256 du train et son empreinte
  d'entraînement. Il ne lit ni validation ni test à cette étape.
- Calibration croisée stratifiée à 5 folds, seed 42, sigmoid, `ensemble=False`.
  Tous les folds proviennent exclusivement du split train.
- Validation est lue après le fit pour des métriques descriptives uniquement.
  Elle ne règle pas le calibrateur et ne choisit pas le modèle.
- `pretest_freeze.json` est écrit après export skops et contrôle d'équivalence,
  mais avant le premier chargement du split test. Le chargeur strict complet
  révalide les trois partitions après ce gel; le test est prédit et évalué une
  seule fois.

## Sémantique de confiance

`confidence` correspond au maximum de `predict_proba` sur les quatre classes
dans l'ordre `Change`, `Incident`, `Problem`, `Request`. Les contrôles exigent
des valeurs finies dans `[0, 1]` dont chaque ligne somme à 1.

Les tags `acss.confidence.calibrated=true` et la référence associée attestent
que la procédure sigmoid out-of-fold sur train a été exécutée et que son
protocole est enregistré. Ils ne certifient pas une qualité empirique de
calibration. Brier multiclasses, log-loss et ECE top-label sont produits comme
diagnostics descriptifs sur validation et test final; aucune valeur ne modifie
le modèle ou le calibrateur. La qualité reste à évaluer avec des critères
approuvés avant toute interprétation métier.

## Artefacts et MLflow

Le script exige un `--output-dir` inédit hors du checkout Git. Il produit un
pipeline `.skops`, `pretest_freeze.json`, `final_test_metrics.json`, un store
SQLite MLflow isolé et un enregistrement de résolution dans ce Registry local.
Pour le pipeline Chapter 28 non calibré, la politique Chapter 31.2 reste limitée
à `ai_engine.classification.pii.anonymizer.PIIAnonymizer`. Pour Chapter 33,
skops déclare aussi les trois types internes nécessaires à l'objet calibré :
`sklearn.calibration._CalibratedClassifier`,
`sklearn.calibration._SigmoidCalibration` et
`sklearn.model_selection._split.StratifiedKFold`. Le loader accepte exactement
cette allowlist pour le seul contrat sigmoid imbriqué Chapter 33; tout type
additionnel est rejeté. Ces noms privés sont dépendants de la version scikit-
learn/skops et imposent de conserver et valider l'environnement de l'artefact.

Le modèle MLflow est enregistré dans une version Registry locale sans alias.
La résolution Chapter 31.2 valide la provenance, les tags run/version,
l'anonymiseur, les labels, la structure imbriquée calibrée et le format skops.
L'essai n'utilise aucun Registry partagé ou distant, ne crée aucun alias et
n'active aucun serving. Les artefacts restent locaux et ne doivent pas être
publiés tant que la licence n'est pas vérifiée.

## Commande

Depuis la racine du dépôt, après revue de la configuration et avec l'environnement
local ACSS actif :

```powershell
& .\.venv\Scripts\python.exe scripts\train_chapter33_calibrated.py `
  --split-dir D:\acss\ACSS-local-experiments\multilingual_tickets_v8\splits `
  --chapter28-dir D:\acss\ACSS-local-experiments\multilingual_tickets_v8\model_improvement `
  --output-dir D:\acss\ACSS-local-experiments\multilingual_tickets_v8\chapter33_calibrated_run
```

Le dossier de sortie doit ne pas exister. Après une interruption, conserver
tout dossier produit et choisir un autre nom de sortie; le script refuse
d'écraser une exécution antérieure.

## Limitations

- `CalibratedClassifierCV` fournit une calibration procédurale; les diagnostics
  sur les partitions disponibles ne constituent pas une approbation métier.
- La validation avait déjà servi à la sélection du candidat Chapter 28; ses
  diagnostics doivent donc être interprétés comme descriptifs et potentiellement
  optimistes.
- Le PIIAnonymizer couvre les catégories déterministes documentées, pas tous les
  noms, organisations ou identifiants. Le vocabulaire demeure une donnée dérivée
  sensible, d'où le stockage local non publiable.
- Aucun alias `candidate`/`champion`, aucune activation API et aucune publication
  ne font partie de ce chapitre.

## Résultat de l'exécution locale

Exécution du 24 novembre 2026, environnement local Python 3.14.4,
scikit-learn 1.7.2, NumPy 2.5.4, pandas 3.1.1, skops 0.16.0 et MLflow 3.17.2.
Le code était sur `git:6ee94671b216b98c9b6f62169c9581f307784960+dirty`; le
fingerprint de code scoped complet est enregistré dans `pretest_freeze.json`.

| Split | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted | Log-loss | Brier multiclasses | ECE top-label (10 bins) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation — descriptif | 0.648333 | 0.658448 | 0.615303 | 0.617631 | 0.624348 | 0.880305 | 0.482254 | 0.037495 |
| Test — unique évaluation finale | 0.663333 | 0.660644 | 0.634017 | 0.637601 | 0.647263 | 0.871499 | 0.475935 | 0.057181 |

Le fichier `pretest_freeze.json` précède l'ouverture de test et marque
`test_accessed=false`. `final_test_metrics.json` marque
`evaluation_count=1` et `selection_or_calibration_used=false`. Aucun résultat
de test n'a été utilisé pour ajuster le modèle ou la calibration. Ces scores
décrivent uniquement cette expérimentation avec le dataset choisi; ils ne
constituent pas une quality gate métier ni une preuve de calibration certifiée.

Le nouvel artefact local `selected_pipeline.skops` a SHA-256
`dd6d000f320ca0a9c7d0ef4b85037d2becbcc4de74fd23f99aea373f69f4efbf`.
La copie sérialisée du LoggedModel MLflow (`model.skops`) a SHA-256
`dbe71402864a3454d973cc006a32ad07023f35e170be8a29eacc6f178d9e91f1`; les
fichiers sont deux sérialisations distinctes, et l'équivalence comportementale
a été vérifiée par les prédictions après rechargement.
Run MLflow local isolé : `d7d85e5c50c044c79d08c8d14bb1422e`; version Registry
locale `acss-classification-chapter33-calibrated-local/1`; aucun alias. Le
resolver Chapter 31.2 a chargé l'artefact avec l'allowlist exacte et les
prédictions synthétiques après reload ont été équivalentes. L'avertissement
MLflow indiquant que le chemin `runs:/.../model` n'existe pas a été suivi de son
fallback documenté vers l'URI du LoggedModel; la création et la résolution de
la version locale ont réussi.

Tous les fichiers de sortie se trouvent dans
`D:\acss\chapter33_calibrated_20261124_01`, hors du dépôt. Ne pas publier ni
redistribuer ce modèle : la licence reste non vérifiée.
