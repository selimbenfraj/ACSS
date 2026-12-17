# Chapter 28 — Évaluation initiale et reprises du tracking

## Objet et portée

Cette note décrit les quatre runs du candidat `word_char_3_5` qui contiennent
les mêmes métriques test dans le store MLflow local du Chapter 28. Elle distingue
l'évaluation du modèle de la reprise de son enregistrement MLflow. Les runs
historiques et le store SQLite ne sont pas modifiés.

Store examiné en lecture seule :
`D:\acss\ACSS-local-experiments\multilingual_tickets_v8\model_improvement\mlflow_store\mlflow.db`.

## Constat des runs

Les quatre runs ont les métriques suivantes : validation Macro-F1
`0.6239026128897718`, validation accuracy `0.64`, test Macro-F1
`0.6324058488613172` et test accuracy `0.6533333333333333`.

| Run ID | Run name | Statut | Début UTC | Fin UTC | Durée | `acss.run.kind` |
|---|---|---|---|---|---:|---|
| `a9e270c355084c278ffe3011fee9a99a` | `chapter28-word_char_3_5` | FAILED | 2026-11-23 13:10:15.790 | 2026-11-23 13:20:49.294 | 633.504 s | `evaluation` |
| `32ae7e568eb64d66a87233dd5d1ca255` | `chapter28-recovery-word_char_3_5` | FAILED | 2026-11-23 13:20:49.335 | 2026-11-23 13:20:49.475 | 0.140 s | `training` |
| `1b84ff40e1464daa870935a2ab62d94b` | `chapter28-recovery-word_char_3_5` | FINISHED | 2026-11-23 13:21:30.714 | 2026-11-23 13:21:30.866 | 0.152 s | `training` |
| `b8d38731cf3d4f1bb5d632167dbe61ec` | `chapter28-recovery-word_char_3_5` | FINISHED | 2026-11-23 13:32:43.189 | 2026-11-23 13:32:43.241 | 0.052 s | `training` |

Les quatre portent le commit source `6ee94671b216b98c9b6f62169c9581f307784960`
avec l'état `working-tree-modified`, le dataset
`kaggle-v8-derived-splits-v1`, et le hash du manifeste de splits
`2aa444e007cc5e356e8d72a945aeb9659337f71e207fe54ef5cb2cb64937552e`.
La configuration sérialisée est identique : LinearSVC `C=1.0`,
`class_weight=balanced`, word n-grams `(1, 2)`, character `char_wb` n-grams
`(3, 5)`, `max_iter=1000`, seed `42`, anonymiseur `1.0.0`. Son empreinte
SHA-256 calculée à partir de la valeur de configuration enregistrée est
`3db4ebccc63a9c91442687a73e6e27542296b8a84d19412a59b244f6ea96b5e1`.

Les runs ne portent pas de fingerprint de dataset distinct. Le hash du manifeste
référence le protocole et les empreintes des fichiers de split enregistrées dans
ce manifeste.

## Parcours du code et interprétation

Dans `scripts/analyze_classification_improvements.py`, `run()` sélectionne le
candidat sur validation, prédit le split test une fois dans cette exécution
(lignes 588–589), puis inclut les métriques agrégées dans
`experiment_comparison.json` (lignes 655–666). `_log_mlflow()` consigne ensuite
ces métriques pour le candidat sélectionné (lignes 185–254).

La fonction `resume_tracking()` (à partir de la ligne 260) relit les rapports
déjà sauvegardés et, pour le candidat sélectionné, reprend les valeurs de
`test_final_selected_model` (ligne 361). Ce parcours ne recharge pas le CSV test
et ne réentraîne pas le modèle. Il crée toutefois un nouveau run et reloge les
métriques test. Le code de reprise affecte le tag `acss.run.kind=training` même
à ces runs qui contiennent les métriques de test.

Les éléments observés sont donc compatibles avec **une évaluation initiale du
test suivie de trois tentatives de reprise du tracking**, plutôt qu'avec quatre
lectures indépendantes du test. Les runs courts nommés `recovery`, leur
configuration identique et le chemin de reprise depuis les résultats persistés
étayent cette interprétation. Les enregistrements seuls ne prouvent pas les
actions effectuées en dehors de ce code ou de ces artefacts.

Les statuts FAILED signalent que l'opération globale du run n'a pas terminé avec
succès; ils ne suppriment pas les métriques déjà enregistrées. Les métriques ne
doivent pas être comptées comme quatre essais de modèle indépendants. Le tag
`training` sur les runs de récupération est une incohérence de classification
du tracking, et non une preuve d'un nouvel entraînement.

## Consignes pour la suite

- Conserver ces quatre runs historiques tels quels.
- Ne pas relancer l'évaluation test pour résoudre un problème de tracking.
- Ne pas utiliser ces lignes répétées comme quatre observations indépendantes.
- Lors d'une future reprise, séparer clairement le run d'évaluation du run de
  récupération, marquer la reprise comme telle et relier le run source; éviter
  de présenter des métriques test rejouées comme une nouvelle évaluation.
- Maintenir le test exclu de toute sélection, calibration ou réglage ultérieur.
