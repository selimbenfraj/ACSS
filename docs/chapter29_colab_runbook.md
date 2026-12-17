# Chapter 29 — Exécution XLM-R sur Google Colab

Ce guide décrit l'exécution de `FacebookAI/xlm-roberta-base` sur un GPU Colab et la récupération après interruption. L'entraînement Colab a été réalisé sur cinq époques, mais le runtime et ses checkpoints sont perdus; seules les métriques de validation sont connues et les métriques Test restent indisponibles. Voir le [relevé d'exécution Chapter 29](chapter29_execution_record.md). Aucun nouvel entraînement n'est demandé ici.

## Gouvernance et transfert des données

Le propriétaire du projet a approuvé l'usage académique interne des données Kaggle v8. La licence de redistribution reste **inconnue / non vérifiée** et la redistribution publique du dataset, des données dérivées et des modèles reste **non approuvée**.

Le bundle préparé pour Colab contient les textes des splits dérivés approuvés (`train`, `validation`, `test`) et les sources minimales du pipeline. Le téléverser dans Colab transfère ces textes vers un environnement hébergé par Google. Utiliser ce flux uniquement dans le cadre de l'approbation interne et selon les règles de l'établissement. Les identifiants ne sont pas répétés dans le sidecar de langue : la correspondance identifiant/langue est vérifiée localement avant de produire le sidecar `split,row_index,type,language`. Les identifiants éventuellement présents dans les CSV des splits restent dans le bundle, car ils font partie du format du split.

Ne publiez ni le bundle, ni les sorties, ni le modèle. Les rapports n'incluent pas les textes ou identifiants, et les journaux d'entraînement ne doivent pas être enrichis d'exemples.

## 1. Préparer le bundle localement

Dans PowerShell, depuis `D:\acss\ACSS` :

```powershell
git branch --show-current
python scripts\package_chapter29_colab.py --bundle-name chapter29_colab_bundle_metrics_fix.zip
```

Le script valide le manifeste strict Chapter 23, les tailles attendues (2 800 / 600 / 600), le schéma et les classes. Il vérifie la correspondance complète des langues par identifiant, puis omet les identifiants du sidecar exporté. Il ne régénère ni ne modifie les splits. Le bundle est créé sous :

```text
D:\acss\ACSS-local-experiments\multilingual_tickets_v8\transformer_ch29\chapter29_colab_bundle_metrics_fix.zip
```

Le script conserve les fichiers déjà présents dans le dossier et refuse de remplacer le nom exact du bundle demandé. Vérifier le résumé de tailles et conserver le SHA-256 affiché pour contrôler le transfert.

## 2. Démarrer Colab et vérifier le GPU

1. Ouvrir [Google Colab](https://colab.research.google.com/).
2. Créer un notebook privé, puis choisir **Runtime → Change runtime type → T4 GPU** (ou un GPU plus récent).
3. Exécuter :

```python
!nvidia-smi
import torch
print({
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "cuda_version": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0,
    "free_memory_bytes": torch.cuda.mem_get_info(0)[0] if torch.cuda.is_available() else 0,
})
assert torch.cuda.is_available(), "Sélectionner un runtime GPU avant de continuer."
```

Une T4 (16 Go de VRAM) ou mieux est recommandée. Le script refuse explicitement le CPU. Un runtime Colab peut être interrompu ou réinitialisé ; les fichiers stockés uniquement dans `/content` ne sont pas durables après la fin du runtime.

## 3. Charger et vérifier le bundle

Téléverser `chapter29_colab_bundle.zip` via le panneau **Files → Upload**. Le téléversement place les données dans un runtime Google. Puis exécuter :

```python
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256

archive = Path("/content/chapter29_colab_bundle.zip")
assert archive.is_file()
print("bundle_sha256:", sha256(archive.read_bytes()).hexdigest())
root = Path("/content/acss_ch29")
root.mkdir(exist_ok=False)
with ZipFile(archive) as zf:
    zf.extractall(root)
source = root / "source"
```

N'afficher ni `head()` des CSV, ni les identifiants, ni les textes. Vérifier uniquement le manifeste et les agrégats :

```python
import sys
sys.path.insert(0, str(source))
from ai_engine.classification.data import load_generated_classification_splits

split_dir = root / "input" / "splits"
splits = load_generated_classification_splits(split_dir)
print({
    "rows": {
        "train": len(splits.train.texts),
        "validation": len(splits.validation.texts),
        "test": len(splits.test.texts),
    },
    "labels": sorted(set(splits.train.labels)),
})
assert (len(splits.train.texts), len(splits.validation.texts), len(splits.test.texts)) == (2800, 600, 600)
```

Cette validation stricte contrôle le manifeste v3, les empreintes, le schéma, la couverture des classes et les chevauchements. Le script de training répète ces validations avant tout entraînement.

## 4. Installer les dépendances et lancer

Le bundle contient les modules source à la racine `source/`. PyTorch est volontairement omis du fichier de dépendances pour ne pas remplacer le build CUDA fourni par Colab.

```python
%pip install -r /content/acss_ch29/source/requirements-transformers-colab.txt
```

Configuration initiale prudente pour T4 : batch 2, accumulation 8 (batch effectif 16), longueur maximale 256, 5 époques maximum, taux d'apprentissage `2e-5`, weight decay `0.01`, seed 42, patience 2 sur Macro-F1 validation. Le script utilise FP16 sur T4 et BF16 seulement lorsque le GPU le prend en charge, gradient checkpointing et sauvegarde au meilleur Macro-F1 de validation.

```python
%cd /content/acss_ch29/source
!python scripts/train_xlmr_classification.py \
  --split-dir /content/acss_ch29/input/splits \
  --language-metadata /content/acss_ch29/input/language_metadata.csv \
  --baseline-reference /content/acss_ch29/input/chapter28_reference.json \
  --bundle-metadata /content/acss_ch29/input/bundle_metadata.json \
  --output-dir /content/transformer_ch29 \
  --batch-size 2 \
  --gradient-accumulation-steps 8 \
  --max-epochs 5 \
  --max-sequence-length 256
```

Le training anonymise les données avant tokenisation, évalue la validation à chaque époque et sélectionne le checkpoint par `eval_f1_macro`. Le test final n'est prédit qu'après sélection. Aucun texte n'est affiché par le rapport du script. Les prédictions exportées contiennent seulement `row_index`, labels vrais/prédits et langue ; elles sont destinées à l'analyse d'erreurs locale et ne doivent pas être publiées.

### Reprise après interruption

Si le runtime existe toujours, examiner uniquement les noms de checkpoints (pas leurs fichiers de données) :

```python
from pathlib import Path
checkpoints = sorted(
    (Path("/content/transformer_ch29/checkpoints")).glob("checkpoint-*"),
    key=lambda p: int(p.name.split("-")[-1]),
)
print([p.name for p in checkpoints])
```

Rejouer la commande avec `--resume-from-checkpoint /content/transformer_ch29/checkpoints/checkpoint-N`. Le script accepte uniquement un checkpoint Trainer complet, situé dans le dossier de checkpoints de cette exécution. Il ne reprend pas à partir d'un modèle finalisé. Colab ne garantit pas la persistance de `/content` après une déconnexion ; le guide n'active pas Google Drive automatiquement, car cela ajoute une autre destination cloud soumise à ses propres règles d'accès et de conservation.

## 5. Vérifier les résultats puis exporter

Après succès, contrôler que `results.json`, les JSON de configuration/historique/validation/test, les CSV agrégés, `best_model/` et `inference_pipeline.py` existent. N'afficher que les métriques agrégées :

```python
import json
result = json.loads(Path("/content/transformer_ch29/results.json").read_text())
print({
    "model": result["model_identifier"],
    "validation": result["validation"]["metrics"],
    "test": result["test"]["metrics"],
    "gpu": result["hardware"]["gpu_name"],
    "model_size_bytes": result["artifact_metrics"]["model_size_bytes"],
    "latency_ms_per_sample": result["artifact_metrics"]["test_inference_latency_ms_per_sample"],
})
```

Créer un export limité aux résultats et au meilleur modèle. Ne pas inclure le bundle d'entrée, les splits ou le sidecar :

```python
from zipfile import ZIP_DEFLATED, ZipFile
out = Path("/content/transformer_ch29_export.zip")
allowed_files = [
    "best_model", "inference_pipeline.py", "label_mapping.json",
    "training_configuration.json", "training_history.json", "validation_results.json",
    "test_results.json", "reproducibility_metadata.json", "chapter28_comparison.json",
    "results.json", "test_predictions.csv", "test_confusion_matrix.csv",
]
with ZipFile(out, "w", ZIP_DEFLATED) as zf:
    for item in allowed_files:
        path = Path("/content/transformer_ch29") / item
        if path.is_dir():
            for child in path.rglob("*"):
                if child.is_file():
                    zf.write(child, child.relative_to("/content/transformer_ch29"))
        elif path.is_file():
            zf.write(path, path.relative_to("/content/transformer_ch29"))
print("export_sha256:", sha256(out.read_bytes()).hexdigest())
from google.colab import files
files.download(str(out))
```

Sur Windows, vérifier le SHA-256, puis extraire dans le dossier attendu, qui doit ne pas déjà contenir de résultats Chapter 29 :

```powershell
$zip = "$env:USERPROFILE\Downloads\transformer_ch29_export.zip"
$dest = 'D:\acss\ACSS-local-experiments\multilingual_tickets_v8\transformer_ch29'
Get-FileHash -Algorithm SHA256 -LiteralPath $zip
if (Test-Path -LiteralPath $dest) { throw "La destination existe déjà; préserver son contenu et choisir une nouvelle destination." }
Expand-Archive -LiteralPath $zip -DestinationPath $dest
```

## 6. Importer dans MLflow local

Après examen local des sorties, l'importeur crée une nouvelle expérience `acss-transformer-classification-ch29` dans un SQLite situé hors du dépôt. Il force une URI SQLite locale, n'utilise ni serveur distant, ni Registry, ni alias. Les artefacts enregistrés sont le modèle final, la configuration, l'historique, les métriques/rapports agrégés, le CSV de prédictions sans ID ni texte et la matrice de confusion.

```powershell
cd D:\acss\ACSS
python scripts\import_xlmr_colab_results_to_mlflow.py
```

Chemin SQLite par défaut : `D:\acss\ACSS-local-experiments\mlflow-ch29\mlflow.db`. Pour un autre chemin, passer `--tracking-db` vers un fichier SQLite situé hors du checkout Git. Le script n'envoie aucune donnée à DagsHub et n'enregistre pas le modèle au Registry.

## Reprendre après une erreur d'évaluation, sans réentraîner

Si l'entraînement et `best_model/` ont été sauvegardés, mais que l'ancien script a échoué avant l'évaluation finale, ne relancez pas `train_xlmr_classification.py`. Le script `evaluate_xlmr_checkpoint.py` charge uniquement `best_model/` et le dernier état Trainer, recalcule validation et test puis exporte les résultats. Il refuse de repasser sur le test si un marqueur d'évaluation a été créé ou si des résultats finaux existent.

Dans Colab, téléverser les deux fichiers corrigés depuis le dépôt local (`ai_engine/classification/transformer.py` et `scripts/evaluate_xlmr_checkpoint.py`) :

```python
from google.colab import files
uploaded = files.upload()
source = Path("/content/acss_ch29/source")
(source / "ai_engine/classification/transformer.py").write_bytes(uploaded["transformer.py"])
(source / "scripts/evaluate_xlmr_checkpoint.py").write_bytes(uploaded["evaluate_xlmr_checkpoint.py"])
```

Puis lancer uniquement l'évaluation :

```python
%cd /content/acss_ch29/source
!python scripts/evaluate_xlmr_checkpoint.py \
  --split-dir /content/acss_ch29/input/splits \
  --language-metadata /content/acss_ch29/input/language_metadata.csv \
  --baseline-reference /content/acss_ch29/input/chapter28_reference.json \
  --bundle-metadata /content/acss_ch29/input/bundle_metadata.json \
  --output-dir /content/transformer_ch29 \
  --max-sequence-length 256
```

Le script lit `training_args.bin` uniquement dans le checkpoint Trainer créé par cette exécution pour restituer les hyperparamètres exacts. Ne pas utiliser cette reprise sur un checkpoint d'origine inconnue. La durée totale d'entraînement n'étant pas sauvegardée par l'ancien script, elle est exportée comme indisponible; aucun temps n'est inventé. Si `test_evaluation_started.json` existe, examiner manuellement l'exécution interrompue au lieu de relancer l'évaluation du test.

## Limites

- L'entraînement Colab a été réalisé, mais la perte du runtime a rendu le checkpoint indisponible. L'évaluation Test et l'import MLflow n'ont pas été réalisés.
- Le bundle inclut les textes dérivés approuvés pour transfert vers Colab ; cette action reste un transfert vers un fournisseur cloud.
- La détection PII est déterministe et incomplète ; elle ne garantit pas l'absence de toute donnée personnelle.
- Les métriques test sont une évaluation expérimentale interne, pas une quality gate métier ni une validation de production.
- Aucune promotion ou approbation Registry n'est créée dans Chapter 29.
