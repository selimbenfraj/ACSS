# MLflow partagé et hygiène des notebooks

## Objectif et choix gratuit

La configuration ACSS sait déjà utiliser un serveur distant :
`mlops/mlflow/config.py` lit `MLFLOW_TRACKING_URI`, et
`mlops/mlflow/tracking.py::configure_tracking()` configure le client MLflow avec
cette URI. En l'absence de variable, ACSS utilise la base SQLite locale sous
`.mlflow/`. Cette base locale n'est pas un service partageable entre plusieurs
ordinateurs.

Pour une petite équipe, DagsHub propose actuellement un serveur MLflow hébergé
par dépôt. L'offre Individual affichée est gratuite, comprend 20 Go de stockage
et autorise jusqu'à deux collaborateurs dans un projet privé. Les collaborateurs
doivent avoir les droits de contributeur au dépôt pour écrire dans le tracking.
Si l'équipe dépasse cette limite, il faut comparer un dépôt public (les
expériences deviennent visibles selon les règles de la plateforme) ou choisir
un autre hébergement. Vérifier les conditions et quotas en vigueur avant d'y
envoyer des artefacts. Sources : [tarifs DagsHub](https://dagshub.com/pricing/)
et [guide MLflow DagsHub](https://dagshub.com/docs/integration_guide/mlflow_tracking/).

Cette option ne fournit pas de calcul d'entraînement : le code s'exécute sur les
machines des développeurs, tandis que le serveur centralise expériences et
artefacts. Les données ACSS réelles restent interdites tant que leur autorisation
et leur gouvernance ne sont pas vérifiées. N'envoyer pour l'instant que les
expériences synthétiques autorisées.

## Création du serveur partagé

1. Créer un compte et un dépôt ACSS sur DagsHub, de préférence privé.
2. Ajouter les collègues comme collaborateurs avec les droits requis. Une
   personne sans droit d'écriture ne pourra pas publier des runs.
3. Le dépôt fourni est [Wendergfs/ACSSS](https://dagshub.com/Wendergfs/ACSSS).
   Son URI MLflow est `https://dagshub.com/Wendergfs/ACSSS.mlflow`.
4. Créer un token d'accès DagsHub. Ne pas le mettre dans le dépôt, un notebook,
   une cellule de sortie, un ticket ou une capture d'écran.

La création du compte/dépôt et l'ajout des collaborateurs nécessitent une action
dans le compte utilisateur; le dépôt ACSS ne peut pas créer ces ressources à ta
place.

## Connexion depuis PowerShell et Jupyter

Définir les variables dans le même terminal qui démarre Jupyter afin qu'elles
soient héritées par le kernel. Remplacer les deux valeurs de dépôt et saisir le
token sans l'ajouter à une cellule :

```powershell
$env:MLFLOW_TRACKING_URI = "https://dagshub.com/Wendergfs/ACSSS.mlflow"
$env:MLFLOW_TRACKING_USERNAME = "Wendergfs"
$env:MLFLOW_TRACKING_PASSWORD = Read-Host "Token DagsHub"
jupyter lab
```

Dans le notebook, réutiliser le helper ACSS existant :

```python
from mlops.mlflow.tracking import configure_tracking, ensure_experiment

configure_tracking()  # lit MLFLOW_TRACKING_URI du kernel
ensure_experiment("auto_triage")
```

Les scripts/services qui utilisent `get_config()` et les helpers de tracking
existants suivront la même URI. Ne pas imprimer la valeur des variables
d'authentification. Le token reste en mémoire dans la session PowerShell; fermer
le terminal efface ces variables de cette session. Chaque collègue configure
ses propres variables et son propre token. Ne pas commiter de `.env` contenant
des identifiants.

Pour revenir au tracking local dans le terminal courant :

```powershell
Remove-Item Env:MLFLOW_TRACKING_URI -ErrorAction SilentlyContinue
Remove-Item Env:MLFLOW_TRACKING_USERNAME -ErrorAction SilentlyContinue
Remove-Item Env:MLFLOW_TRACKING_PASSWORD -ErrorAction SilentlyContinue
```

## Expériences locales déjà présentes

Changer l'URI ne migre pas les runs de `.mlflow/mlflow.db` vers DagsHub. Les
anciens runs restent locaux; les nouveaux runs vont vers l'URI active. La
première connexion distante doit créer/récupérer l'expérience
`acss-auto-triage` via `ensure_experiment("auto_triage")`. Ne pas lancer un
script de migration globale sans examiner les artefacts et la politique de
confidentialité.

## Nettoyage automatique des notebooks

`.pre-commit-config.yaml` définit deux contrôles :

- `nbstripout` enlève les résultats des cellules et compteurs d'exécution avant
  le commit;
- `check-added-large-files` refuse l'ajout d'un nouveau fichier supérieur à
  10 240 Kio (10 Mio).

Installer `pre-commit`, puis activer le hook local :

```powershell
python -m pip install pre-commit
pre-commit install
```

Lors d'un commit contenant un notebook, `nbstripout` peut modifier le fichier
dans la copie de travail. Si le hook signale un notebook modifié, relire le
diff, puis le restager explicitement avant de recommencer le commit. Pour
nettoyer volontairement un notebook précis :

```powershell
pre-commit run nbstripout --files notebooks/<nom>.ipynb
```

La limite de 10 Mio est le seuil choisi pour ACSS et peut être revue. Pour les
données, modèles et artefacts volumineux, conserver les fichiers hors Git et
utiliser le stockage approprié; `.gitignore` ne retire pas un fichier déjà
suivi.

Le workflow `.github/workflows/repository_hygiene.yml` vérifie les notebooks
modifiés dans le push ou la pull request, sans les modifier, et bloque les
fichiers ajoutés/modifiés dépassant 10 Mio. Cette vérification intervient après réception du push : elle échoue le
workflow, mais ne peut pas annuler le commit déjà envoyé. Le hook local évite
ce cas normal; le workflow protège contre son absence ou son contournement.

La configuration n'a pas été exécutée sur les notebooks locaux dans cette
préparation pour ne pas les modifier. Le premier contrôle distant peut donc
révéler des sorties déjà présentes dans les notebooks suivis; dans ce cas,
nettoyer les fichiers concernés dans un changement séparé après examen du diff.
