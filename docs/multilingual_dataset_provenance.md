# Multilingual Customer Support Tickets — provenance et préparation

## Décision et limites d'usage

- **Décision du propriétaire du projet :** APPROUVÉ pour l'expérimentation
  académique interne dans ACSS.
- **Licence Kaggle version 8 :** UNKNOWN / UNVERIFIED. L'accès public à une
  page Kaggle ne constitue pas une vérification de licence.
- **Redistribution :** NOT APPROVED pour le fichier source, les jeux dérivés et
  les artefacts de modèle tant que les permissions de licence ne sont pas
  vérifiées.
- Cette décision autorise un usage expérimental local; elle ne constitue pas
  une vérification juridique.
- Date de récupération : inconnue et non déduite des horodatages locaux.
- L'attribution observée dans les informations fournies est Tobias Bueck et la
  page Kaggle ci-dessous. Les exigences précises d'attribution restent à
  vérifier avec la licence.

## Source et empreinte

- Nom : Multilingual Customer Support Tickets.
- Auteur indiqué : Tobias Bueck.
- Source : [Kaggle, version 8](https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets/versions/8).
- Fichier local : `data/raw/multilingual_tickets/dataset-tickets-multi-lang3-4k.csv`.
- Dimensions observées : 4 000 lignes, 17 colonnes, 6 873 542 octets.
- SHA-256 calculé sur le fichier local :
  `9aae7120cf459fc27561febe29c7757c6d222bfebff50e8baa868991e57b87d1`.
- Valeur SHA-256 fournie dans la demande :
  `9aae7120cf459fc27561febe29c7757c6d222bfebff50e8baa868991e57b87d`.

La valeur attendue fournie contient **63 caractères hexadécimaux**, alors
qu'un SHA-256 complet en contient 64. Le digest observé commence par cette
valeur, mais l'égalité exacte ne peut pas être confirmée. Le fichier source n'a
pas été modifié. La valeur calculée ci-dessus est conservée comme empreinte
observée; la valeur attendue doit être corrigée par le propriétaire pour les
vérifications futures.

Le schéma source observé est : `subject`, `body`, `answer`, `type`, `queue`,
`priority`, `language`, `business_type`, puis `tag_1` à `tag_9`. Le fichier ne
contient pas d'identifiant stable provenant de la source.

## Profil agrégé observé

### Cible `type`

| Classe | Lignes | Part |
|---|---:|---:|
| Incident | 1 608 | 40,20 % |
| Request | 1 097 | 27,43 % |
| Problem | 853 | 21,33 % |
| Change | 442 | 11,05 % |

### Langue

| Code source | Lignes |
|---|---:|
| EN | 1 391 |
| DE | 848 |
| ES | 812 |
| FR | 476 |
| PT | 473 |

Autres constats agrégés : zéro ligne dupliquée à l'identique; aucune colonne
d'identifiant source; aucun texte combiné vide. Champs manquants détectés par
la lecture CSV : `subject` 467, `body` 1, `tag_4` 1, `tag_5` 637, `tag_6`
1 819, `tag_7` 2 955, `tag_8` 3 731 et `tag_9` 4 000. `tag_9` est supprimé par
la préparation existante car entièrement vide.

## Comparaison à la préparation existante

La source a été lue en mémoire, puis traitée par `prepare_multilingual()` dans
`scripts/01_data_preparation.py`. Aucun CSV existant n'a été remplacé.

- Le pipeline n'a retiré aucun doublon exact.
- Les quatre distributions de `type`, les métadonnées catégorielles, l'ordre
  des lignes et les identifiants préparés correspondent à la version locale
  nettoyée/prête pour le modèle.
- Les champs texte stockés dans les anciens CSV ne sont pas tous égaux octet
  pour octet à une nouvelle exécution. Après les règles existantes de
  `clean_text()` et la normalisation des espaces, les champs texte et
  `ticket_text` concordent pour les 4 000 lignes. La relation est donc
  **REPRODUCTIBLE AVEC LES TRANSFORMATIONS DOCUMENTÉES**, pas une égalité brute
  des fichiers.
- `ticket_text` est construit à partir de `subject` et `body`; `answer` n'est
  pas une feature du modèle.

## Dataset dérivé et confidentialité

Emplacement local, hors du dépôt Git :
`D:\acss\ACSS-local-experiments\multilingual_tickets_v8\model_ready.csv`.

- Schéma exact : `ticket_id,ticket_text,type`.
- L'identifiant est généré par le script existant sous la forme
  `ML-00001`, après déduplication et dans l'ordre de la source. Il est
  reproductible pour les mêmes octets et le même ordre, mais n'est ni un ID
  natif ni stable si l'ordre ou le contenu source change.
- Les colonnes `queue`, `priority`, `language`, `business_type`, `answer` et
  les tags sont exclues du dataset modèle.
- `PIIAnonymizer` version `1.0.0`, région téléphonique par défaut `TN`, est
  appliqué au texte dérivé. Il a détecté 40 occurrences d'e-mail dans 40 lignes;
  le détecteur n'a signalé aucune occurrence prise en charge après
  anonymisation. Les 4 000 textes restent non vides.
- Les e-mails détectés sont remplacés par le placeholder de catégorie du
  composant existant. Cette vérification ne garantit pas une anonymisation
  complète : noms, organisations et identifiants non documentés ne sont pas
  détectés.
- SHA-256 du dataset dérivé :
  `273062a80097b11c0bcaa0673783807eb553176790a312f277311cf93c2dd914`.

Le manifeste local `dataset_provenance.json` dans le même répertoire conserve
les empreintes, les décisions d'usage, les opérations et les agrégats. Il ne
contient aucun texte de ticket.

## Splits validés

Les splits ont été générés par l'infrastructure Chapter 23, avec `type`, seed
42, ratios 70/15/15 et politique de doublons `reject` :

`D:\acss\ACSS-local-experiments\multilingual_tickets_v8\splits\`

| Partition | Lignes | Incident | Request | Problem | Change |
|---|---:|---:|---:|---:|---:|
| Train | 2 800 | 1 126 | 768 | 597 | 309 |
| Validation | 600 | 241 | 165 | 128 | 66 |
| Test | 600 | 241 | 164 | 128 | 67 |

`manifest.json` a été créé et accepté par `load_generated_classification_splits()`.
La couverture des lignes `(ticket_id, ticket_text, type)` est de 4 000/4 000;
les ID et textes exacts ne se chevauchent pas entre partitions. Les CSV de
splits ne contiennent que les trois colonnes du contrat.

## État de préparation

Le dataset dérivé et ses splits sont préparés pour l'entraînement expérimental
interne approuvé. Aucun entraînement n'a été lancé. La licence reste non
vérifiée, la redistribution reste interdite, et le checksum attendu doit être
corrigé pour une vérification exacte de version. Toute publication de données
ou d'artefacts reste bloquée jusqu'à vérification de la licence et des droits.
