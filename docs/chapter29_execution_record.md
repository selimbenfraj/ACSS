# Chapter 29 — Relevé d'exécution XLM-R

**État : clôturé comme expérimentation de validation uniquement.** Les métriques Test restent indisponibles; le résultat ne constitue pas une validation métier, une quality gate, ni une approbation de mise en production.

## Exécution réalisée

Le fine-tuning `FacebookAI/xlm-roberta-base` a terminé **5 époques** sur Google Colab. La sélection du checkpoint était basée sur le Macro-F1 de validation. Les valeurs ci-dessous sont les résultats de validation communiqués après l'exécution :

| Mesure | Résultat | Portée |
|---|---:|---|
| Validation Macro-F1 XLM-R | 0.6549915 | Validation uniquement |
| Validation Accuracy XLM-R | 0.6616667 | Validation uniquement |
| Chapter 28 Validation Macro-F1 | 0.623903 | Référence de validation |
| Amélioration rapportée | +0.031088 | Différence de validation rapportée par l'exécution |
| Métriques Test XLM-R | **Indisponibles** | Aucun résultat Test vérifié |

Ces scores ne doivent pas être décrits comme des scores Test. L'amélioration rapportée compare uniquement les deux résultats de validation. Le delta `+0.031088` est conservé tel que communiqué; la soustraction des seules valeurs affichées, arrondies, ne permet pas de retrouver exactement le delta d'origine.

## Checkpoint et artefacts

Le runtime Colab a été perdu après l'entraînement. Les checkpoints et le dossier `best_model/` de cette exécution ne sont plus accessibles. Le dépôt local ne contient pas de copie de ces poids ou des rapports finaux; le dossier local Chapter 29 ne contient que le bundle d'entrée. Aucun résultat Test ne peut donc être reconstruit à partir des artefacts actuellement présents.

Le réentraînement est **reporté**. Il n'a pas été relancé pour ce relevé. Si un checkpoint complet de cette exécution est récupéré ultérieurement, [evaluate_xlmr_checkpoint.py](../scripts/evaluate_xlmr_checkpoint.py) peut reprendre l'évaluation et l'export sans réentraîner. Ce script exige le meilleur modèle, l'état Trainer, les données d'entrée et le checkpoint correspondant; en leur absence, il ne peut pas produire les métriques manquantes.

Le calcul des métriques a été corrigé pour conserver les quatre classes même lorsqu'un petit échantillon n'en contient qu'une partie. Ce correctif résout l'erreur du rapport par classe; il ne remplace pas les poids perdus et ne fournit pas de résultats Test.

## Décision et suite

Chapter 29 est clos administrativement avec un résultat de validation documenté et une limitation explicite. Aucun modèle Chapter 29 n'est prêt à être enregistré ou servi comme modèle validé, car le Test n'a pas été évalué et les poids ne sont pas disponibles.

Prochain travail recommandé, indépendant de ce checkpoint : **Chapter 30 — intégrer le contrat d'inférence Classification existant au point d'entrée FastAPI**, avec un resolver injecté et des tests sur modèle synthétique. Garder l'activation d'un modèle réel bloquée jusqu'à récupération ou réentraînement du modèle et évaluation Test vérifiée. L'endpoint AI backend actuel est vide (`backend/app/api/v1/ai.py`); ce travail peut avancer sans modifier les résultats historiques de Chapter 27/28 ni prétendre servir le modèle XLM-R perdu.
