# Fiche modèle RoadVLA Base

> Les résultats mini et checkpoints mentionnés ci-dessous sont historiques et absents d'un
> clone neuf. Ils précèdent le décodeur signé actuel et ne valident pas un nouveau run.
> Le parcours trainval actuel est décrit dans [TRAINING.md](TRAINING.md).

## Résumé

RoadVLA Base est un planificateur Vision-Language-Action open-loop. Il reçoit une image de
caméra frontale, une commande structurée, une pose globale et un état cinématique ego. Il
prédit une trajectoire continue de six secondes dans le repère ego courant.

| Champ | Valeur |
|---|---|
| Version du code | 0.1.0 |
| Config mini | `configs/mini.yaml` |
| Config complète | `configs/trainval.yaml` |
| Vision | `google/siglip-base-patch16-224` |
| Langage | `Qwen/Qwen2.5-0.5B-Instruct` |
| Caméra | `CAM_FRONT` |
| Dataset conseillé | nuScenes `v1.0-trainval` |
| Checkpoint local | `outputs/mini/checkpoints/best.pt` (mini, époque 7/20) |
| Statut | recherche et simulation uniquement |

Le dossier de travail préparé le 11 août 2026 contient un modèle entraîné pendant les 20
époques de la configuration mini. `best.pt` est le checkpoint d’inférence et `last.pt` le
checkpoint de reprise. Ces fichiers sont ignorés par Git et doivent être inclus explicitement
si le projet est copié ou archivé pour un client.

## Usage prévu

Le modèle sert à étudier la planification de trajectoire conditionnée par une commande de
navigation et à exécuter un pipeline données → entraînement → évaluation → inférence. Il peut
être utilisé pour des analyses open-loop et des expériences de recherche.

Il ne doit pas commander directement un véhicule réel. Il ne possède ni boucle de contrôle,
ni garantie anticollision, ni perception multi-capteurs, ni certification de sûreté.

## Entrées

- image RGB frontale, redimensionnée à `224 × 224` et normalisée pour SigLIP ;
- texte normalisé vers `turn_left`, `turn_right`, `go_straight`, `follow_lane` ou `stop` ;
- pose globale `[x_m, y_m, heading_rad]` ;
- état `[speed_mps, acceleration_mps2, yaw_rate_rps]`.

La commande est rendue sous forme canonique puis tokenisée par Qwen. `infer.py` accepte avec
`--text` des formulations françaises ou anglaises correspondant aux cinq commandes apprises ;
il ne s'agit pas d'un dialogue libre arbitraire. Des zéros sont valides pour les champs ego mais
peuvent être hors distribution par rapport aux données d’entraînement.

## Sorties

La configuration de base produit :

- `trajectory` : 12 positions `(x, y)` dans le repère ego ;
- `yaw` et `speed` pour chaque horizon ;
- `log_std` : incertitude diagonale ;
- `controls` : accélération et courbure auxiliaires ;
- représentations multimodales de scène.

Convention : `+x` vers l’avant, `+y` vers la gauche, mètres et unités SI.

## Architecture

SigLIP Base Patch16 encode l’image en tokens de dimension 768. Qwen2.5-0.5B-Instruct encode
l’instruction en états cachés de dimension 896 ; la génération de texte n’est pas utilisée.
La pose, l’état, la vision et le langage sont projetés vers une fusion Perceiver de dimension
512, avec 32 latents, quatre couches et huit têtes. Douze requêtes temporelles prédisent les
déplacements successifs, cumulés pour former la trajectoire.

Dans la configuration de base, SigLIP est gelé et les deux derniers blocs Qwen sont dégelés.
Le modèle compte environ 619 millions de paramètres, dont environ 62 millions entraînables.

## Données

Deux parcours sont pris en charge :

- `v1.0-mini`, uniquement pour vérifier rapidement le pipeline ;
- `v1.0-trainval`, pour l’entraînement principal.

RoadVLA ne charge que les keyframes `CAM_FRONT`, les poses ego, les annotations nécessaires et
les cartes pendant le preprocessing. Aucune donnée LiDAR, radar, sweep ou caméra latérale
n’entre dans le modèle.

nuScenes ne fournit pas de commande de navigation native par frame. Le mode recommandé utilise
des annotations externes indépendantes de la cible. Le fallback `map_context` calcule une
commande conservatrice depuis la pose et la topologie courantes ; il ne consulte jamais la
trajectoire future.

## Entraînement

- AdamW, taux politique `2e-4`, taux encodeur `1e-5` ;
- weight decay `0.05` ;
- warmup puis décroissance cosinus ;
- précision automatique FP32/FP16/BF16 ;
- accumulation de gradients et clipping à 1.0 ;
- validation et checkpoints à chaque époque ;
- sélection de `best.pt` sur l’ADE de validation.

La loss combine trajectoire probabiliste/Huber, endpoint, lissage, cap, vitesse, contrôles et
régularisation de l’incertitude. Les valeurs exactes sont dans `configs/base.yaml`.

## Évaluation

Après entraînement trainval :

```bash
python evaluate.py \
  --config configs/trainval.yaml \
  --checkpoint outputs/trainval/checkpoints/best.pt \
  --split test --device cuda --precision auto
```

Le rapport contient ADE, FDE, Miss Rate, conformité à la commande, erreurs latérale et
longitudinale, cap, vitesse, NLL, couvertures d’incertitude et violations cinématiques. Aucun
résultat de référence n’est annoncé tant qu’un checkpoint trainval n’a pas été entraîné puis
évalué. Les métriques sont open-loop et ne mesurent pas les réactions en boucle fermée.

Résultats du checkpoint mini local sur les 37 exemples de test :

| Métrique | Valeur |
|---|---:|
| ADE | 9,5601 m |
| FDE | 20,6046 m |
| Miss Rate | 100 % |
| Conformité à la commande | 3,57 % |

Ces résultats valident l'exécution technique, mais montrent que nuScenes mini est insuffisant
pour obtenir un planificateur précis ou bien conditionné par la commande.

## Inférence

```bash
python infer.py \
  --config configs/mini.yaml \
  --checkpoint outputs/mini/checkpoints/best.pt \
  --image path/to/front.jpg \
  --text "Tourne à gauche" \
  --ego-speed 5.0 \
  --device cuda --precision auto \
  --output outputs/inference/result.json \
  --visualization outputs/inference/result.png
```

SigLIP et Qwen doivent être accessibles dans le cache Hugging Face ; exécutez
`python scripts/download_models.py` sur une nouvelle machine.

## Limites et risques

- une image et une caméra seulement ;
- absence de LiDAR, radar, carte HD en entrée et historique multi-frame ;
- aucune loss explicite de collision ou de limite de voie ;
- supervision de commande limitée sans annotations de route externes ;
- généralisation non démontrée vers d’autres villes, caméras ou conditions ;
- aucune validation closed-loop ni certification de sécurité.

## Artefacts attendus

Un run terminé doit conserver :

- `checkpoints/best.pt` pour l’inférence et l’évaluation ;
- `checkpoints/last.pt` pour la reprise ;
- `resolved_config.yaml`, `history.csv`, `history.jsonl` et `train.log` ;
- `evaluation/test/metrics.json`, `predictions.jsonl`, `report.html` et `visualizations/`.

## Licences

Le code RoadVLA est sous Apache-2.0. Les données nuScenes et les poids SigLIP/Qwen sont soumis à
leurs licences respectives. Examinez ces conditions avant utilisation ou redistribution d’un
checkpoint.
