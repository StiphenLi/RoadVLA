# Fiche modèle RoadVLA Base

## Résumé

RoadVLA Base est un planificateur Vision-Language-Action open-loop. Il reçoit une image de
caméra frontale, une commande de navigation structurée, la pose globale et l'état cinématique
ego. Il prédit une trajectoire continue de six secondes dans le repère ego courant, ainsi que
le cap, la vitesse, une incertitude diagonale et des contrôles auxiliaires.

| Champ | Valeur |
|---|---|
| Nom | RoadVLA Base |
| Version du code | 0.1.0 |
| Profil | `configs/base.yaml` |
| Backbone vision | `google/siglip-base-patch16-224` |
| Backbone langage | `Qwen/Qwen2.5-0.5B-Instruct` |
| Dataset de ce livrable | nuScenes `v1.0-mini` |
| Caméra | `CAM_FRONT` |
| Checkpoint recommandé | `outputs/base/checkpoints/best.pt` |
| Meilleure époque | 4 sur 20 |
| Format checkpoint | RoadVLA v2, sérialisation PyTorch |
| Statut | recherche et simulation uniquement |

## Usage prévu

Le modèle sert à expérimenter la planification de trajectoire conditionnée par une commande de
navigation et à valider le pipeline données → entraînement → évaluation → inférence. Il peut
être utilisé pour des analyses open-loop, des démonstrations et comme base de recherche.

Il ne doit pas commander directement un véhicule réel. Il ne possède ni boucle de contrôle,
ni garantie de collision, ni perception multi-capteurs complète, ni certification de sûreté.

## Entrées

### Image

- image RGB issue d'une caméra frontale ;
- redimensionnement à `224 × 224` ;
- normalisation SigLIP appliquée par `RoadImageTransform` ;
- tenseur final `[B, 3, 224, 224]`.

### Commande de navigation

L'API publique accepte l'un des types suivants :

- `turn_left` ;
- `turn_right` ;
- `go_straight` ;
- `follow_lane` ;
- `stop`.

Le type est rendu sous forme d'une instruction canonique puis tokenisé par Qwen. Les phrases
libres ne font pas partie du contrat actuel de `infer.py`.

### Pose et état ego

- pose globale : `[x_m, y_m, heading_rad]` ;
- état cinématique : `[speed_mps, acceleration_mps2, yaw_rate_rps]` ;
- la pose est encodée comme `[x/1000, y/1000, sin(heading), cos(heading)]` ;
- des zéros sont acceptés par l'API, mais peuvent être hors distribution.

## Sorties

La configuration de base produit douze points à intervalles de 0,5 seconde :

- `trajectory`: positions `[B, 12, 2]` dans le repère ego ;
- `yaw`: caps `[B, 12]` ;
- `speed`: vitesses `[B, 12]` ;
- `log_std`: incertitudes diagonales `[B, 12, 2]` ;
- `controls`: accélération et courbure `[B, 12, 2]` ;
- `scene_embedding`: représentation fusionnée `[B, 512]` ;
- `scene_tokens`: 32 tokens latents `[B, 32, 512]`.

Convention : `+x` vers l'avant, `+y` vers la gauche, mètres et unités SI.

## Architecture

### Encodeur vision

SigLIP Base Patch16 encode l'image en tokens de patches de dimension 768. Il est gelé dans la
configuration de base.

### Encodeur langage

Qwen2.5-0.5B-Instruct encode l'instruction et expose des états cachés de dimension 896. Les deux
derniers blocs et la normalisation finale sont dégelés ; la génération autoregressive de texte
n'est pas utilisée.

### Fusion

Une fusion de type Perceiver projette vision, langage, pose et état cinématique vers une
dimension commune de 512. Elle utilise 32 requêtes latentes, quatre couches et huit têtes
d'attention.

### Tête d'action

Douze requêtes temporelles décodent les déplacements successifs. Une somme cumulative donne la
trajectoire. Des branches auxiliaires prédisent cap, vitesse, incertitude, accélération et
courbure.

### Paramètres

| Composant | Total | Entraînables |
|---|---:|---:|
| SigLIP | 92 884 224 | 0 |
| Qwen | 494 032 768 | 29 825 664 |
| Fusion | 18 357 505 | 18 357 505 |
| Tête d'action | 13 412 358 | 13 412 358 |
| **Total** | **618 686 855** | **61 595 527 (9,96 %)** |

## Données du run fourni

Le preprocessing nuScenes mini a produit 361 exemples issus de dix scènes :

| Split | Exemples | Scènes |
|---|---:|---:|
| Train | 251 | 7 |
| Validation | 73 | 2 |
| Test | 37 | 1 |

Les commandes de ce run proviennent du fallback `map_context`, calculé uniquement depuis la
pose courante et la topologie de carte. Répartition globale : 138 `follow_lane`, 121
`go_straight`, 81 `turn_left` et 21 `turn_right`. nuScenes mini ne fournit pas nativement des
commandes de navigation par frame ; ces labels restent une supervision faible.

## Entraînement

- matériel du run : NVIDIA A100-SXM4-40GB ;
- PyTorch 2.6.0 avec CUDA 12.4 ;
- précision automatique BF16 sur A100 ;
- AdamW avec taux politique `2e-4` et taux encodeur `1e-5` ;
- weight decay `0.05` ;
- warmup de 200 pas puis décroissance cosinus ;
- accumulation de gradients : 4 ;
- clipping de norme : 1.0 ;
- maximum : 20 époques ;
- validation et sauvegarde à chaque époque ;
- early stopping : patience 20, afin de couvrir le warmup de 200 pas, avec sélection du
  meilleur checkpoint par ADE.

Le minimum de validation est atteint à l'époque 4 : ADE 4,1227 m et FDE 7,1152 m. La loss
d'entraînement continue de diminuer jusqu'à l'époque 20, tandis que l'ADE de validation se
détériore (6,7534 m à l'époque 20). Cette divergence est un signe net de sur-apprentissage sur
le très petit split mini. Le checkpoint `best.pt` correspond donc à l'époque 4 ; `last.pt`
correspond à l'époque 20 et est conservé pour une reprise éventuelle.

La loss combine trajectoire probabiliste/Huber, endpoint, lissage, cap, vitesse, contrôles et
régularisation d'incertitude. Les poids exacts sont dans `configs/base.yaml` et la configuration
résolue du run dans `outputs/base/resolved_config.yaml`.

## Évaluation du checkpoint livré

Les résultats définitifs sont générés par :

```bash
python evaluate.py \
  --config configs/base.yaml \
  --checkpoint outputs/base/checkpoints/best.pt \
  --split test \
  --device cuda \
  --precision auto \
  --output-dir outputs/base/evaluation/test
```

Les métriques de référence se trouvent dans `outputs/base/evaluation/test/metrics.json`. Le
rapport HTML, les prédictions JSONL et les 37 visualisations du split test sont conservés dans
le même dossier.

| Mesure sur le split test | Valeur |
|---|---:|
| Exemples | 37 |
| ADE | 8,3506 m |
| FDE | 16,6344 m |
| Miss Rate, seuil 2 m | 97,30 % |
| Command Compliance | 0,00 % |
| Erreur latérale moyenne | 1,8945 m |
| Erreur longitudinale moyenne | 7,6914 m |
| Erreur de cap moyenne | 24,4638° |
| Erreur de vitesse moyenne | 2,7364 m/s |
| NLL | 3,8320 |
| Couverture 1σ / 2σ | 77,81 % / 90,43 % |

L'évaluation a utilisé CUDA et BF16. Les taux de violation des limites configurées de vitesse,
accélération, décélération, jerk, courbure et accélération latérale sont tous nuls sur ce test.
En revanche, la conformité nulle à la commande et le Miss Rate élevé interdisent de présenter
ce checkpoint comme performant : il s'agit d'un artefact de démonstration/recherche entraîné
sur nuScenes mini, pas d'un modèle prêt pour la conduite.

## Inférence

```bash
python infer.py \
  --config configs/base.yaml \
  --checkpoint outputs/base/checkpoints/best.pt \
  --image path/to/front.jpg \
  --command turn_left \
  --ego-speed 5.0 \
  --device cuda \
  --precision auto \
  --output outputs/inference/result.json \
  --visualization outputs/inference/result.png
```

Le checkpoint contient l'état complet RoadVLA, mais le modèle est construit avant son
chargement. SigLIP et Qwen doivent donc rester disponibles dans le cache Hugging Face ; utilisez
`python scripts/download_models.py` lors d'une nouvelle installation.

## Métriques

- ADE : distance moyenne sur les waypoints valides ;
- FDE : distance au dernier waypoint valide ;
- Miss Rate : fraction dont la FDE dépasse 2 mètres ;
- Command Compliance : cohérence du déplacement final avec la commande structurée ;
- NLL et couvertures 1σ/2σ : calibration de l'incertitude ;
- erreurs latérale, longitudinale, de cap et de vitesse ;
- violations cinématiques de vitesse, accélération, jerk, courbure et accélération latérale.

Ces métriques sont open-loop et comparent principalement la prédiction à une trajectoire
enregistrée. Elles ne mesurent pas la capacité à réagir en boucle fermée.

## Limites et risques

- une seule caméra et une seule image sont utilisées ;
- absence de LiDAR, radar, carte HD en entrée et historique multi-frame ;
- aucune loss explicite de collision ou de respect des limites de voie ;
- petit nombre de scènes et fort risque de sur-apprentissage sur nuScenes mini ;
- commandes `map_context` moins fiables que des instructions de route externes ;
- généralisation non démontrée vers d'autres caméras, villes ou conditions ;
- les sorties probabilistes peuvent être mal calibrées ;
- aucune validation closed-loop ni certification de sécurité.

## Reproductibilité et artefacts

Le livrable final conserve :

- `outputs/base/checkpoints/best.pt` pour l'inférence et l'évaluation ;
- `outputs/base/checkpoints/last.pt` pour reprendre le run ;
- `outputs/base/resolved_config.yaml` ;
- `outputs/base/history.csv` et `history.jsonl` ;
- `outputs/base/train.log` ;
- `outputs/base/evaluation/test/metrics.json` ;
- `outputs/base/evaluation/test/predictions.jsonl` ;
- `outputs/base/evaluation/test/report.html` ;
- `outputs/base/evaluation/test/visualizations/`.

## Licences

Le code RoadVLA est fourni sous Apache-2.0. Les données nuScenes et les poids SigLIP/Qwen sont
soumis à leurs licences respectives. La redistribution d'un checkpoint entraîné peut dépendre
de ces conditions ; le client doit les examiner avant un usage ou une redistribution.
