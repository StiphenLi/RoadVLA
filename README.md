# RoadVLA

RoadVLA est un projet de recherche de **planification de trajectoire ego conditionnée par une
commande de navigation**. À partir d'une image frontale, d'une commande indépendante de la
cible et de l'état ego courant, il produit le plan continu que le véhicule doit suivre. Le chemin principal utilise un encodeur
visuel open source **SigLIP**, **Qwen2.5** comme modèle de langage, une fusion multimodale de
type Perceiver et une tête d'action continue probabiliste.

> **Sécurité.** Ce code produit des trajectoires en boucle ouverte. Il n'est ni certifié, ni
> suffisant pour commander un véhicule réel. Il doit rester dans un environnement de
> recherche/simulation avec un superviseur de sécurité indépendant.

## Ce qui est inclus

- téléchargement officiel et extraction sécurisée de nuScenes mini ;
- preprocessing des images `CAM_FRONT`, poses ego, états cinématiques et trajectoires futures ;
- format JSONL versionné, contrôlé et portable ;
- splits par scène pour empêcher la fuite temporelle entre train/validation/test ;
- commandes externes auditables ou commandes déterministes dérivées uniquement de la carte et
  de la pose courante, jamais de la trajectoire cible ;
- schéma `roadvla.frame.v2` avec provenance de commande et garde-fous anti-target-leakage ;
- encodeur `google/siglip-base-patch16-224` ;
- encodeur de texte `Qwen/Qwen2.5-0.5B-Instruct` ;
- fusion image–texte–pose ego–état cinématique à requêtes latentes ;
- tête de trajectoire continue avec cap, vitesse, commandes et incertitude ;
- entraînement AMP, accumulation de gradients, warmup/cosine, reprise et early stopping ;
- évaluation ADE/FDE, conformité à la commande, erreurs latérale/longitudinale et plausibilité
  cinématique ;
- export JSONL, rapport HTML et visualisations caméra + vue BEV ;
- profil tiny hors ligne, données synthétiques, tests unitaires et smoke test de bout en bout ;
- scripts PowerShell (Windows) et Bash (Linux).

## Architecture

```mermaid
flowchart LR
    I["Image RGB CAM_FRONT"] --> V["SigLIP vision encoder"]
    T["Commande de navigation indépendante"] --> Q["Qwen2.5 language encoder"]
    G["Position globale x, y, heading"] --> P["Projection pose ego"]
    E["Vitesse, accélération, yaw rate"] --> M["Projection mouvement"]
    V --> F["Perceiver multimodal fusion"]
    Q --> F
    P --> F
    M --> F
    F --> H["Temporal query action head"]
    H --> XY["Plan ego x,y"]
    H --> U["Incertitude sigma x,y"]
    H --> C["Accélération et courbure"]
```

Les positions sont exprimées dans le repère ego courant : `+x` vers l'avant, `+y` vers la
gauche, distances en mètres. La configuration de base prédit 12 points espacés de 0,5 s,
soit 6 secondes.

La tête prédit des déplacements successifs, puis applique une somme cumulative. Ce choix
impose une progression cohérente dans le temps tout en conservant une sortie différentiable.
L'incertitude est apprise par une vraisemblance gaussienne diagonale. Voir
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) pour les détails.

La fiche technique complète (entrées, sorties, paramètres, données, entraînement, métriques,
limites et licences) est disponible dans [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Structure du dépôt

```text
RoadVLA/
├── configs/                 configurations base, tiny, debug, LoRA et trainval
├── data/demo-nuscenes/      trois images test nuScenes et leur vérité terrain
├── data/                    autres données téléchargées/générées (ignorées par Git)
├── dataset/                 téléchargement, géométrie, preprocessing, Dataset PyTorch
├── models/                  vision, Qwen, fusion, tête d'action, loss, checkpoints
├── training/                boucle d'entraînement, optimiseur, DDP, callbacks
├── evaluation/              métriques, diagnostics, visualisations et rapport
├── scripts/                 commandes Windows/Linux, vérification et smoke test
├── tests/                   tests unitaires et intégration tiny
├── docs/                    guides approfondis
├── train.py                 entraînement
├── infer.py                 une image + une commande -> un plan ego
├── evaluate.py              évaluation d'un checkpoint
├── pyproject.toml           paquet et dépendances
└── README.md
```

## Prérequis

- Python 3.10 ou 3.11 ;
- Windows 10/11 ou Linux ;
- Git ;
- pour le modèle de base : GPU NVIDIA recommandé, 12 Go de VRAM minimum avec encodeurs gelés ;
- environ 15 Go pour l'environnement, nuScenes mini et les poids pré-entraînés ;
- 40 à 60 Go libres recommandés pendant l'entraînement à cause des checkpoints complets ;
- connexion Internet pour le premier téléchargement des données et des poids.

Le modèle tiny fonctionne sur CPU. Pour un entraînement de recherche sérieux, nuScenes mini
sert uniquement à vérifier le pipeline ; utilisez ensuite le split complet trainval et une
évaluation adaptée.

Installation manuelle équivalente, utilisable avec `venv` ou dans un environnement Conda déjà
activé :

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install -e ".[nuscenes,train,dev]"
python scripts/verify_setup.py
```

## Installation Windows

Depuis PowerShell dans ce dossier :

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup.ps1 -Torch cu121
.\.venv\Scripts\Activate.ps1
```

Pour une machine sans GPU NVIDIA :

```powershell
.\scripts\setup.ps1 -Torch cpu
.\.venv\Scripts\Activate.ps1
```

La version CUDA de la roue PyTorch doit correspondre au pilote installé. Si `cu121` n'est pas
adapté, installez PyTorch selon la commande générée par le site officiel, puis exécutez :

```powershell
python -m pip install -e ".[nuscenes,train,dev]"
python scripts\verify_setup.py
```

## Installation Linux

```bash
chmod +x scripts/*.sh
TORCH_INDEX=https://download.pytorch.org/whl/cu121 ./scripts/setup.sh
source .venv/bin/activate
```

`TORCH_INDEX` doit désigner une roue CUDA supportée par le pilote NVIDIA de la machine. Vérifiez
d'abord `nvidia-smi`, puis choisissez l'index proposé par PyTorch (`cu121`, `cu124`, `cu128`,
etc.). Le dépôt livré ne contient volontairement ni environnement virtuel, ni dataset, ni poids
Hugging Face. Il inclut en revanche les checkpoints entraînés `best.pt` et `last.pt`; les autres
ressources sont recréées avec les commandes ci-dessous.

## Parcours Linux complet

Depuis la racine du dépôt :

```bash
pwd
nvidia-smi
chmod +x scripts/*.sh
TORCH_INDEX=https://download.pytorch.org/whl/cu124 \
  PYTHON_BIN=python3.10 \
  ./scripts/setup.sh
source .venv/bin/activate
```

Adaptez `cu124` et `python3.10` à la machine. N'utilisez pas une roue CPU pour entraîner le
profil `base`. Contrôlez ensuite l'environnement et CUDA :

```bash
python scripts/verify_setup.py
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
python -m pytest -q
python -m ruff check .
python -m mypy .
python scripts/smoke_test.py
```

Téléchargez exclusivement nuScenes mini, vérifiez-le, puis construisez les trois manifests :

```bash
python -m dataset.download_nuscenes_mini --root data/nuscenes
python -m dataset.download_nuscenes_mini --root data/nuscenes --verify-only
python -m dataset.download_nuscenes_maps --root data/nuscenes
python -m dataset.download_nuscenes_maps --root data/nuscenes --verify-only
python -m dataset.preprocess_nuscenes --config configs/base.yaml
for split in train val test; do
  python -m dataset.inspect_dataset \
    "data/processed/nuscenes-mini/${split}.jsonl" \
    --root data/nuscenes --waypoints 12 --strict
done
python scripts/download_models.py
```

Faites une époque de contrôle GPU avant l'entraînement principal :

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/base.yaml \
  --set project.device=cuda \
  --set project.output_dir=outputs/gpu-preflight \
  --set training.epochs=1 \
  --set data.batch_size=1 \
  --set data.num_workers=2 \
  --set data.persistent_workers=false \
  --set training.gradient_accumulation_steps=4
```

Après validation complète de cette époque, poursuivez de l'époque 2 jusqu'au total configuré
dans `base.yaml`. La commande suivante écrit le run final dans `outputs/base` sans modifier le
dossier de préflight :

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/base.yaml \
  --set project.device=cuda \
  --resume outputs/gpu-preflight/checkpoints/last.pt
```

Sur un GPU plus petit, ajoutez `--set data.batch_size=1` et
`--set training.gradient_accumulation_steps=8`, ou utilisez `configs/lora.yaml`.

Pour reprendre sans écraser un run existant :

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/base.yaml \
  --resume outputs/base/checkpoints/last.pt
```

Surveillez le run avec `tail -f outputs/base/train.log`, `nvidia-smi` et, si souhaité,
`tensorboard --logdir outputs/base/tensorboard`. Une fois terminé, produisez les métriques,
prédictions, visualisations et le rapport HTML :

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --config configs/base.yaml \
  --checkpoint outputs/base/checkpoints/best.pt \
  --split test \
  --device cuda \
  --precision auto
```

Les checkpoints sont dans `outputs/base/checkpoints/`; les historiques et logs dans
`outputs/base/`; les résultats d'évaluation dans `outputs/base/evaluation/test/`.

### Démonstration client sur trois images

Le livrable contient seulement trois images `CAM_FRONT` du split test nuScenes mini : suivi de
voie, virage à gauche et virage à droite. Il ne contient pas les 5,9 Go du dataset complet.
Après l'installation et `python scripts/download_models.py`, lancez les trois inférences en une
seule commande :

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_demo_examples.py
```

Le modèle n'est chargé qu'une fois et les trois exemples sont traités ensemble sur GPU. Les
résultats apparaissent dans :

- `outputs/demo-nuscenes/overview.png` : planche visuelle des trois résultats ;
- `outputs/demo-nuscenes/follow-lane.{json,png}` ;
- `outputs/demo-nuscenes/turn-left.{json,png}` ;
- `outputs/demo-nuscenes/turn-right.{json,png}` ;
- `outputs/demo-nuscenes/summary.json` : ADE/FDE par exemple et moyennes.

Chaque graphique superpose la prédiction bleue, la trajectoire nuScenes verte et l'incertitude
prédite. Les images et métadonnées sources sont dans `data/demo-nuscenes/`; leur intégrité peut
être vérifiée avec `cd data/demo-nuscenes && sha256sum -c SHA256SUMS`.

### Résultat du run livré

Le run fourni a effectué 20 époques sur nuScenes mini avec BF16 sur une A100 40 Go. Le
checkpoint retenu par l'ADE de validation est celui de l'époque 4 (ADE validation 4,1227 m,
FDE validation 7,1152 m). `last.pt` contient l'état de l'époque 20 et sert uniquement à la
reprise. Sur les 37 exemples de test, `best.pt` obtient :

| Mesure | Valeur |
|---|---:|
| ADE | 8,3506 m |
| FDE | 16,6344 m |
| Miss Rate (seuil 2 m) | 97,30 % |
| Conformité à l'instruction | 0,00 % |
| Erreur latérale moyenne | 1,8945 m |
| Erreur longitudinale moyenne | 7,6914 m |

Ces résultats prouvent le fonctionnement de bout en bout, pas une aptitude au déploiement. Le
mini-split ne contient que 251 exemples d'entraînement et une seule scène de test ; la
détérioration après l'époque 4 montre un sur-apprentissage marqué. Les valeurs complètes et les
conditions exactes sont dans `outputs/base/evaluation/test/metrics.json` et
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Vérification rapide sans nuScenes

Le smoke test crée ses fichiers dans un dossier temporaire, construit le modèle tiny, effectue
un forward/backward, calcule les métriques, sauvegarde et recharge un checkpoint :

```powershell
python scripts\smoke_test.py
```

Pour voir un petit entraînement complet :

```powershell
python -m dataset.create_demo_data --output data/demo --samples 48
python train.py --config configs/tiny.yaml
python evaluate.py `
  --config configs/tiny.yaml `
  --checkpoint outputs/tiny/checkpoints/best.pt `
  --split test
```

## Télécharger nuScenes mini

Le script utilise l'URL officielle `https://www.nuscenes.org/data/v1.0-mini.tgz`, reprend un
téléchargement partiel, bloque les traversées de répertoires dans l'archive et vérifie les
tables et images attendues.

```powershell
python -m dataset.download_nuscenes_mini --root data/nuscenes
```

Ou :

```powershell
.\scripts\download_nuscenes.ps1
```

Vérifier une installation existante sans télécharger :

```powershell
python -m dataset.download_nuscenes_mini --root data/nuscenes --verify-only
```

Le fallback de commandes `map_context` exige également l'extension cartographique nuScenes.
Le split mini ne contient pas ces JSON d'expansion :

```bash
python -m dataset.download_nuscenes_maps --root data/nuscenes
python -m dataset.download_nuscenes_maps --root data/nuscenes --verify-only
```

Le téléchargeur utilise l'archive officielle v1.3, contrôle son SHA-256 et refuse les chemins
d'archive non sûrs. Les quatre cartes doivent se trouver sous
`data/nuscenes/maps/expansion/` avant le preprocessing.

Résultat attendu :

```text
data/nuscenes/
├── maps/
├── samples/
│   └── CAM_FRONT/
├── sweeps/
└── v1.0-mini/
    ├── calibrated_sensor.json
    ├── ego_pose.json
    ├── sample.json
    ├── sample_data.json
    └── scene.json
```

Voir [`docs/DATASET.md`](docs/DATASET.md) pour les licences, le schéma final, les masques et
l'adaptation au split complet.

Pour le split complet, téléchargez `v1.0-trainval` depuis le site nuScenes dans
`data/nuscenes`, puis utilisez la configuration dédiée :

```powershell
python -m dataset.preprocess_nuscenes --config configs/trainval.yaml
python train.py --config configs/trainval.yaml
```

## Préparer les données

```powershell
python -m dataset.preprocess_nuscenes --config configs/base.yaml
```

Le preprocessing :

1. parcourt les keyframes de chaque scène ;
2. charge la pose ego associée à `CAM_FRONT` ;
3. collecte les poses futures jusqu'à 6 s ;
4. transforme la trajectoire globale dans le repère ego courant ;
5. rééchantillonne à 0,5 s et marque les points manquants ;
6. estime vitesse, accélération et vitesse de lacet depuis l'historique uniquement ;
7. charge une commande externe indépendante de la cible ou, à défaut, l'infère depuis la pose
   courante et la topologie de carte nuScenes ;
8. crée les splits au niveau des scènes ;
9. écrit `train.jsonl`, `val.jsonl`, `test.jsonl`, `metadata.json` et `stats.json`.

### Source des commandes de navigation

Le mode recommandé utilise un fichier externe JSON/JSONL. Il doit déclarer explicitement
`target_independent: true`; les champs tels que `future_trajectory`, `target_waypoints` ou
`trajectory_target` sont rejetés. Exemple JSON :

```json
{
  "source_ref": "DriveLM-or-route-log:v1",
  "target_independent": true,
  "commands": {
    "nuscenes-sample-token": {
      "command_type": "turn_left",
      "issued_at_timestamp_us": 1533151603512404
    }
  }
}
```

Types acceptés : `turn_left`, `turn_right`, `go_straight`, `follow_lane`, `stop`.

```powershell
python -m dataset.preprocess_nuscenes `
  --config configs/base.yaml `
  --navigation-commands data/navigation_commands.json `
  --command-fallback require_external `
  --overwrite
```

Sans annotations externes, `command_fallback=map_context` suit la géométrie de la voie courante
et uniquement les successeurs non ambigus. À une bifurcation ambiguë il émet `follow_lane` au
lieu de deviner la branche réellement parcourue. Ce fallback supprime la fuite de cible mais
reste une supervision plus faible qu'un journal de route indépendant.

Pour régénérer explicitement :

```powershell
python -m dataset.preprocess_nuscenes --config configs/base.yaml --overwrite
```

Pour déboguer sur 100 frames :

```powershell
python -m dataset.preprocess_nuscenes `
  --config configs/base.yaml `
  --max-samples 100 `
  --overwrite
```

Contrôler le manifeste et les images :

```powershell
python -m dataset.inspect_dataset `
  data/processed/nuscenes-mini/train.jsonl `
  --root data/nuscenes `
  --waypoints 12 `
  --strict
```

## Télécharger les poids à l'avance

Transformers les télécharge automatiquement au premier lancement. Pour préparer une machine
de calcul :

```powershell
python scripts\download_models.py
```

Les modèles configurés par défaut sont :

- `google/siglip-base-patch16-224` ;
- `Qwen/Qwen2.5-0.5B-Instruct`.

On peut remplacer Qwen par un autre checkpoint Qwen causal compatible en modifiant `name` et
`output_dim` dans YAML. La taille cachée déclarée est vérifiée au chargement.

## Entraîner

```powershell
python train.py --config configs/base.yaml
```

Modifier ponctuellement une valeur sans éditer YAML :

```powershell
python train.py `
  --config configs/base.yaml `
  --set training.epochs=5 `
  --set data.batch_size=2 `
  --set training.gradient_accumulation_steps=8
```

Reprendre un entraînement :

```powershell
python train.py `
  --config configs/base.yaml `
  --resume outputs/base/checkpoints/last.pt
```

La reprise restaure le modèle, l'optimiseur, le scheduler, le scaler AMP, les compteurs,
l'early stopping et les générateurs aléatoires de chaque processus. Un checkpoint dont la
structure ne correspond pas à la configuration active est refusé explicitement.

Adaptation LoRA de Qwen, avec le backbone de langage gelé :

```powershell
python train.py --config configs/lora.yaml
```

Artefacts :

```text
outputs/base/
├── checkpoints/
│   ├── best.pt
│   ├── last.pt
│   └── epoch-XXXX.pt
├── tensorboard/
├── history.csv
├── history.jsonl
├── resolved_config.yaml
├── train.log
└── train.jsonl
```

`best.pt` est le checkpoint sélectionné par l'ADE de validation. `last.pt` est le dernier état
reprenable et contient aussi l'optimiseur, le scheduler, AMP, l'early stopping et les états RNG.
Pour une livraison d'inférence, conservez au minimum `best.pt`, `resolved_config.yaml`,
`history.csv`, `train.log` et le dossier d'évaluation. Conservez aussi `last.pt` si le client doit
pouvoir reprendre l'entraînement.

Vérifier l'intégrité des checkpoints livrés :

```bash
cd outputs/base/checkpoints
sha256sum -c SHA256SUMS
cd ../../..
```

Afficher TensorBoard :

```powershell
tensorboard --logdir outputs/base/tensorboard
```

Pour plusieurs GPU sous Linux :

```bash
torchrun --standalone --nproc-per-node=4 train.py --config configs/base.yaml
```

Voir [`docs/TRAINING.md`](docs/TRAINING.md) pour les stratégies de gel/dégel, LoRA, mémoire et
réglage des poids de loss.

## Évaluer

```powershell
python evaluate.py `
  --config configs/base.yaml `
  --checkpoint outputs/base/checkpoints/best.pt `
  --split test
```

Le dossier `outputs/base/evaluation/test/` contient :

- `metrics.json` : métriques et métadonnées ;
- `predictions.jsonl` : plan, démonstration enregistrée, commande/provenance, incertitude et
  identifiants ;
- `report.html` : rapport autonome ;
- `visualizations/*.png` : image caméra et trajectoires en vue ego.

Métriques principales :

- **ADE** : moyenne des distances aux points valides ;
- **FDE** : erreur au dernier point valide ;
- **miss rate** : fraction dont la FDE dépasse le seuil ;
- **command compliance** : fraction des plans dont le déplacement final respecte la commande
  discrète (`left/right/straight/stop`) ;
- erreurs latérale et longitudinale ;
- erreur de cap et de vitesse ;
- NLL et couvertures 1σ/2σ ;
- violations de vitesse, accélération, jerk, courbure et accélération latérale.

Ce sont des métriques open-loop. Elles ne remplacent pas une simulation closed-loop.

Pour forcer un dossier de résultats explicite :

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --config configs/base.yaml \
  --checkpoint outputs/base/checkpoints/best.pt \
  --split test \
  --device cuda \
  --precision auto \
  --output-dir outputs/base/evaluation/test
```

## Faire un essai image + commande

L'interface accepte une image frontale et une commande structurée parmi `turn_left`,
`turn_right`, `go_straight`, `follow_lane` et `stop`. Elle ne prend pas encore une phrase libre :
le texte canonique destiné à Qwen est construit depuis `--command`.

```powershell
python infer.py `
  --config configs/base.yaml `
  --checkpoint outputs/base/checkpoints/best.pt `
  --image data/nuscenes/samples/CAM_FRONT/n008-2018-08-01-15-16-36-0400__CAM_FRONT__1533151603512404.jpg `
  --command turn_left `
  --ego-x 412.8 `
  --ego-y 1059.3 `
  --ego-heading 1.57 `
  --ego-speed 7.2 `
  --output outputs/inference/left_turn.json `
  --visualization outputs/inference/left_turn.png
```

La sortie JSON ressemble à :

```json
{
  "navigation_command": {
    "command_type": "turn_left",
    "text": "Navigation command: turn left at the next permitted junction.",
    "source": "inference_input",
    "target_independent": true
  },
  "coordinate_frame": "ego",
  "coordinate_convention": {"x": "forward_meters", "y": "left_meters"},
  "waypoint_interval_seconds": 0.5,
  "trajectory": [
    {"time": 0.5, "x": 2.4, "y": 0.1, "yaw": 0.04, "speed": 4.8},
    {"time": 1.0, "x": 4.8, "y": 0.4, "yaw": 0.12, "speed": 4.9}
  ],
  "trajectory_std": [[0.7, 0.6], [0.8, 0.7]],
  "controls": [{"acceleration_mps2": -0.2, "curvature_1pm": 0.03}]
}
```

Pour tester uniquement le câblage avec le modèle tiny non entraîné :

```powershell
python -m dataset.create_demo_data --output data/demo --samples 48
python infer.py `
  --config configs/tiny.yaml `
  --image data/demo/images/frame_00000.jpg `
  --command go_straight `
  --allow-random-init `
  --output outputs/inference/tiny-random.json
```

Une sortie `--allow-random-init` n'a aucune valeur de conduite ; elle ne vérifie que l'API.

## Tests et qualité

```powershell
python -m pytest -q
python -m ruff check .
python -m mypy .
python -m compileall -q .
python scripts\smoke_test.py
```

Les tests ne téléchargent ni nuScenes ni les poids Qwen/SigLIP. Le profil tiny est construit
localement.

## Choix de configuration importants

| Clé | Rôle | Défaut base |
|---|---|---:|
| `data.image_size` | résolution carrée | 224 |
| `data.num_waypoints` | nombre d'actions | 12 |
| `data.waypoint_interval` | pas temporel | 0,5 s |
| `data.navigation_commands` | annotations de route indépendantes | null |
| `data.command_fallback` | `map_context` ou `require_external` | map_context |
| `data.map_command_lookahead_meters` | aperçu de géométrie de voie | 35 m |
| `model.fusion.hidden_dim` | dimension multimodale | 512 |
| `model.fusion.num_latents` | tokens de scène | 32 |
| `model.fusion.position_scale_meters` | normalisation des positions globales | 1000 m |
| `model.language.unfreeze_last_n_layers` | blocs Qwen entraînés | 2 |
| `model.vision.trainable` | entraînement complet SigLIP | faux |
| `model.language.use_lora` | adaptation PEFT | faux |
| `training.precision` | fp32/fp16/bf16/auto | auto |
| `training.gradient_accumulation_steps` | accumulation | 4 |

Les champs `data.num_waypoints`, `model.action_head.num_waypoints` et
`horizon_seconds / waypoint_interval` doivent être égaux ; le loader refuse sinon de démarrer.

## Limites connues

- une seule caméra frontale est utilisée ;
- nuScenes n'a pas de commande de navigation native par frame : pour une étude rigoureuse,
  fournissez des annotations externes indépendantes ; le fallback carte est volontairement
  conservateur aux bifurcations ;
- la carte sert au preprocessing des commandes fallback mais aucune carte HD, LiDAR, radar ou
  séquence multi-frame n'entre directement dans le modèle ;
- aucune collision avec les agents ou la route n'est directement optimisée ;
- nuScenes mini est trop petit pour conclure scientifiquement ;
- les métriques sont open-loop et ne mesurent pas les réactions en boucle fermée ;
- ADE/FDE mesurent l'imitation de la trajectoire enregistrée, tandis que `command_compliance`
  vérifie séparément le respect du conditionnement ;
- les checkpoints de base dépendent des licences nuScenes, SigLIP et Qwen.

## Inspirations et crédits

Le projet est une implémentation originale, inspirée conceptuellement par :

- [OpenDriveVLA](https://github.com/DriveVLA/OpenDriveVLA), notamment la séparation préparation,
  inférence et évaluation et l'usage d'un grand modèle langage-action ;
- [AutoVLA](https://github.com/ucla-mobility/AutoVLA), notamment Qwen, la préparation multi-dataset
  et la représentation explicite des actions ;
- [awesome-vla-for-ad](https://github.com/worldbench/awesome-vla-for-ad), pour la taxonomie VLA
  en conduite autonome ;
- [nuScenes devkit](https://github.com/nutonomy/nuscenes-devkit) et le tutoriel officiel ;
- [Transformers SigLIP](https://huggingface.co/docs/transformers/model_doc/siglip) et
  [Qwen2](https://huggingface.co/docs/transformers/model_doc/qwen2).

Aucun code des trois dépôts d'inspiration n'est copié. Vérifiez leurs licences et celles des
poids/données avant redistribution. Le code RoadVLA est fourni sous Apache-2.0.
