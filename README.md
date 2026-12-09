# RoadVLA

RoadVLA est un modèle Vision-Language-Action de recherche qui prédit une trajectoire ego à
partir d’une image `CAM_FRONT`, d’une commande de navigation et de l’état courant du véhicule.
Il produit 12 waypoints à 0,5 seconde, soit un horizon de 6 secondes, avec cap, vitesse,
incertitude et contrôles auxiliaires.

**Pour préparer un entraînement sur le corpus trainval complet, suivre le
[guide de lancement de bout en bout](docs/TRAINING.md)** : installation Linux/Windows,
téléchargement des dix archives et des cartes, préparation, contrôles sur le GPU cible,
entraînement, reprise et évaluation. Aucune donnée ni aucun poids n'est fourni dans Git.

> Ce projet est destiné à la recherche et à la simulation. Il n’est ni certifié ni suffisant
> pour piloter un véhicule réel.

## Contenu du dépôt

```text
configs/       configurations nuScenes mini, trainval et LoRA
dataset/       téléchargement, vérification et preprocessing nuScenes
models/        SigLIP, Qwen, fusion multimodale et tête de trajectoire
training/      entraînement, AMP, checkpoints et reprise
evaluation/    métriques, prédictions, visualisations et rapport HTML
scripts/       installation et commandes pratiques Linux/Windows
docs/          architecture, données, entraînement, inférence et dépannage
train.py       entraînement
evaluate.py    évaluation d’un checkpoint
infer.py       inférence image + commande
```

La version source suivie par Git ne contient volontairement ni dataset, ni environnement Python,
ni cache de modèles, ni checkpoint. Ces éléments sont générés localement et ignorés par Git.
Un clone neuf doit donc suivre les étapes d'installation et de téléchargement ci-dessous.

## Deux choix de dataset

| Choix | Configuration | Usage | Données conservées |
|---|---|---|---|
| nuScenes mini | `configs/mini.yaml` | validation rapide du pipeline | `CAM_FRONT` du split mini |
| nuScenes trainval | `configs/trainval.yaml` | entraînement principal | tables, cartes et keyframes `CAM_FRONT` uniquement |

nuScenes mini est trop petit pour entraîner un modèle fiable. Pour un modèle final, utilisez
`configs/trainval.yaml`.

Les résultats mini historiques décrivent un entraînement de 20 époques, avec `best.pt` à
l'époque 7. Ces fichiers ne sont pas inclus dans un clone neuf et ne valident pas les
corrections actuelles. Le décodage signé nécessite un nouvel entraînement ; voir
[CORRECTIONS_2026-12-08.md](CORRECTIONS_2026-12-08.md) pour les vérifications réalisées,
les prérequis et le mode explicite de lecture des anciens checkpoints.

## Prérequis

- Linux ou Windows, Python 3.10/3.11 et Git ;
- GPU NVIDIA recommandé, avec au moins 12 Go de VRAM ;
- 10 à 15 Go pour l’environnement et les poids SigLIP/Qwen ;
- mini : quelques Go ;
- trainval sélectif : environ 315 Go de trafic réseau et au moins 70 Go de stockage
  temporaire, plus l’espace nécessaire aux checkpoints ;
- acceptation des licences nuScenes, SigLIP et Qwen.

Le trainval officiel est composé de dix archives compressées. Le téléchargeur les traite une
par une et ne conserve que `samples/CAM_FRONT` ; LiDAR, radar, sweeps et autres caméras ne sont
pas extraits.

## Installation Linux avec CUDA

```bash
nvidia-smi
chmod +x scripts/*.sh
TORCH_INDEX=https://download.pytorch.org/whl/cu124 \
  PYTHON_BIN=python3.10 \
  ./scripts/setup.sh
source .venv/bin/activate
```

Adaptez `cu124` à la machine (`cu124`, `cu128` ou plus récent), avec torch >= 2.6. N’installez pas une roue CPU
pour un entraînement GPU. Vérifiez ensuite :

```bash
python scripts/verify_setup.py
python - <<'PY'
import torch
print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available(), torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "absent")
PY
```

## Installation Windows

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup.ps1 -Torch cu124
.\.venv\Scripts\Activate.ps1
python scripts\verify_setup.py
```

## Choix A — nuScenes mini

```bash
python -m dataset.download_nuscenes_mini --root data/nuscenes
python -m dataset.download_nuscenes_mini --root data/nuscenes --verify-only
python -m dataset.download_nuscenes_maps --root data/nuscenes
python -m dataset.download_nuscenes_maps --root data/nuscenes --verify-only
python -m dataset.preprocess_nuscenes --config configs/mini.yaml
```

Sous Windows, `scripts/download_nuscenes.ps1` télécharge mini. Les autres commandes Python sont
identiques.

## Choix B — nuScenes trainval sélectif

Si `aria2c` est installé, il est utilisé automatiquement pour accélérer et reprendre le
téléchargement. Sinon, un téléchargeur Python reprenable est utilisé.

```bash
python -m dataset.download_nuscenes_trainval \
  --root data/nuscenes \
  --archive-dir data/nuscenes-archives
python -m dataset.download_nuscenes_trainval \
  --root data/nuscenes --verify-only
python -m dataset.download_nuscenes_maps --root data/nuscenes
python -m dataset.download_nuscenes_maps --root data/nuscenes --verify-only
python -m dataset.preprocess_nuscenes --config configs/trainval.yaml
```

Sous Windows, utilisez `scripts/download_nuscenes_trainval.ps1`. Pour placer les données sur
un autre disque :

```bash
python -m dataset.download_nuscenes_trainval \
  --root /data/roadvla-nuscenes \
  --archive-dir /data/roadvla-archives
python -m dataset.preprocess_nuscenes \
  --config configs/trainval.yaml \
  --set data.root=/data/roadvla-nuscenes
```

Les fichiers `.part` permettent la reprise. Chaque archive est supprimée après extraction
réussie. Ajoutez `--keep-archives` uniquement si plusieurs centaines de Go sont disponibles.

## Vérifier les manifests

Mini :

```bash
for split in train val test; do
  python -m dataset.inspect_dataset \
    "data/processed/nuscenes-mini/${split}.jsonl" \
    --root data/nuscenes --waypoints 12 --strict
done
```

Trainval :

```bash
for split in train val test; do
  python -m dataset.inspect_dataset \
    "data/processed/nuscenes-trainval/${split}.jsonl" \
    --root data/nuscenes --waypoints 12 --strict
done
```

Avec un dataset placé ailleurs, adaptez `--root`.

## Télécharger SigLIP et Qwen

```bash
python scripts/download_models.py
```

Les modèles par défaut sont `google/siglip-base-patch16-224` et
`Qwen/Qwen2.5-0.5B-Instruct`.

Avant un run long, vérifier les données ensemble et le vrai forward/backward :

```bash
python scripts/verify_setup.py --config configs/trainval.yaml --require-dataset --require-cuda --check-images
python scripts/verify_setup.py --config configs/trainval.yaml --require-dataset --require-cuda --check-models
```

`--check-models` charge les backbones et un vrai batch sans mise à jour des poids. Le profil
par défaut utilise des commandes faibles déduites de la carte, ne génère pas de commande
`stop` et ne garantit pas que le trajet enregistré correspond à cette intention. Pour une
étude du suivi d'instructions, fournir les annotations de route externes décrites dans
[le guide](docs/TRAINING.md#5-choisir-la-provenance-des-commandes).

## Entraîner

Contrôle GPU prudent d’une époque avec mini :

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/mini.yaml \
  --set project.device=cuda \
  --set project.output_dir=outputs/mini-preflight \
  --set training.epochs=1 \
  --set data.batch_size=1 \
  --set data.num_workers=2 \
  --set data.persistent_workers=false
```

Entraînement mini :

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config configs/mini.yaml
```

Entraînement principal trainval :

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/trainval.yaml \
  --set project.device=cuda \
  --set data.batch_size=1 \
  --set data.num_workers=2 \
  --set training.gradient_accumulation_steps=8
```

Pour un autre disque, ajoutez `--set data.root=/data/roadvla-nuscenes`. En cas d’OOM, gardez
le batch à 1 ; le profil alternatif `configs/trainval_lora.yaml` applique LoRA à trainval.
Augmenter l'accumulation change le batch effectif, sans réduire la mémoire du batch physique.

Reprise trainval :

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config outputs/trainval/resolved_config.yaml \
  --resume outputs/trainval/checkpoints/last.pt
```

`last.pt` sert à reprendre ; `best.pt` est sélectionné sur l’ADE de validation.

## Suivre un entraînement

```bash
tail -f outputs/trainval/train.log
watch -n 2 nvidia-smi
tensorboard --logdir outputs/trainval/tensorboard
```

Avec `tmux`, lancez `tmux new -s roadvla`, démarrez l’entraînement, puis détachez avec
`Ctrl-b d`. Sans `tmux` :

```bash
nohup bash -lc 'source .venv/bin/activate && CUDA_VISIBLE_DEVICES=0 python train.py --config configs/trainval.yaml' \
  > outputs/trainval-launch.log 2>&1 &
echo $! > outputs/trainval.pid
tail -f outputs/trainval-launch.log
kill -INT "$(cat outputs/trainval.pid)"
```

## Évaluer

```bash
# mini
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --config configs/mini.yaml \
  --checkpoint outputs/mini/checkpoints/best.pt \
  --split test --device cuda --precision auto

# trainval
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --config configs/trainval.yaml \
  --checkpoint outputs/trainval/checkpoints/best.pt \
  --split test --device cuda --precision auto
```

`outputs/<run>/evaluation/test/` contient `metrics.json`, `predictions.jsonl`, `report.html` et
`visualizations/*.png`. Les métriques incluent ADE, FDE, Miss Rate, conformité à la commande,
calibration et violations cinématiques.

## Inférence image + texte

Utilisez la même configuration que celle du checkpoint :

```bash
python infer.py \
  --config configs/mini.yaml \
  --checkpoint outputs/mini/checkpoints/best.pt \
  --image path/to/front.jpg \
  --text "Tourne à gauche" \
  --ego-x 412.8 --ego-y 1059.3 --ego-heading 1.57 \
  --ego-speed 7.2 --device cuda --precision auto \
  --output outputs/inference/result.json \
  --visualization outputs/inference/result.png
```

Le texte doit exprimer l'une des cinq commandes apprises : tourner à gauche/droite, continuer
tout droit, suivre la voie ou s'arrêter. Le script accepte aussi l'interface structurée
`--command turn_left`. Il normalise le texte vers la formulation canonique vue pendant
l'entraînement. La sortie est en coordonnées ego (`+x` avant, `+y` gauche).

## Vérification du code

Les tests offline créent de petites fixtures temporaires pour vérifier gradients, pipeline
d'entraînement réduit, checkpoints/reprise et téléchargement. Ils ne téléchargent ni données
ni poids et ne lancent pas le run de production. La CI exécute ces tests et les contrôles :

```bash
python scripts/verify_setup.py --config configs/mini.yaml
python -m unittest discover -s tests -v
python -m ruff check .
python -m mypy .
python -m compileall -q .
```

## Documentation et artefacts

- [Architecture](docs/ARCHITECTURE.md)
- [Dataset](docs/DATASET.md)
- [Entraînement](docs/TRAINING.md)
- [Inférence](docs/INFERENCE.md)
- [Fiche modèle](docs/MODEL_CARD.md)
- [Dépannage](docs/TROUBLESHOOTING.md)

Un run génère `checkpoints/best.pt`, `checkpoints/last.pt`, `history.csv`, `history.jsonl`,
`resolved_config.yaml`, `train.log`, le dossier TensorBoard et les résultats d’évaluation sous
`outputs/<run>/`. Le code est sous licence Apache-2.0 ; nuScenes, SigLIP et Qwen conservent
leurs propres licences.
