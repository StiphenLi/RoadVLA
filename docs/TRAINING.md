# Guide complet : du clone au lancement nuScenes trainval

Ce guide prépare un entraînement neuf avec les vrais poids SigLIP et Qwen et toutes les
scènes de `v1.0-trainval`. L'utilisateur lance lui-même l'entraînement après les contrôles.
Les commandes Python sur une ligne fonctionnent sous Linux et PowerShell, depuis la racine
du dépôt, avec l'environnement activé. Arrêter à toute commande qui retourne une erreur.

## 1. Ce que signifie « complet » dans RoadVLA

Le modèle consomme une image **CAM_FRONT**, une commande et l'état ego. Le téléchargeur
parcourt les dix archives officielles trainval et conserve les tables et toutes les keyframes
CAM_FRONT ; les quatre cartes d'expansion sont téléchargées séparément. Les autres caméras,
LiDAR, radar et sweeps ne sont pas utilisés par cette architecture. Les télécharger ne rend
pas l'entraînement plus complet. Le clonage et les tests ne téléchargent aucune donnée.

Le preprocessing répartit les **850 scènes trainval** en train/validation/test internes selon
70/15/15, sans scène commune. Il ne reproduit pas le découpage officiel 700/150 : le `test`
interne est issu de trainval avec labels, pas `v1.0-test` officiel. Les frames de fin de scène
avec moins de quatre points futurs sont exclus ; les horizons partiels restants sont masqués.
Le corpus complet désigne toutes les scènes et tous les frames admissibles, en réservant
des ensembles séparés pour la validation et le test.

## 2. Machine et espace disque

Prévoir Python 3.11, Git, un GPU NVIDIA et un pilote compatibles avec la roue PyTorch choisie.
La VRAM nécessaire dépend du GPU, de la précision et du batch ; vérifier l'étape 7 avant un
long run. Le profil principal utilise un batch de 1 et une accumulation de 8, SigLIP gelé et
les deux derniers blocs Qwen dégelés. Il ne dégèle pas intégralement les deux backbones.

Le téléchargement trainval représente environ 315 Go de trafic. Prévoir au moins 70 Go
d'espace temporaire pour l'archive courante et les images conservées, plus l'environnement,
les poids et plusieurs checkpoints. Garder une marge de disque. `--keep-archives` exige
plusieurs centaines de Go. Préférer un disque local rapide à un dossier synchronisé.

Accepter les licences nuScenes et des modèles. En cas de refus HTTP, utiliser la
[page officielle nuScenes](https://www.nuscenes.org/nuscenes#download), télécharger les
archives portant les noms attendus dans `data/nuscenes-archives`, puis relancer le même
téléchargeur. Il accepte les archives locales. `--base-url` permet de choisir un autre
endpoint officiel ; le dépôt ne contourne pas une authentification requise.

## 3. Cloner et installer

```bash
git clone https://github.com/StiphenLi/RoadVLA.git
cd RoadVLA
```

Linux :

```bash
PYTHON_BIN=python3.11 TORCH_INDEX=https://download.pytorch.org/whl/cu124 bash scripts/setup.sh
source .venv/bin/activate
```

Windows PowerShell :

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup.ps1 -Torch cu124
.\.venv\Scripts\Activate.ps1
```

Choisir l'index CUDA selon le pilote et la génération du GPU. Pour une roue CUDA 12.8,
utiliser `TORCH_INDEX=https://download.pytorch.org/whl/cu128` sous Linux ou `-Torch cu128`
sous Windows. Voir les [couples officiels torch/torchvision](https://pytorch.org/get-started/previous-versions/).
Ne pas mélanger torch et torchvision de plusieurs environnements. Le dépôt demande
torch >= 2.6 et torchvision >= 0.21, car les versions récentes de Transformers exigent torch
>= 2.6. Les anciens index tels que cu121 sont arrêtés explicitement par les scripts au lieu
de laisser pip remplacer silencieusement la roue choisie.

Option Conda : `conda env create -f environment.yml`, puis `conda activate roadvla` créent
uniquement Python/pip. Installer ensuite le couple CUDA, puis les dépendances :

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e ".[nuscenes,train,dev]"
```

```bash
python -m pip check
python scripts/verify_setup.py --config configs/trainval.yaml --require-cuda
python -m unittest discover -s tests -v
python -m pip freeze > environment-resolved.txt
```

Conserver `environment-resolved.txt` avec les résultats du run : les bornes de dépendances
ne constituent pas un verrouillage de versions. À ce stade, l'avertissement d'absence de dataset est normal ; l'absence de CUDA avec
`--require-cuda` est une erreur. Les tests utilisent de petites données temporaires et des
modèles réduits, sans télécharger de poids ni entraîner le modèle de production.

## 4. Télécharger trainval et les cartes

```bash
python -m dataset.download_nuscenes_trainval --root data/nuscenes --archive-dir data/nuscenes-archives
python -m dataset.download_nuscenes_trainval --root data/nuscenes --verify-only
python -m dataset.download_nuscenes_maps --root data/nuscenes
python -m dataset.download_nuscenes_maps --root data/nuscenes --verify-only
```

Après interruption, relancer la même commande. Les `.part` reprennent un téléchargement
incomplet ; les reçus `.roadvla-downloads` permettent de sauter les archives déjà extraites
dont les images sont encore présentes avec la bonne taille. Les archives réussies sont
supprimées par défaut. Un dataset entièrement présent n'est pas retéléchargé. Ne pas utiliser
`--force` pour une reprise normale. `aria2c` est utilisé s'il est installé.

Les contrôles rapides vérifient présence et taille ; le contrôle de l'étape 7 décode les images
pour repérer les corruptions que la taille seule ne détecte pas.

Pour un autre disque, modifier `data.root` dans `configs/trainval.yaml` **avant** les étapes
suivantes et passer ce même chemin à `--root`. Exemple Windows : `D:/datasets/nuscenes`.
Les manifests peuvent rester dans `data/processed/nuscenes-trainval`.

## 5. Choisir la provenance des commandes

Le profil livré fonctionne sans annotation supplémentaire avec `command_fallback=map_context`.
Il déduit une intention de la carte courante. Cette intention peut contredire le trajet suivi
et **ne produit aucune commande `stop`**. Ce run reste une expérience d'imitation avec des
commandes faibles ; il ne valide pas la compréhension de cinq intentions de navigation.

Pour étudier le suivi de commande, fournir des annotations externes indépendantes des
trajectoires futures, correspondant à l'intention donnée au conducteur. Le format est décrit
dans [DATASET.md](DATASET.md). Configurer `data.navigation_commands` vers ce fichier et
`data.command_fallback: require_external` dans le YAML ; le preprocessing échouera si une
annotation manque. Aucun script du dépôt ne peut inventer ces annotations de route.

## 6. Préparer les trois manifests

```bash
python -m dataset.preprocess_nuscenes --config configs/trainval.yaml
python -m dataset.inspect_dataset data/processed/nuscenes-trainval/train.jsonl --root data/nuscenes --waypoints 12 --strict
python -m dataset.inspect_dataset data/processed/nuscenes-trainval/val.jsonl --root data/nuscenes --waypoints 12 --strict
python -m dataset.inspect_dataset data/processed/nuscenes-trainval/test.jsonl --root data/nuscenes --waypoints 12 --strict
```

Adapter `--root` si les données sont ailleurs. Ne pas passer `--max-samples` pour le corpus
complet. Si des manifests existent déjà, vérifier leur provenance ; choisir un nouveau
répertoire ou `--overwrite` pour les remplacer volontairement. Examiner `stats.json` et
`metadata.json` dans `data/processed/nuscenes-trainval` : scènes, exemples, commandes et sources.
Ne pas réutiliser les manifests mini.

## 7. Télécharger les backbones et vérifier le vrai parcours GPU

```bash
python scripts/download_models.py
python scripts/verify_setup.py --config configs/trainval.yaml --require-dataset --require-cuda --check-images
python scripts/verify_setup.py --config configs/trainval.yaml --require-dataset --require-cuda --check-models
```

Le premier contrôle vérifie tables, cartes, couverture des 850 scènes trainval, manifests non vides, images décodables, timestamps
des waypoints et séparation des scènes. Le second charge les vrais modèles, effectue un
forward et un backward sur un vrai batch, et vérifie loss et gradients. Il ne modifie pas les
poids et ne crée pas de checkpoint. Il détecte de nombreuses erreurs d'intégration et de VRAM,
mais n'alloue pas les états AdamW d'un entraînement complet. Pour LoRA, refaire ce contrôle
avec `configs/trainval_lora.yaml`.

En cas d'OOM, fermer les autres charges GPU, garder le batch à 1 et essayer le profil LoRA.
L'accumulation augmente le batch effectif sans réduire la mémoire d'un batch physique.

## 8. Lancer soi-même l'entraînement principal

```bash
python train.py --config configs/trainval.yaml --set project.device=cuda
```

Alternative LoRA sur le même corpus complet :

```bash
python train.py --config configs/trainval_lora.yaml --set project.device=cuda
```

Le profil historique `configs/lora.yaml` utilise mini ; ne pas le choisir pour trainval.
Les profils trainval ont 20 époques, batch 1 et accumulation 8 (batch effectif 8 sur un GPU).
Ajuster époques et batch selon le budget et la validation. Pour séparer plusieurs expériences :

```bash
python train.py --config configs/trainval.yaml --set project.device=cuda --set project.output_dir=outputs/trainval-run1
```

Sous Linux, un run long peut être lancé dans `tmux`. Sous Windows, garder la session et la
machine éveillées. Une interruption reprend depuis le dernier checkpoint d'époque ; il n'y a
pas de reprise exacte au minibatch interrompu.

## 9. Suivre et reprendre avec la configuration réellement utilisée

```bash
tensorboard --logdir outputs/trainval/tensorboard
```

Consulter `train.log`, `history.csv`, les losses et `val_ade`/`val_fde`. `last.pt` sert à
reprendre ; `best.pt` est sélectionné sur l'ADE de validation. Trois checkpoints d'époque
sont conservés, en plus de last/best. Ils incluent les backbones et peuvent occuper plusieurs
Go chacun. Surveiller le disque et la mémoire avec `nvidia-smi`.

Pour reprendre, **utiliser la configuration résolue du run** pour conserver batch,
accumulation, chemins et paramètres du scheduler :

```bash
python train.py --config outputs/trainval/resolved_config.yaml --resume outputs/trainval/checkpoints/last.pt
```

Adapter `outputs/trainval` au nom choisi. La reprise restaure optimiseur, scheduler, scaler,
early stopping et RNG principaux. Les travailleurs persistants peuvent empêcher une reprise
bit à bit identique ; ils sont désactivés dans le profil trainval. Pour changer la durée totale
d'un run commencé, planifier un nouveau scheduler : modifier uniquement `training.epochs`
ne conserve pas le calendrier d'origine.

## 10. Évaluer après l'entraînement

```bash
python evaluate.py --config outputs/trainval/resolved_config.yaml --checkpoint outputs/trainval/checkpoints/best.pt --split test --device cuda --output-dir outputs/trainval/evaluation/test
```

Sorties : `metrics.json`, `predictions.jsonl`, `report.html` et images de trajectoires.
Suivre ADE/FDE et conformité aux commandes. `follow_lane` n'est pas évalué par la métrique
de conformité ; l'absence de labels `stop` interdit de revendiquer une performance apprise
pour cette commande. Le projet est un planificateur en boucle ouverte et n'intègre pas de
simulateur de conduite en boucle fermée.

## État de validation

Les tests CPU prouvent le comportement des composants exercés, sans prouver l'absence de
tous les bugs ni les performances après entraînement. Les contrôles du corpus réel et du
GPU cible restent à effectuer aux étapes 7 et 8. Ne pas lancer le run long si un contrôle
obligatoire échoue.

Vérifications locales du 9 décembre 2026 : installation des extras `nuscenes,train,dev` dans
un environnement isolé Windows/Python 3.12 ; torch 2.15.0 CPU, torchvision 0.29.2 CPU,
Transformers 5.27.0, PEFT 0.22.0 et numpy 1.26.4. Résultat : **24 tests offline réussis**,
lint Ruff, typage mypy et compilation Python réussis. Les tests couvrent aussi les vraies classes
Qwen/SigLIP/LoRA avec de petits poids aléatoires, sans téléchargement des poids préentraînés.
Les liens metadata, blobs 01/10 et cartes ont répondu HTTP 200 à des requêtes HEAD ; les
archives n'ont pas été téléchargées ici. Les scripts PowerShell ont été analysés sans erreur
de syntaxe ; leur installation CUDA et le run sur nuScenes réel restent à tester sur la
machine cible. Les tests offline ne constituent pas une validation multi-GPU.
