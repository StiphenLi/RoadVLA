# RoadVLA — corrections du 8 décembre 2026

Base examinée : commit `d9e61ed`. Modifications locales uniquement. Aucun entraînement,
simulation, rollout, téléchargement de poids ou de dataset n'a été lancé. Aucun résultat
historique n'a été modifié. Ce rapport décrit des défauts vérifiés, pas une certification
exhaustive ni des performances après correction.

## Défauts et corrections

1. **Espace de sortie trop contraint.** Le sigmoid sur x imposait des déplacements
   strictement positifs dans le repère ego initial ; y était limité à 35 % de la limite x.
   Un arrêt exact, un déplacement vers x négatif ou un grand virage latéral étaient exclus.
   Le nouveau mode `signed` applique une borne radiale différentiable aux deux composantes :
   toutes les directions, zéro exact, norme de chaque pas au plus `max_step_distance`.
   L'initialisation conserve le déplacement initial antérieur. L'angle à l'arrêt est défini
   sans gradient NaN provenant de `atan2(0, 0)`.
2. **Compatibilité des checkpoints.** `delta_parameterization` est enregistré et vérifié,
   ainsi que `max_step_distance`, précédemment ignoré. Une ancienne configuration sans ce
   champ est interprétée comme `forward_only`. Son chargement avec le défaut `signed`
   échoue explicitement. Le mode historique reste disponible par override.
3. **Angles erronés pour x négatif.** Les métriques et diagnostics cinématiques écrasaient
   la composante x négative avant `atan2`, ramenant artificiellement des angles à 90 degrés.
   Le quadrant réel est maintenant conservé, ainsi que dans la nouvelle tête d'action.
4. **Déclaration d'indépendance des labels contournable.** `bool("false")` valait vrai.
   Les annotations externes et manifests exigent désormais la valeur booléenne `true`
   exacte. Une chaîne ou un entier ne constitue pas une attestation valide. Cela ne prouve
   pas la provenance réelle d'une annotation : elle reste à auditer par le fournisseur.
5. **Checkpointing avec couches initiales gelées.** Les encodeurs Qwen/SigLIP utilisent
   explicitement `use_reentrant=False` afin de conserver les gradients des couches
   dégelées même lorsque leurs entrées ne requièrent aucun gradient.
6. **Validation distribuée.** Le sampler d'évaluation ne complète pas les shards et peut
   leur donner des longueurs différentes ou nulles. Le forward du wrapper DDP pouvait
   alors tenter des collectives sans contrepartie. La validation appelle le modèle
   sous-jacent et synchronise les agrégats après la boucle.
7. **Évaluation trop optimiste.** Une prédiction NaN pouvait être éliminée silencieusement
   de certains agrégats. Les trajectoires, cibles et log-écarts-types non finis provoquent
   maintenant une erreur explicite. Les masques non préfixes sont rejetés ; le schéma
   imposait déjà cette contrainte, il n'était donc pas nécessaire de réinterpréter les
   trous de masque. Le score `stop` exige de rester près de l'origine à tous les pas
   valides : partir à 10 m puis revenir à zéro ne réussit plus « stop and hold ».
8. **Documentation.** Le README distingue les résultats historiques des fichiers présents
   dans un clone neuf et des nouvelles sémantiques de sortie.

## Vérifications réalisées sans entraînement

Tests : `tests/test_regressions.py`, avec tenseurs fixes et modèles factices pour la
frontière Hugging Face. Les six premiers tests ont échoué sur le code initial, puis ont
réussi après correction ; les régressions DDP et arrêt ont également été observées rouges
avant correction. La vérification des gradients effectue uniquement une dérivation de
tenseurs, sans optimiseur ni boucle d'apprentissage.

Résultat final : **11 tests réussis** (0,284 s de temps de test ; démarrage Python exclu).
PyTorch 2.6.0 CPU, torchvision 0.21.0 CPU, Python 3.12. Les quatre configurations livrées
(`base`, `mini`, `trainval`, `lora`) ont été chargées et validées. Le test DDP vérifie le
chemin d'appel sans lancer de groupe multi-processus. Les vrais poids SigLIP/Qwen et un
entraînement LoRA ne sont pas validés par ces tests.

Commande normale dans un environnement installé et cohérent :

```powershell
python -m unittest discover -s tests -v
python -m compileall -q dataset models evaluation training utils tests train.py evaluate.py infer.py
git diff --check
```

L'environnement local fourni n'était pas autonome : `rl-env` manquait de PyYAML et d'autres
dépendances, tandis que `graph-smoke` associait torch 2.15 à torchvision 0.21. Pour le contrôle
local, `rl-env` a servi d'interpréteur ; le répertoire voisin `.checks-deps` a fourni
torchvision 0.21 et le répertoire existant `graph-smoke/Lib/site-packages` a été ajouté à la
fin de `sys.path` pour les dépendances restantes. Aucun de ces environnements n'a été modifié
par ce sous-projet. Pour reproduire sur cette machine depuis RoadVLA :

```powershell
$RoadVlaPython = 'C:\Users\stiph\Documents\Codex\2026-10-26\files-mentioned-by-the-user-cv\tmp\kb_rebuild\rl-env\Scripts\python.exe'
& $RoadVlaPython -c "import sys; sys.path.append(r'..\.checks-deps'); sys.path.append(r'C:\Users\stiph\Documents\Codex\2026-10-26\files-mentioned-by-the-user-cv\tmp\kb_rebuild\graph-smoke\Lib\site-packages'); import unittest; result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover('tests')); sys.exit(not result.wasSuccessful())"
```

## À exécuter ultérieurement par l'utilisateur

Prérequis : environnement Python propre avec versions torch/torchvision compatibles,
extras `nuscenes,train`, poids SigLIP et Qwen accessibles localement ou téléchargement
autorisé, données nuScenes et cartes sous `data.root`, espace disque suffisant. Le split
trainval est requis pour une étude utile ; mini valide seulement l'intégration. Les droits
d'accès et licences des données/modèles restent nécessaires. Les commandes ci-dessous
n'ont pas été exécutées ici :

```powershell
python scripts/verify_setup.py --config configs/mini.yaml --require-dataset
python -m dataset.preprocess_nuscenes --config configs/mini.yaml
python -m dataset.inspect_dataset data/processed/nuscenes-mini/train.jsonl --root data/nuscenes --waypoints 12 --strict
python -m dataset.inspect_dataset data/processed/nuscenes-mini/val.jsonl --root data/nuscenes --waypoints 12 --strict
python -m dataset.inspect_dataset data/processed/nuscenes-mini/test.jsonl --root data/nuscenes --waypoints 12 --strict
python train.py --config configs/mini.yaml --set project.output_dir=outputs/corrected-mini
python evaluate.py --config configs/mini.yaml --checkpoint outputs/corrected-mini/checkpoints/best.pt --split test --output-dir outputs/corrected-mini/evaluation/test
```

Si les manifests existent déjà, vérifier leur provenance puis utiliser un nouveau répertoire
de préparation ou le flag `--overwrite` explicite de la préparation ; ne pas écraser des
archives par défaut. Pour des commandes externes : `--navigation-commands <annotations.json>`
et `--command-fallback require_external`. Le fallback carte utilise seulement le contexte
de voie présent ; il ne garantit pas que le trajet enregistré suit l'intention déduite.
Préférer des annotations de route indépendantes pour mesurer le suivi d'intention.

**Nouvel entraînement requis pour `signed`.** Ne pas reprendre les anciens poids avec la
nouvelle sémantique. Pour consulter exclusivement un ancien checkpoint :

```powershell
python evaluate.py --config configs/mini.yaml --checkpoint <ancien-best.pt> --set model.action_head.delta_parameterization=forward_only --output-dir outputs/legacy-recheck
```

Les résultats d'évaluation changent aussi après correction des angles et du score d'arrêt :
les anciens chiffres doivent être recalculés avant comparaison. La tête reste un planificateur
en boucle ouverte : elle ne certifie ni absence de collision, ni respect du code de la route,
ni aptitude au déploiement. Le yaw est déduit de la direction de déplacement et ne constitue
pas un prédicteur séparé d'orientation de carrosserie lors d'une marche arrière.
