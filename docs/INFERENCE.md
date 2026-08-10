# Inférence de planning

`infer.py` exige une commande structurée avec `--command` : `turn_left`, `turn_right`,
`go_straight`, `follow_lane` ou `stop`. Le script génère le même texte canonique que le dataset,
encode l'image, la pose et l'état cinématique ego, puis renvoie un plan dans le repère ego courant.

```powershell
python infer.py `
  --config configs/base.yaml `
  --checkpoint outputs/base/checkpoints/best.pt `
  --image path/to/front.jpg `
  --command turn_left `
  --ego-x 412.8 `
  --ego-y 1059.3 `
  --ego-heading 1.57 `
  --ego-speed 7.2
```

La sortie JSON conserve l'objet `navigation_command` ainsi que les waypoints, incertitudes et
contrôles éventuels. `ego-x` et `ego-y` sont les coordonnées globales en mètres et
`ego-heading` est en radians. La trajectoire de sortie reste exprimée dans le repère ego local.
Les valeurs d'état ego sont en SI. À zéro, l'API reste valide mais peut
être hors distribution par rapport à l'entraînement.

Le plan open-loop ne doit pas commander directement un véhicule réel sans contrôleur,
contraintes, perception d'obstacles, supervision et validation de sécurité.

## Démonstration livrée sur trois exemples nuScenes

Le dossier `data/demo-nuscenes/` contient exactement trois images test et un manifeste compact
avec pose, état ego et trajectoire enregistrée. Le lanceur charge `best.pt` une seule fois,
exécute les trois exemples et génère les comparaisons visuelles :

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_demo_examples.py
```

Ouvrez ensuite `outputs/demo-nuscenes/overview.png`. Les fichiers individuels et le résumé JSON
sont conservés dans le même dossier. Le dataset nuScenes complet n'est pas requis pour cette
démonstration ; SigLIP et Qwen doivent néanmoins avoir été mis en cache avec
`python scripts/download_models.py`.

