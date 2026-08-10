# Inférence de planning

`infer.py` exige une commande structurée avec `--command` : `turn_left`, `turn_right`,
`go_straight`, `follow_lane` ou `stop`. Le script génère le même texte canonique que le dataset,
encode l'image, la pose et l'état cinématique ego, puis renvoie un plan dans le repère ego courant.

```bash
python infer.py \
  --config configs/trainval.yaml \
  --checkpoint outputs/trainval/checkpoints/best.pt \
  --image path/to/front.jpg \
  --command turn_left \
  --ego-x 412.8 \
  --ego-y 1059.3 \
  --ego-heading 1.57 \
  --ego-speed 7.2 \
  --device cuda \
  --precision auto \
  --output outputs/inference/result.json \
  --visualization outputs/inference/result.png
```

Pour un checkpoint mini, utilisez `configs/mini.yaml` et le chemin `outputs/mini/...`. La
configuration doit toujours correspondre à celle qui a construit le checkpoint.

La sortie JSON conserve l'objet `navigation_command` ainsi que les waypoints, incertitudes et
contrôles éventuels. `ego-x` et `ego-y` sont les coordonnées globales en mètres et
`ego-heading` est en radians. La trajectoire de sortie reste exprimée dans le repère ego local.
Les valeurs d'état ego sont en SI. À zéro, l'API reste valide mais peut
être hors distribution par rapport à l'entraînement.

Le JSON contient la trajectoire numérique. L'option `--visualization` génère une image caméra
avec le plan prédit et son incertitude. Le plan open-loop ne doit pas commander directement un
véhicule réel sans contrôleur, contraintes, perception, supervision et validation de sécurité.

