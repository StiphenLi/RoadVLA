# Entraînement command-conditioned

## Avant l'entraînement

Validez les manifests avec `dataset.inspect_dataset`. Le schéma v2 rejette une commande non
indépendante, un horodatage postérieur à l'image et une divergence entre `instruction` et
`navigation_command.text`. Pour une expérience principale, utilisez des annotations externes
avec `command_fallback=require_external`. Le fallback carte convient aux essais mais fournit
une intention plus faible aux intersections ambiguës.

## Optimisation

La loss reste une imitation masquée de la trajectoire enregistrée et supervise aussi la vitesse
future fournie par le manifeste. Commencez avec SigLIP gelé
et les derniers blocs Qwen dégelés. AdamW utilise un taux distinct pour les encodeurs et la
politique; warmup, cosinus, AMP, accumulation et clipping restent inchangés.

Pour adapter Qwen avec LoRA sans dégeler son backbone :

```bash
python train.py --config configs/lora.yaml
```

Une reprise depuis `last.pt` restaure aussi l'état d'early stopping et les générateurs
aléatoires de chaque rang distribué. Les champs structurels du YAML sont comparés à ceux du
checkpoint avant le chargement des poids.

## Validation

Suivez ensemble ADE/FDE et `command_compliance`. Une bonne imitation moyenne avec une faible
conformité indique que la politique ignore la commande; une conformité élevée avec une ADE
faible seulement sur certaines sources peut révéler des annotations de route bruitées.

Les checkpoints sont toujours sélectionnés sur l'ADE. `predictions.jsonl` exporte la commande
et sa provenance pour permettre une analyse par `command_type` et `command_source`.

## Débogage

Le profil tiny utilise un scénario synthétique causal : le type de commande est fixé avant la
génération de la cible. Sur-apprenez d'abord 16–32 exemples, puis vérifiez les métriques par
commande avant de passer à nuScenes.

