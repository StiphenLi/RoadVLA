# Dépannage

## CUDA out of memory

Réduisez `data.batch_size`, augmentez `gradient_accumulation_steps`, choisissez bf16/fp16,
gelez SigLIP et Qwen, réduisez `fusion.num_latents`, ou activez le checkpointing Qwen. Redémarrez
le processus après une OOM pour libérer les allocations fragmentées.

## Impossible de trouver une image

Le manifeste stocke des chemins relatifs. Vérifiez `data.root`, puis lancez
`dataset.inspect_dataset --strict`. Ne pointez pas `data.root` vers `v1.0-mini` mais vers son
parent contenant aussi `samples/`.

## Mauvaise dimension Qwen ou SigLIP

Lors d'un changement de checkpoint, lisez `hidden_size` de son config Hugging Face et mettez à
jour `model.language.output_dim` ou `model.vision.output_dim`. RoadVLA échoue volontairement tôt.

## Le dataset mini crée un split vide

Le splitter garantit des splits non vides lorsque trois scènes ou plus sont disponibles. Si
`--max-samples` ne couvre qu'une scène, utilisez ces données pour déboguer le preprocessing, pas
pour entraîner/évaluer.

## PowerShell bloque les scripts

Utilisez uniquement pour la session courante :

```powershell
Set-ExecutionPolicy -Scope Process Bypass
```

Toutes les commandes importantes ont aussi une forme `python ...` dans le README.

