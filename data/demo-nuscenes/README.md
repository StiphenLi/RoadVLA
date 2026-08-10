# Démonstration nuScenes — trois exemples

Ce sous-ensemble contient exactement trois images `CAM_FRONT` issues de nuScenes mini
`v1.0-mini`, split test, scène `scene-0916` : suivi de voie, virage à gauche et virage à droite.
Le fichier `examples.json` conserve les entrées ego et les trajectoires enregistrées nécessaires
à une comparaison visuelle, sans inclure le dataset nuScenes complet.

Depuis la racine du projet, après l'installation et le téléchargement de SigLIP/Qwen :

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_demo_examples.py
```

Les résultats sont écrits dans `outputs/demo-nuscenes/`. `overview.png` rassemble les trois
comparaisons caméra + vue ego ; chaque exemple possède aussi son JSON et son PNG détaillé.

Vérifier que les trois images n'ont pas été altérées :

```bash
cd data/demo-nuscenes
sha256sum -c SHA256SUMS
cd ../..
```

Les images restent soumises aux conditions nuScenes. Cette sélection doit être utilisée pour
la démonstration et l'évaluation de recherche, jamais pour commander un véhicule réel.
