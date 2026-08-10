# Données nuScenes pour l'ego trajectory planning

## Causalité du pipeline

Pour chaque keyframe `CAM_FRONT`, le pipeline construit deux branches distinctes :

1. **Entrées disponibles au temps courant** : image, pose courante, état ego estimé depuis les
   poses passées, commande de navigation externe ou contexte de carte courant.
2. **Cible d'imitation** : poses ego suivantes, transformées dans le repère ego courant puis
   rééchantillonnées aux temps de planification.

La branche commande ne reçoit jamais `trajectory`, `waypoints`, vitesses futures ou masque de
cible. L'état ego ne consulte pas l'échantillon suivant.

## Commandes de navigation

Priorité des sources :

1. annotation externe indexée par `id` ou `sample_token` ;
2. fallback `map_context`, déterminé depuis la pose actuelle, la voie la plus proche et ses
   successeurs uniquement lorsqu'ils sont non ambigus ;
3. à une bifurcation ambiguë, `follow_lane` plutôt qu'une branche déduite du déplacement futur.

Le mode `require_external` échoue dès qu'une annotation manque. C'est le mode conseillé pour
des expériences où la commande représente un objectif de route réel.

Format JSON externe :

```json
{
  "source_ref": "route-log:v1",
  "target_independent": true,
  "commands": {
    "sample-token": {
      "command_type": "turn_right",
      "text": "Turn right at the next permitted junction.",
      "issued_at_timestamp_us": 1533151603512404
    }
  }
}
```

Chaque commande doit déclarer `target_independent: true`. Si un horodatage est fourni, il doit
être antérieur ou égal à celui de l'image. Le loader rejette les champs caractéristiques d'une
étiquette future (`future_trajectory`, `target_waypoints`, etc.).

## Schéma JSONL v2

Chaque ligne contient `instruction` et l'objet structuré `navigation_command` :

```json
{
  "schema_version": "roadvla.frame.v2",
  "instruction": "Navigation command: continue straight.",
  "navigation_command": {
    "command_type": "go_straight",
    "text": "Navigation command: continue straight.",
    "source": "external",
    "source_ref": "route-log:v1",
    "target_independent": true,
    "issued_at_timestamp_us": 1533151603000000,
    "route_context": {}
  },
  "trajectory": {"waypoints": [], "valid_mask": [], "coordinate_frame": "ego"}
}
```

`instruction` doit être strictement égal à `navigation_command.text`. Les types acceptés sont
`turn_left`, `turn_right`, `go_straight`, `follow_lane` et `stop`. Les sources acceptées sont
`external`, `map_context` et `synthetic_scenario`.

## Construction de la cible

Les translations globales futures sont recentrées et tournées dans le repère ego de l'image.
Les yaws sont déroulés avant interpolation. Les points au-delà de la dernière pose disponible
répètent la dernière position mais sont marqués invalides et exclus de la loss/métriques.

## Splits et migration

Les splits restent réalisés par scène. Les anciens manifests `roadvla.frame.v1` doivent être
recréés : ils ne contiennent aucune provenance permettant de prouver l'indépendance de la
commande. Utilisez `--overwrite` après avoir choisi la source de commandes v2.

nuScenes mini sert au débogage. Pour `v1.0-trainval`, placez les tables, cartes et images du
jeu officiel sous `data/nuscenes`, puis exécutez :

```bash
python -m dataset.preprocess_nuscenes --config configs/trainval.yaml
python -m dataset.inspect_dataset data/processed/nuscenes-trainval/train.jsonl \
  --root data/nuscenes --waypoints 12 --strict
```

Le téléchargement complet exige d'accepter la licence nuScenes ; le dépôt ne contourne pas
ce mécanisme et n'embarque aucune donnée propriétaire.

