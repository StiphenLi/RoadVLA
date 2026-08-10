# Architecture RoadVLA

## Contrat de planning

Entrées : image RGB normalisée, tokens de la commande, pose ego globale
`[x, y, heading]` et état cinématique `[vitesse, accélération, vitesse de lacet]`. Sorties :
`T` positions planifiées `(x,y)`, caps,
vitesses, incertitudes diagonales et contrôles auxiliaires `[accélération, courbure]`.

Le repère ego est fixé au timestamp de l'image : `+x` vers l'avant et `+y` vers la gauche.
RoadVLA est une politique de planification open-loop conditionnée par commande; la trajectoire
enregistrée n'est qu'une démonstration utilisée par la loss d'imitation.

## Encodage et fusion

SigLIP conserve les tokens de patches. Qwen est utilisé sans tête de logits et encode le texte
canonique de la commande. La pose est encodée sous la forme
`[x/scale, y/scale, sin(heading), cos(heading)]`; l'état cinématique utilise un MLP distinct.
Les deux séquences et les deux tokens ego sont projetés puis compressés par une fusion
Perceiver à requêtes latentes.

L'architecture image/langage/fusion reste identique à la version de prédiction initiale. Le
changement causal est dans le contrat des données : le texte provient désormais d'une source
indépendante de la cible.

## Tête d'action

Une requête par horizon reçoit un embedding temporel sinusoïdal et le contexte fusionné. La
tête prédit des déplacements successifs; une somme cumulative donne le plan. Elle peut aussi
produire une incertitude, une accélération et une courbure.

## Objectif et évaluation

La loss d'imitation combine NLL/Huber par waypoint, endpoint, lissage, cap, vitesse, contrôles
et régularisation d'incertitude avec masque. ADE/FDE mesurent l'écart à la démonstration enregistrée.
La métrique `command_compliance` vérifie séparément que le plan est cohérent avec
`turn_left`, `turn_right`, `go_straight` ou `stop`; `follow_lane` n'est pas réduit à un test de
déplacement latéral et n'est donc pas scoré.

## Profils

`base.yaml` utilise SigLIP/Qwen. `tiny.yaml` garde les mêmes interfaces avec des encodeurs
locaux pour les tests hors ligne. Dans le jeu synthétique, la commande de scénario est choisie
avant la génération de la trajectoire, ce qui préserve le sens causal command → target.

