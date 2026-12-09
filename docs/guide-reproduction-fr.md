# RoadVLA · Planification de trajectoire guidée par une consigne

> Document historique de présentation : les scores et certaines descriptions ci-dessous
> précèdent les corrections du décodeur signé du 8 décembre 2026 et ne valident pas le code
> actuel. Pour préparer et lancer un nouveau run trainval, utiliser [TRAINING.md](TRAINING.md).

[Aller au guide de reproduction](#mode-opératoire-de-reproduction)

**Question directrice.** À partir de ce que voit la caméra frontale, de la consigne de navigation et de l’état actuel du véhicule, où placer douze points pour représenter les six prochaines secondes de déplacement ?

## Pitch et périmètre personnel

> Comme membre central de l’équipe de recherche RoadVLA, j’ai travaillé sur un planificateur multimodal en boucle ouverte. L’image passe dans SigLIP, la consigne dans Qwen2.5 et l’état véhicule dans de petits réseaux. Un Perceiver fusionne ces informations, puis un décodeur prédit une trajectoire continue dans le repère du véhicule. Un point important du projet est la construction des consignes sans accès aux positions futures. Nous avons exercé la chaîne complète sur nuScenes mini. Le meilleur checkpoint mini, sélectionné sur la validation, atteint 9,56 m d’ADE sur 37 exemples de test. Les erreurs restent importantes, ce qui motive une comparaison à des références cinématiques et un entraînement sur davantage de scènes.

Le CV indique un rôle de membre central. Choisir deux réalisations personnelles à détailler parmi la fusion, la préparation des entrées et l’évaluation, selon le partage effectif du travail. Le dépôt permet de démontrer les choix logiciels de l’équipe. La fiche modèle date l’état du dossier préparé du 11 août 2026 ; cette date de documentation ne suffit pas à dater individuellement chaque expérience.

## Architecture à reconstruire de mémoire

```text
Image CAM_FRONT ─ SigLIP ─ 196 tokens visuels ───────┐
Consigne ─ tokenizer Qwen ─ états cachés du texte ───┤
Pose globale ─ projection ─ token de pose ───────────┼→ mémoire multimodale
État cinématique ─ projection ─ token d’état ────────┘
  → 32 latents Perceiver, largeur 512, 4 blocs de fusion
  → 12 requêtes temporelles, décodeur à 3 couches
  → 12 déplacements 2D → somme cumulative → 12 positions
  → cap et vitesse dérivés, dispersion et contrôles auxiliaires
```

| Entrée ou bloc | Contrat à connaître | Détail distinctif |
|---|---|---|
| Vision | Image RGB 224 × 224, `siglip-base-patch16-224` | 14 × 14 patches, soit 196 vecteurs de dimension 768 |
| Langage | `Qwen2.5-0.5B-Instruct`, jusqu’à 96 tokens | Le code exploite les états cachés de dimension 896. Il n’appelle pas la génération de texte pour produire des coordonnées. |
| Pose et mouvement | Position globale x, y, cap ; vitesse, accélération et vitesse de lacet | La sortie est locale au véhicule courant, même si une entrée contient la pose globale |
| Fusion | Projection des modalités vers 512, 32 latents, 8 têtes, 4 couches | Les latents interrogent la mémoire par attention croisée, puis échangent entre eux |
| Décodage | 12 requêtes avec représentation du temps, 3 couches, 8 têtes | Prédiction parallèle, puis intégration des déplacements |
| Convention | +x vers l’avant, +y vers la gauche, points espacés de 0,5 s | Utile pour vérifier le sens d’un virage et les ordres de grandeur |

**Exemple au tableau.** Le premier déplacement hypothétique vaut 2,0 m vers l’avant et 0,1 m vers la gauche. Le deuxième ajoute 1,8 m vers l’avant et 0,3 m vers la gauche. Au bout d’une seconde, la position cumulée est donc à 3,8 m devant l’origine et 0,4 m à sa gauche. La première vitesse vaut environ 4,0 m/s et le premier cap relatif environ 2,9°. L’addition s’effectue dans le repère ego fixé à l’origine de la prédiction.

**Ce que contraint réellement la tête.** Le pas longitudinal est prédit par sigmoïde avec un maximum configuré à 12 m par intervalle. Le pas latéral est borné par tanh à 35 % de cette amplitude, soit ±4,2 m. Ce biais favorise l’avancement et limite les excursions. Il est mal adapté à la marche arrière ; douze pas bornés peuvent aussi former une trajectoire qui traverse un obstacle. Le cap vient de `atan2(Δy, Δx)` et la vitesse de `‖Δp‖/Δt`. La tête d’incertitude produit un logarithme d’écart type par coordonnée ; accélération et courbure sont des sorties auxiliaires.

## Construire un exemple sans fuite de cible

1. Choisir une keyframe frontale et son horodatage `t`. Associer pose et état disponibles à cet instant. Une vitesse dérivée au moyen d’une position future introduirait déjà une fuite.
2. Définir la consigne. nuScenes ne livre pas une instruction de navigation par image. Le dépôt accepte une source externe indépendante de la cible, ou une approximation fondée sur la pose actuelle et la topologie cartographique. Le mode de repli prend en compte la géométrie en amont de la route. Une géométrie insuffisante ou une direction ambiguë peut conduire à `follow_lane`.
3. Construire séparément les douze positions futures de référence. Recentrer les positions globales sur la translation actuelle, puis appliquer la rotation inverse du véhicule actuel. Les positions futures servent à la supervision ; elles ne doivent jamais décider si la commande textuelle est « gauche » ou « droite ».
4. Traiter les pas absents en fin de scène avec les masques et les règles du prétraitement. Lors du calcul de la FDE, prendre le dernier point effectivement valide.
5. Séparer les scènes entre apprentissage, validation et test. Deux fenêtres successives d’une scène peuvent partager presque tout leur futur. Une séparation aléatoire par image donnerait une estimation trop optimiste.
6. Vérifier quelques trajectoires sur une vue en plan. Si une augmentation retourne l’image horizontalement, il faut aussi inverser les signes latéraux, le lacet et les consignes gauche/droite. Le retournement horizontal est désactivé dans la configuration de base.

**Les cinq commandes** sont tourner à gauche, tourner à droite, aller tout droit, suivre la voie et s’arrêter. Un modèle entraîné à partir de cinq catégories et de gabarits n’a pas démontré une compréhension de consignes composées sur plusieurs carrefours. La carte sert notamment à construire la commande de repli ; elle n’est pas fournie comme image HD au réseau de planification.

## Entraînement, pertes et choix de checkpoint

La configuration mini hérite de la base. **SigLIP est gelé. Les deux derniers blocs de Qwen et sa normalisation finale sont dégelés. LoRA est désactivé dans ce profil.** Les projections, la fusion et les têtes sont entraînées. La fiche modèle indique environ 619 millions de paramètres au total et 62 millions entraînables. La variante séparée `configs/lora.yaml` active des adaptateurs de rang 8, alpha 16, dropout 0,05 sur les projections d’attention de Qwen. Pour attribuer un score à cette variante, il faudrait son journal et sa configuration résolue. Le même raisonnement vaut pour le type exact de précision utilisé lors d’un run avec `precision: auto`.

| Élément de la recette mini | Choix du dépôt | Effet |
|---|---|---|
| Optimisation | AdamW, LR de la politique 2×10⁻⁴ et des encodeurs 10⁻⁵ | Adapter plus lentement les représentations préentraînées |
| Régularisation | Weight decay 0,05 et clipping de norme à 1 | Limiter amplitude des paramètres et gradients extrêmes |
| Calendrier | 200 pas de warm-up puis cosinus, 20 époques | Sur mini, la durée du warm-up représente une fraction importante de la campagne |
| Lot | 4 exemples, accumulation sur 4 pas par défaut | Lot effectif de 16 sur un processus, hors dernier lot incomplet |
| Sélection | Meilleure ADE de validation ; meilleur checkpoint documenté à l’époque 7 | Le checkpoint final sert à reprendre l’entraînement ; le meilleur sert au test |

**Fonction de coût.** Avec l’incertitude activée, le terme principal pénalise par coordonnée l’erreur quadratique pondérée par la variance et le logarithme de l’écart type. Sans tête de dispersion, le code utilise Huber. L’objectif combine ensuite trajectoire (poids 1), point final (0,5), différence seconde (0,1), cap (0,1), vitesse (0,1), contrôles auxiliaires (0,05) et régularisation du log-écart type (0,001). La différence seconde prédite est comparée à celle de la référence. Cela préserve la possibilité d’une vraie manœuvre brusque observée. Pour le cap, `1−cos(Δψ)` traite correctement la périodicité angulaire.

## Résultats et explication d’un score difficile

| Mesure sur le test mini du meilleur checkpoint | Valeur publiée | Interprétation |
|---|---:|---|
| Exemples test | 37 | Peu de données pour généraliser ou départager deux approches proches |
| ADE | 9,5601 m | Écart moyen aux points futurs valides |
| FDE | 20,6046 m | Écart au dernier point valide ; l’erreur grandit sur l’horizon |
| Miss rate | 100 % | Tous les exemples évalués dépassent 2 m d’erreur terminale |
| Conformité à la commande | 3,57 % | Résultat faible sur commandes scorables. `follow_lane` est exclue de cette métrique. |

Le nombre d’exemples de test ne devient pas automatiquement le dénominateur de chaque indicateur. La conformité utilise le point terminal dans le repère ego. Pour gauche/droite, le seuil latéral vaut 1,5 m ; pour « stop », le déplacement terminal doit rester dans un rayon de 2 m. Pour « tout droit », le seuil porte sur la valeur absolue du déplacement latéral. C’est un test géométrique simple, sensible à la courbure et à la longueur du trajet. Une sortie immobilisée peut satisfaire certaines commandes tout en étant une mauvaise trajectoire.

**Comment défendre ce résultat.** Dire exactement ce qui a fonctionné : le pipeline a été entraîné, sauvegardé et évalué, et ses faiblesses sont quantifiées. Ensuite proposer une expérience qui départage les causes. Commencer par la vitesse constante et une trajectoire à courbure constante, puis masquer l’image ou permuter les instructions à état ego fixé. Une absence d’effet après permutation orienterait vers une dépendance excessive à l’état du véhicule. Une forte erreur de toutes les méthodes dès le premier pas inciterait d’abord à vérifier unités et repères.

## Questions de relance

1. **Pourquoi un grand encodeur de langue pour cinq catégories ?** Les poids préentraînés facilitent l’extension à d’autres formulations. Sur ce vocabulaire réduit, un embedding par catégorie est une baseline économique et pourrait suffire. Comparer les deux à budget égal.
2. **Où image et texte se rencontrent-ils ?** Dans la fusion Perceiver. SigLIP et Qwen traitent leurs entrées séparément. Les patches ne sont pas injectés dans le flux de tokens de Qwen.
3. **Pourquoi un Perceiver ?** La taille de la mémoire d’entrée dépend du nombre de patches et de mots. Les 32 latents fournissent au décodeur un contexte de taille fixe. Cette compression peut néanmoins perdre un indice local, par exemple un feu éloigné.
4. **Le modèle est-il autorégressif ?** Le décodeur de trajectoire prédit tous les déplacements en parallèle. Une somme cumulative différentiable produit les positions ; les coordonnées prédites ne sont pas réinjectées une à une dans un générateur de texte.
5. **Quel est le risque de la pose globale ?** Elle peut devenir un identifiant de lieu. Tester un autre secteur ou une autre ville, puis retirer la pose globale en ablation. Le maintien des performances sous translation synthétique est un diagnostic supplémentaire.
6. **Que signifie boucle ouverte ?** Chaque entrée est une observation de l’enregistrement. La prédiction ne déplace pas le véhicule pour générer l’observation suivante. Les réactions des autres usagers et l’accumulation de dérive après action ne sont donc pas testées.
7. **Pourquoi un faible score de conformité ?** Les hypothèses comprennent faibles effectifs, déséquilibre des commandes, bruit du repli cartographique et faible sensibilité au texte. Les distinguer par une matrice par commande et des paires contrefactuelles sur la même image.
8. **Comment éviter un modèle trop confiant ?** Mesurer la couverture empirique des intervalles prédits et la NLL, par horizon et en virage. Une MAE faible ne suffit pas si l’intervalle annoncé manque fréquemment la vérité.
9. **Pourquoi séparer ADE et FDE ?** Une erreur de vitesse ou de cap s’accumule. Deux modèles de même ADE peuvent avoir des comportements terminaux très différents. Tracer les erreurs longitudinale et latérale à chaque demi-seconde.
10. **Comment valider sans recopier la trajectoire qui a produit l’instruction ?** Interdire l’accès aux labels dans le constructeur d’entrée. Vérifier que remplacer les labels laisse consigne, image et état identiques. Préférer une instruction externe lorsqu’elle existe.
11. **Le modèle garantit-il une trajectoire praticable ?** Les bornes des déplacements imposent un domaine de sortie. Une analyse complémentaire doit examiner courbure, accélération, carte, collisions et conditions de mise en boucle fermée.
12. **Quelle amélioration prioriser ?** Établir des références cinématiques, examiner les 37 exemples de test en les regroupant par scène et étudier les erreurs par commande avant de passer à trainval.
13. **Comment distinguer ce projet du sujet π0.5 ?** RoadVLA apprend douze positions 2D conditionnées par la navigation et les évalue en boucle ouverte sur nuScenes. Le projet de stationnement prévoit des commandes de braquage et de vitesse issues de π0.5, une correction par renforcement et une évaluation en boucle fermée. [Fiche stationnement](https://github.com/StiphenLi/pi05-autonomous-parking/blob/main/docs/guide-reproduction-fr.md)

**En chinois.** RoadVLA 是导航指令引导的开环自车轨迹规划原型。SigLIP 编码图像，Qwen 编码指令，Perceiver 将两种特征与自车状态融合，最后并行预测未来六秒的十二个轨迹点。公开记录的 mini 实验使用默认配置，LoRA 是单独的可选配置。测试误差说明流程已打通，但轨迹精度和指令遵循能力仍需改进。

## Où vérifier chaque affirmation

Révision inspectée `1dc72d7`. Les scores viennent de la fiche modèle du projet ; les poids et le dataset ne sont pas distribués avec le clone Git. Les expériences n’ont pas été réexécutées pour cette fiche. [Fiche modèle et résultats](https://github.com/StiphenLi/RoadVLA/blob/1dc72d7c21aa8b4583a5449da879713ea80eebcc/docs/MODEL_CARD.md)

- [Plan d’architecture](https://github.com/StiphenLi/RoadVLA/blob/1dc72d7c21aa8b4583a5449da879713ea80eebcc/docs/ARCHITECTURE.md) · [Fusion](https://github.com/StiphenLi/RoadVLA/blob/1dc72d7c21aa8b4583a5449da879713ea80eebcc/models/fusion.py) · [Tête de trajectoire](https://github.com/StiphenLi/RoadVLA/blob/1dc72d7c21aa8b4583a5449da879713ea80eebcc/models/action_head.py).
- [Construction des commandes](https://github.com/StiphenLi/RoadVLA/blob/1dc72d7c21aa8b4583a5449da879713ea80eebcc/dataset/instructions.py) · [Configurations mini, base et LoRA](https://github.com/StiphenLi/RoadVLA/tree/1dc72d7c21aa8b4583a5449da879713ea80eebcc/configs).
- [Fonction de perte](https://github.com/StiphenLi/RoadVLA/blob/1dc72d7c21aa8b4583a5449da879713ea80eebcc/models/losses.py) · [Définitions des métriques](https://github.com/StiphenLi/RoadVLA/blob/1dc72d7c21aa8b4583a5449da879713ea80eebcc/evaluation/metrics.py).

## Mode opératoire de reproduction

### Recréer l’environnement et matérialiser les données

Le dépôt épingle ici la révision `1dc72d7c21aa8b4583a5449da879713ea80eebcc`. Depuis son dossier racine, utiliser un environnement Python 3.11. Le fichier Conda décrit notamment PyTorch, torchvision, les bibliothèques du projet et une configuration CUDA 12.1. La carte doit disposer d’un pilote compatible. Pour un démarrage hors ligne, remplir d’abord le cache des deux encodeurs et récupérer les données nuScenes autorisées. Les poids fine-tunés et les images des trajets ne sont pas distribués avec le dépôt.

```bash
conda env create -f environment.yml
conda activate roadvla
python scripts/download_models.py
python -m dataset.download_nuscenes_mini --root data/nuscenes
python -m dataset.download_nuscenes_mini --root data/nuscenes --verify-only
python -m dataset.download_nuscenes_maps --root data/nuscenes
python -m dataset.preprocess_nuscenes --config configs/mini.yaml
python -m dataset.inspect_dataset data/processed/nuscenes-mini/train.jsonl --root data/nuscenes --waypoints 12 --strict
python -m dataset.inspect_dataset data/processed/nuscenes-mini/val.jsonl --root data/nuscenes --waypoints 12 --strict
python -m dataset.inspect_dataset data/processed/nuscenes-mini/test.jsonl --root data/nuscenes --waypoints 12 --strict
```

Les téléchargements exigent l’accès aux distributions des éditeurs. Sur une machine déjà équipée des images et des cartes, utiliser le contrôle `--verify-only` avant la préparation. La liste de scènes et les trois manifests font partie des artefacts à conserver. La configuration fixe les fractions train et validation à 0,70 et 0,15. L’unité de partage est la scène. Les pourcentages de *fenêtres* peuvent donc différer de cette répartition.

### Suivre un exemple jusqu’à la perte

| Étape | Ce qu’il faut implémenter ou vérifier | Raison |
|---|---|---|
| Horodatage | Partir d’une keyframe frontale et de la pose correspondante. Associer état et image à l’instant de décision. | Une vitesse calculée avec le point futur peut renseigner l’intention du conducteur avant l’inférence. |
| Cible 2D | Transformer chaque point futur global dans le repère de la pose au temps t. Pour une rotation R et une translation p, utiliser la rotation inverse sur le vecteur qui relie p au point global. | Un décalage constant sur une ligne droite révèle souvent une translation appliquée deux fois. Un virage miroir évoque une erreur de signe latéral. |
| Consigne | Vérifier la provenance, l’identifiant de source et l’heure d’émission. La stratégie de repli cartographique utilise dans la configuration de base un aperçu de 35 m et un rayon de recherche de voie de 5 m. | La géométrie disponible à t donne une indication de route. L’étiquette extraite de la trajectoire future ferait fuiter la cible. |
| Fusion | Projeter les patches visuels, les états de texte, la pose et la cinématique dans l’espace commun. Vérifier le masque des mots de padding avant l’attention croisée. | Des jetons de remplissage utilisés comme contexte peuvent faire dépendre une prédiction de la longueur factice du texte. |
| Décodage | Utiliser 12 requêtes temporelles, produire les déplacements locaux, calculer leur somme cumulative, puis évaluer positions, cap et vitesse. | Une confusion entre déplacement et position crée une dérive rapide et facilement diagnostiquée sur un mouvement rectiligne. |
| Masques | Exclure les points manquants à la fin d’une scène. Le prétraitement accepte par défaut au moins quatre points valides. | Les zéros de remplissage ne sont pas un véhicule revenu à l’origine. |
| Mise à jour | Rétropropager l’erreur sur les modules autorisés, accumuler les gradients, appliquer le clipping, puis effectuer le pas d’optimisation. | Le calendrier compte des mises à jour d’optimiseur. Quatre micro-lots correspondent à une mise à jour dans le réglage de base. |

**Contrôle manuel du repère.** Supposons que le véhicule se trouve en coordonnées globales (10 m, 20 m) et pointe vers le nord, avec un cap de +90° depuis l’est. Un point futur (10 m, 23 m) doit avoir pour coordonnées locales 3 m vers l’avant et 0 m latéralement. Un point (9 m, 23 m) donne 3 m vers l’avant et 1 m vers la gauche. Vérifier ces deux valeurs avant d’interpréter une faible conformité aux virages.

### Entraîner, reprendre et évaluer

```bash
# Vérification d'une époque dans un dossier séparé
python train.py --config configs/mini.yaml --set training.epochs=1 --set data.batch_size=1 --set project.output_dir=outputs/smoke
# Expérience mini de référence
python train.py --config configs/mini.yaml
python evaluate.py --config configs/mini.yaml --checkpoint outputs/mini/checkpoints/best.pt --split test
# Reprise en cas d'interruption de la même expérience
# python train.py --config configs/mini.yaml --resume outputs/mini/checkpoints/last.pt
```

**Contrôles avant la longue exécution.** Ouvrir cinq exemples superposant vérité terrain et prédiction initiale. Vérifier que gradients, pertes et nombre de cibles valides restent finis. Suivre séparément perte de trajectoire, erreur terminale, vitesse et cap. Le warm-up de 200 mises à jour occupe une fraction importante de l’entraînement mini. Une campagne à lots ou accumulation différents change cette fraction. Conserver le YAML résolu et la précision effectivement choisie par `auto`.

**Sélection et résultats.** Le train écrit l’état de reprise et le meilleur checkpoint selon l’ADE de validation. Pour publier une comparaison, conserver `resolved_config.yaml`, historique CSV/JSONL, `metrics.json`, `predictions.jsonl` et les visualisations avec le même checkpoint. Tester le meilleur une fois sur le split réservé. Pour comparer les entrées, lancer d’abord l’inférence sur une vraie image issue du manifest avec son état physique correspondant.

```bash
python infer.py --config configs/mini.yaml --checkpoint outputs/mini/checkpoints/best.pt --image /data/images/front.jpg --text "Tourne à gauche" --ego-speed 5.0 --ego-heading 0.0 --output outputs/inference/gauche.json
```

**Variante LoRA.** `python train.py --config configs/lora.yaml` active LoRA sur Qwen avec rang 8, échelle 16 et dropout 0,05. Le répertoire de projet est `outputs/lora`. Pour l’évaluer, passer la même configuration et un `--output-dir outputs/lora/evaluation` explicite afin d’isoler les résultats de la base. Préserver les mêmes scènes, l’horizon, les règles de validation et les métriques pour une ablation attribuable à la façon d’adapter le langage.

### Quatre expériences pour expliquer une mauvaise FDE

1. **Vitesse constante.** À chaque échéance, prédire `x = v × t` et `y = 0`. Utiliser exactement les positions locales et le masque de validité du modèle. Si ce calcul élémentaire surpasse largement RoadVLA, approfondir l’apprentissage de la cinématique et le repère avant d’augmenter la taille des encodeurs.
2. **Permutation de consignes.** Fixer image, état et pose, puis demander gauche et droite. Comparer les trajectoires et le déplacement latéral final. En l’absence d’un contre-exemple physique effectivement observé, ce test mesure la sensibilité au texte, pas la justesse du trajet contrefactuel.
3. **Garder la mesure par horizon.** Produire un tableau à 0,5, 1, 2, 4 et 6 secondes, avec effectif valide, erreurs longitudinale et latérale et type de consigne. Une faible erreur initiale suivie d’une dérive longitudinale désigne un diagnostic différent d’un mauvais signe dès le premier virage.
4. **Déplacer la frontière de généralisation.** Réserver des scènes ou des secteurs entièrement nouveaux, contrôler la distribution des consignes et retirer la pose globale en ablation. Réentraîner sur trainval pour estimer la performance à plus grande échelle. Les valeurs du mini ne préjugent pas de ce résultat.

**Critère de reproduction.** Une machine reproduit le parcours fonctionnel lorsqu’elle produit trois manifests valides et disjoints par scène, un historique d’apprentissage, un checkpoint rechargeable et un fichier de prédictions que l’on peut rescorrer. Reproduire numériquement 9,5601 m sur 37 exemples exige en plus les mêmes manifests, le checkpoint exact et la même définition de métrique. [Données](https://github.com/StiphenLi/RoadVLA/blob/1dc72d7c21aa8b4583a5449da879713ea80eebcc/docs/DATASET.md) · [Entraînement](https://github.com/StiphenLi/RoadVLA/blob/1dc72d7c21aa8b4583a5449da879713ea80eebcc/docs/TRAINING.md)
