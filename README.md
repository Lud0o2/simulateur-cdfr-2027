# Simulateur CDFR 2027

Le simulateur compare des stratégies de match et entraîne un réseau de neurones sur la table officielle, sans adversaire. Le réseau choisit les prises, les dépôts et le retour à la salle du trône.

## Feuille de route

| Étape | Statut |
| --- | --- |
| [1. Terrain et déplacement manuel](#1-terrain-et-déplacement-manuel) | Validée |
| [2. Piles de pierres et prise par le grand côté](#2-piles-de-pierres-et-prise-par-le-grand-côté) | Validée |
| [3. Score des piles dans les remparts](#3-score-des-piles-dans-les-remparts) | Validée |
| [4. Match automatique et replay](#4-match-automatique-et-replay) | Validée |
| [5. Actions indépendantes, stratégie multi-piles et entraînement](#5-actions-indépendantes-stratégie-multi-piles-et-entraînement) | **Validée** |
| [6. Plusieurs dépôts par zone](#6-plusieurs-dépôts-par-zone) | **À valider** |
| [7. Construction des murs et des portes](#7-construction-des-murs-et-des-portes) | Prévue |
| [8. Duels contre des robots holonomes et différentiels](#8-duels-contre-des-robots-holonomes-et-différentiels) | Prévue |
| [9. Entraînement et comparaison des stratégies](#9-entraînement-et-comparaison-des-stratégies) | Prévue |
| [10. Passage au robot réel](#10-passage-au-robot-réel) | Prévue |

## Commandes principales

Depuis la racine du dépôt, installe les dépendances Python. Pour le pilotage manuel et les replays, prépare aussi [l’image du tapis](#source-du-tapis).

```powershell
python -m pip install -r requirements.txt
```

**Utiliser l’application unifiée**

```powershell
python -B -m src.app match
python -B -m src.app replay
python -B -m src.app ui
```

Choisis un profil de composition avec `--profil`, par exemple `configs/reseau.toml` pour jouer avec le réseau sauvegardé.

```powershell
python -B -m src.app match --profil configs/reseau.toml
```

Les commandes historiques `python -B -m src.match`, `python -B -m src.reseau` et `python -B -m src.interface` restent disponibles.

**Jouer un match de référence, puis ouvrir son replay**

```powershell
python -B -m src.match
python -B -m src.match replay
```

Indique un numéro après `replay` pour ouvrir un essai précis.

**Amorcer la tête principale sur des situations simples**

```powershell
python -B -m src.reseau amorce
```

Le tirage produit 4 000 situations étiquetées, dont la moitié pour l’apprentissage et le quart pour la mesure. `--examples`, `--seed`, `--passes` et `--max-passes` règlent le budget ; `--resume` repart des poids du fichier choisi.

**Reprendre les poids sauvegardés et jouer 100 matchs d’entraînement**

```powershell
python -B -m src.reseau train --resume --matches 100
```

Pour entraîner un nouveau réseau dans un fichier distinct, choisis un nom de fichier encore libre avec `python -B -m src.reseau --model reseau-nouveau.npz train`.

**Imposer un pas d’apprentissage fixe pour comparer deux réglages**

```powershell
python -B -m src.reseau train --resume --matches 24 --seed 8 --learning-rate 0.001
```

**Comparer le réseau sauvegardé à la stratégie de référence**

```powershell
python -B -m src.reseau compare
```

**Entraîner en continu**

```powershell
python -B -m src.reseau train --endless
```

**Neuroévolution NEAT et tableau de bord**

```powershell
python -B -m src.neat
python -B -m src.neat train --generations 10
python -B -m src.neat replay
python -B -m src.neat verify
```

La commande unifiée accepte aussi `python -B -m src.app neat`.

## Lancer le simulateur

Utilise Python 3.12 avec Tkinter. Une fois [les dépendances installées](#commandes-principales) et [le tapis préparé](#source-du-tapis), lance le pilotage manuel.

```powershell
python -B -m src.interface
```

Le pilotage manuel et les replays s’ouvrent en plein écran. Le tapis garde ses proportions et s’agrandit dans l’espace disponible entre les informations et les commandes. Appuie sur **Échap** pour revenir en mode fenêtré ou sur **F11** pour basculer entre les deux modes.

- Clique sur le tapis pour fixer la destination du centre du robot. Les flèches permettent un déplacement de 100 mm.
- Le robot avance en ligne droite vers la destination. La flèche sur le châssis indique l’avant. « Trajet bloqué » s’affiche quand le déplacement s’arrête à un obstacle.
- Appuie sur **Q** pour tourner à gauche ou sur **D** pour tourner à droite, par pas de **15°**, à l’arrêt ou en roulant. Le robot garde sa destination et vérifie l’encombrement pendant la rotation, piles tenues comprises. En pivotant sur place, il peut écarter une pile libre. « Rotation bloquée » s’affiche si le pivot sur place est bloqué ou si le robot atteint sa destination sans pouvoir finir de tourner.
- En gardant Q, D ou une flèche enfoncée, la commande se répète après **120 ms**, puis toutes les **60 ms**.
- Appuie sur la touche associée à la ventouse ou clique sur son repère numéroté, puis avance vers la pile pour la saisir. Le repère est **gris** quand la ventouse est coupée et **orange** quand elle est active, même si elle tient une pile. Répète la commande pour couper la ventouse et lâcher la pile.
- **Reset match** remet le robot dans la salle du trône jaune, replace les piles, coupe les ventouses et remet le temps à zéro.
- **Score jaune** affiche les points de construction selon la position actuelle des piles libres, qu’elles aient été poussées ou déposées.

Le châssis provisoire défini dans `RobotRobotronik.toml` est un triangle équilatéral de 380 mm équipé de quatre ventouses. Le moteur utilise le triangle comme contour de collision du châssis et ajoute l’encombrement des piles tenues. Le simulateur accélère et freine à 1 m/s² en translation, avec une vitesse maximale de 1 m/s et une vitesse de rotation de 360°/s. Les coordonnées de la table vont de gauche à droite et de haut en bas, en millimètres depuis le coin supérieur gauche du tapis.

La table contient dix piles de trois pierres aux emplacements officiels. Chaque pile est un corps rigide de 320 × 110 mm vu du dessus. Une poussée centrée la fait glisser. Une poussée décentrée peut aussi la faire pivoter, selon le point de contact. Les piles se repoussent et ralentissent sous l’effet du frottement. Le robot s’arrête si la poussée se retrouve bloquée par une bordure ou un obstacle fixe. Les dessins des remparts, tours, douves et ponts sont imprimés sur le tapis. [Règlement Eurobot 2027, § D.4 et G.1](https://www.eurobot.org/wp-content/uploads/2026/10/Eurobot2027_Rules_FR.pdf)

Une ventouse active prend les trois pierres d’un coup si elle arrive à **5 mm** d’un grand côté et que les faces sont alignées à **20°** près. La prise peut être décentrée et ne redresse pas la pile. La pile reste solidaire du châssis : son encombrement compte dans les collisions.

La physique tourne à pas fixe avec Pymunk. Les coefficients de frottement, l’accélération et l’effort de pivot sont provisoires en attendant des mesures sur la table.

## Jouer un match automatique

```powershell
python -B -m src.match
python -B -m src.match replay
```

La première commande joue la stratégie de référence sans ouvrir de fenêtre, avec un maximum de 100 secondes simulées. `replay` lit le dernier essai ou le numéro indiqué.

Pour une prise automatique, la ventouse s’aligne à **25 mm** d’un grand côté. Le robot avance ensuite en ligne droite sur **50 mm maximum**, saisit la pile à portée de la ventouse et poursuit tant que le châssis et les piles tenues ont la place. En multi-piles, le robot peut orienter le châssis en roulant si le trajet laisse assez de place pour la rotation.

Après une dépose automatique, le robot se dégage de **50 mm** dans la direction opposée à la ventouse qui vient de lâcher la pile. Ce recul est limité par les obstacles, les autres piles et le temps restant.

En match automatique, le robot tente de rentrer dans la salle du trône dès la fin de ses actions de construction, au plus tard à 90 s. Il vise une entrée complète et peut se rabattre sur une entrée partielle si ses constructions ou son chargement gênent le passage. Le simulateur termine le match et calcule le bonus à la fin de la tentative de retour. Pour un robot à l’arrêt, le bonus vaut **5 points** si le châssis est partiellement dans la salle ou **10 points** s’il y est entièrement. [Règlement Eurobot 2027, § E.3 et plan G.1](https://www.eurobot.org/wp-content/uploads/2026/10/Eurobot2027_Rules_FR.pdf)

Un bip bref signale la fin d’un match automatique, d’une comparaison ou d’un entraînement, après sauvegarde du replay. Pendant un entraînement, il sonne une fois en fin de session.

Le replay affiche les poses enregistrées, la cible du robot, l’action en cours, le temps écoulé, l’heure de fin et le score jaune. Clique ou fais glisser le curseur de la barre en bas pour avancer ou reculer. Le bouton à côté met en pause, reprend la lecture ou relance le replay depuis le début une fois arrivé à la fin.

## Neuroévolution NEAT et tableau de bord

`python -B -m src.neat` ouvre le tableau de bord et entraîne une population de génomes acycliques dans des processus séparés. À gauche, le panneau affiche la génération, le temps écoulé, le nombre de simulations et leur débit, le record, les courbes de score et de temps des 30 dernières générations et le schéma du champion. À droite, les logs défilent. **Pause** suspend les évaluations, **Arrêter et sauvegarder** termine celles qui sont lancées et écrit le champion.

Le replay du meilleur réseau occupe le centre de la fenêtre. Il tourne en boucle à ×1 par défaut, charge le nouveau record au prochain départ et propose **Recommencer**, une case **Boucle** et un sélecteur de vitesse. L’affichage saute l’attente finale si le terrain et le score sont identiques au buzzer, et le tracé sur le tapis montre les dernières positions parcourues. **Agrandir** ouvre le réseau complet dans une fenêtre séparée.

| Action | Commande |
| --- | --- |
| Entraîner et regarder le meilleur réseau en boucle | `python -B -m src.neat` |
| Entraîner 10 générations sans fenêtre | `python -B -m src.neat train --generations 10` |
| Rejouer le dernier champion sauvegardé | `python -B -m src.neat replay` |
| Resimuler le génome sauvegardé et vérifier toutes les images du match | `python -B -m src.neat verify` |

La population par défaut est de 200 individus. `--population` la règle, `--generations 0` entraîne sans limite et `--generations 5` fixe un budget. `--seed` fixe la graine, tirée au hasard sinon. `--sigma` règle l’amplitude des mutations de poids et de biais ; `--add-node` et `--add-link` les probabilités de mutation de structure. Après trois générations sans record, l’amplitude augmente jusqu’à trois fois sa valeur initiale et revient à sa valeur initiale quand un record est amélioré. `--directory` relit une session précise et `--from-genome` initialise une nouvelle population autour d’un champion.

Chaque session écrit son champion et son replay dans `neat/<session>/champion.json`, et les résultats de chaque génération dans `generations.jsonl`. Le réseau classe les prises, les déposes et le retour à partir de 20 observations : pose et charge du robot, temps et stock restants, score courant, durée estimée, gain du dépôt et pose visée. Le planificateur vérifie ensuite les trajets. La fitness compare `(points maximum, −temps du premier maximum)` sur un match complet de 100 s ; un nouveau record est resimulé séparément pour produire le replay et vérifier son score et son horodatage.

## Modifier le robot

Édite [`RobotRobotronik.toml`](RobotRobotronik.toml), puis relance le simulateur. Le fichier fournit la géométrie au moteur et à l’interface.

- `contour_mm` contient les sommets du châssis, mesurés depuis son centre de rotation. Suis l’ordre du périmètre dans l’un ou l’autre sens. Le contour doit être convexe, sans sommets alignés, et tenir sur le tapis à la position de départ.
- Chaque bloc `[[ventouses]]` définit une ventouse. `position_mm` donne sa position dans le même repère que le contour. `angle_deg` indique vers où elle pointe. L’axe X positif et l’angle 0° pointent vers l’avant. L’axe Y positif et l’angle 90° pointent vers le bas du tapis lorsque le robot est à son cap initial.
- `construction` indique ce que la ventouse peut construire : `mur`, `tour` ou `porte`. Une ventouse `tour` peut aussi construire des murs ; une ventouse `porte` peut aussi construire des tours et des murs. La valeur par défaut est `mur`.
- `planificateur` choisit l’algorithme de pathfinding associé (`astar` par défaut). Le bloc `[mouvement]` décrit la base, les vitesses, les accélérations et la masse.
- Ajoute, déplace ou supprime des blocs pour changer l’équipement. Leur ordre donne les numéros. Les touches **1 à 9** pilotent les neuf premières ventouses et **0** pilote la dixième. Toutes sont cliquables. Par défaut, **1** et **4** sont à l’avant, à 100 mm de part et d’autre du milieu de la face. **2** et **3** sont sur les côtés, chacune sur une face.

## Architecture

Le code est découpé en paquets interchangeables : `domaine`, `terrains`, `robots`, `regles`, `physique`, `planification`, `actions`, `strategies`, `deroulement`, `replay`, `infra`, `reseaux`, `selection`, `recompenses`, `evaluation`, `composition`, `cli` et `ui`. Les anciens modules `simulateur.py`, `match.py`, `reseau.py` et `interface.py` restent des façades de compatibilité.

- `src/physique/moteur.py` contient le moteur Pymunk, utilisable sans fenêtre.
- `src/planification/` contient les algorithmes de trajet ; `src/actions/` les prises, déposes et le retour.
- `src/strategies/` et `src/deroulement/` jouent les matchs ; `src/replay/` les enregistre et les relit.
- `src/reseaux/`, `src/selection/` et `src/recompenses/` contiennent le réseau, les sélecteurs et les récompenses.
- `src/neat.py` entraîne les génomes NEAT ; `src/interface_neat.py` fournit son tableau de bord.
- `src/composition/` et `src/app.py` assemblent le tout depuis un profil.
- `src/ui/` contient l’interface Tkinter, le pilotage manuel, la lecture des replays et les options du tableau de bord.
- `test/` contient les tests historiques et les tests de modularisation.
- `docs/` décrit l’architecture, la structure et le domaine pour les développeurs et les assistants LLM. Le plan de modularisation est dans [`docs/plan-modularisation.md`](docs/plan-modularisation.md).

## Vérifier

```powershell
python -B -m unittest discover -s test -v
```

Les tests avancent le même moteur qu’utilise la fenêtre. Ils vérifient le déplacement, les collisions, les poussées, la prise et le relâchement, le score des piles libres et la réinitialisation.

## Détail des étapes

### 1. Terrain et déplacement manuel

**Validée.**

- Afficher le tapis officiel à l’échelle de la table de 3 000 × 2 000 mm. Piloter le robot holonome de 380 mm de côté au clic et régler son cap avec Q et D. Le centre rejoint la cible en ligne droite en gardant le cap choisi.
- Calculer le premier contact sur tout le trajet, avec l’emprise du triangle. Le moteur peut avancer directement en temps simulé pour jouer sans fenêtre.
- **Validation.** Atteindre une cible dégagée, s’arrêter à une bordure et vérifier qu’un coin du triangle peut toucher un obstacle alors que son centre passe à côté.

### 2. Piles de pierres et prise par le grand côté

**Validée.**

- Placer les piles selon le plan officiel, gérer leur poussée et rétablir leur position au reset. La position et l’orientation sont connues dans le simulateur, comme elles le seront grâce au mât sur la table réelle.
- Approcher une pile par l’un de ses deux grands côtés avec la ventouse correspondante activée. La prise est instantanée pour cet essai. Sa durée sera calibrée sur le robot réel. En transport, la pile est fixe par rapport au châssis et son encombrement compte dans les collisions.
- **Essai manuel.** Sans tourner, place le robot à **Y ≈ 500 mm**, active la ventouse **1** et avance vers la pile centrale. Fais pivoter le robot avec la pile, vérifie que le repère reste orange, puis appuie de nouveau sur **1** pour la lâcher. **Reset match** doit replacer toutes les piles et remettre les repères au gris.

### 3. Score des piles dans les remparts

**Validée.** Le score jaune suit la position actuelle des piles libres. Une pile poussée dans un rempart peut marquer des points et les perd en ressortant. Une pile tenue vaut zéro tant que le robot la tient.

- Une pile libre rapporte **3 points** si sa projection touche un rempart jaune, même partiellement. Chaque zone rectangulaire peut donner un **bonus de 5 points** pour un mur. Une pile ne compte qu’une fois, même si elle touche plusieurs zones. [Règlement de jeu Eurobot 2027, § D.4, E.1, F et G.1](https://www.eurobot.org/wp-content/uploads/2026/10/Eurobot2027_Rules_FR.pdf)
- **Essai manuel.** À partir du départ, avance à **X ≈ 250, Y ≈ 500 mm** sans tourner. Active la ventouse **1** et avance vers la pile centrale. Avec la pile tenue, rejoins **X ≈ 650, Y ≈ 1 000 mm**. Une fois à l’arrêt, relâche la pile et vérifie les **8 points**. Reprends-la pour vérifier le retour à **0**. Une pile relâchée qui touche seulement un cercle de tour rapporte **3 points**.

### 4. Match automatique et replay

**Validée.**

- Après chaque dépôt, comparer les prochaines prises et les positions de dépôt qui rapportent des points. Choisir le meilleur gain estimé par seconde en comptant le pivot, les trajets et le dégagement. Le robot garde le même cap pendant le transport. Il essaie des trajets directs ou avec un point intermédiaire.
- Jouer au plus 100 secondes simulées avec la physique du mode manuel. Le fichier de chaque essai conserve le score, la durée et les poses affichées par le replay.
- **Validation.** Lancer deux fois le même scénario, comparer les poses, le score et la durée finale, puis ouvrir chaque essai par son numéro. Le chronométrage affiché permet de mesurer la cadence sans fenêtre.

Le 14 novembre 2026, l’essai 1 a terminé à **43 points** avec le robot du dépôt, pour **5,12 s** de calcul sans fenêtre. Deux simulations ont produit les mêmes poses enregistrées, et la lecture Tkinter a été vérifiée. Les prises sont centrées et les détours se limitent à un point de passage par trajet.

### 5. Actions indépendantes, stratégie multi-piles et entraînement

**Validée le 14 novembre 2026.** Les poids utilisés lors de la validation ont donné **50 points en 19,96 s simulées**, dont **10 points au retour**, avec le Robotronik à quatre ventouses sur la table officielle sans adversaire.

#### Prise et dépôt

Les deux actions sont disponibles dans `src.match`. Elles utilisent le même moteur que le pilotage manuel et se lancent quand le robot est à l’arrêt. L’indice de pile commence à zéro, la numérotation des ventouses à un. Pour une pose, `x` et `y` donnent le centre de la pile en millimètres et `angle` son orientation sur la table en radians.

```python
from math import pi
from src.match import place_pile, take_pile
from src.simulateur import Simulation

sim = Simulation(blocks=((1445, 440, 1555, 760), (1445, 1040, 1555, 1360)))
assert take_pile(sim, pile=0, cup=1)
assert take_pile(sim, pile=1, cup=4)
assert place_pile(sim, cup=4, x=850, y=1200, angle=pi / 2)
```

Chaque action renvoie `True` si elle réussit. Les trajets vérifient l’encombrement avec le chargement complet. Un dépôt de pile doit toucher un rempart et son centre doit être hors des cercles de tour. Si la pose est refusée ou si aucune route n’est trouvée, l’action renvoie `False` avant de déplacer le robot. Si la physique interrompt un trajet en cours, le robot s’arrête et garde les piles qu’il tient. A* relie les points visibles, y compris des points proches des coins des piles et obstacles. Le robot suit directement les segments retenus, avec une marge de 5 mm autour des obstacles. Un segment qui rejoint ou quitte une pose serrée utilise le contour réel pour permettre la prise ou la dépose. Le planificateur vérifie l’espace balayé pendant la rotation en roulant et essaie aussi des pivots à l’arrêt. Après une dépose, le robot recule jusqu’à 50 mm si la place le permet. [Règlement Eurobot 2027, § D.4 et E.1](https://www.eurobot.org/wp-content/uploads/2026/10/Eurobot2027_Rules_FR.pdf)

La prise automatique utilise un seul décalage par ventouse. Une ventouse seule saisit le milieu du grand côté. Si deux ventouses partagent une face, chaque pile est décalée vers l’extérieur pour laisser 10 mm entre deux piles de même taille. Avec le robot actuel et des piles de 320 mm, cela décale chaque pile de 65 mm.

La stratégie multi-piles propose d’abord les prises aux trajets les plus courts en temps, rotation comprise. Sans réseau, entre des prises à 50 ms de la plus rapide, elle privilégie celle qui demande le plus petit changement de cap. Si une prise échoue en cours de déplacement, elle recalcule les autres prises depuis la nouvelle pose.

Elle classe les dépôts par gain immédiat, durée estimée et dégagement du passage central. Le robot peut aborder chaque dépôt dans les deux sens. Les cercles sont réservés aux futures actions de tour. Des piles peuvent rester en charge si les remparts deviennent inaccessibles. [Règlement Eurobot 2027, § D.4 et plan G.1](https://www.eurobot.org/wp-content/uploads/2026/10/Eurobot2027_Rules_FR.pdf)

#### Entraînement et validation

Le réseau est un perceptron à trois têtes, alimenté par une seule observation de **104 valeurs** et sans liste de candidats : `104 → 16 → 8 → 3` pour le choix de l’action, `104 → 16 → 8 → 14` pour la prise et `104 → 16 → 8 → 12` pour le dépôt, soit **5 673 paramètres** au total. Une pile est en carrière si elle est libre et si son centre se trouve dans un stock officiel.

Les indices 0 à 78 décrivent l’état du match : pose du robot, temps restant, score, ventouses occupées, puis sept valeurs par pile (pose, dans un stock, tenue, dans une zone) et deux bilans. Les indices 79 à 88 donnent la distance du robot à chaque pile divisée par la diagonale de la table (environ 3 606 mm). Les indices 89 à 103 décrivent les cinq remparts : occupé ou libre, distance du robot au centre divisée par la diagonale, et part de la zone non couverte par les piles. Cette part est calculée par découpage géométrique exact : les piles ne se recouvrant pas, la somme des intersections avec la zone est l’aire couverte.

La tête principale compare `take`, `drop` et `goHome` ; la valeur la plus haute gagne. `goHome` termine la construction et lance le retour dans la salle du trône. La tête de prise note les dix piles et les quatre ventouses ; les paires sont essayées de la meilleure à la moins bonne jusqu’à un trajet réalisable. La tête de dépôt note les cinq remparts, les quatre ventouses qui tiennent une pile et trois offsets : x et y divisés par 360 mm, angle divisé par 360°. La pose visée reprend le centre du rempart décalé dans son repère, et n’est acceptée que si la pile touche le rempart demandé ; sinon la décision suivante est essayée. Les actions impossibles sont masquées avant la comparaison : aucune pile prenable, aucune ventouse libre, aucune pile tenue. [Règlement Eurobot 2027, § E.1 et plan G.1](https://www.eurobot.org/wp-content/uploads/2026/10/Eurobot2027_Rules_FR.pdf)

Avant les matchs, `amorce` apprend les trois règles de base sur des situations construites, sans masque : ventouse libre et pile hors zone de construction donnent `take`, chargement complet — ou chargement partiel sans pile prenable — donne `drop`, robot vide et toutes les piles en zone donnent `goHome`. Les situations couvrent aussi les chargements partiels, les piles restées en stock et un ordre de piles mélangé, pour que la position dans le vecteur n’aide jamais la réponse. L’apprentissage s’arrête quand la justesse atteint 100 % sur un tirage distinct, ce qui évite de s’arrêter sur une mémorisation. Sur 4 000 situations, l’amorçage prend une vingtaine de secondes et répond correctement à tous les états rencontrés dans un match réel ; les têtes de prise et de dépôt restent aléatoires tant qu’elles n’ont pas été entraînées par match.

L’entraînement alterne exploration et décisions du réseau. Chaque match démarre avec les dix piles centrées sur leurs zones de stockage, aux emplacements du plan G.1. La graine fait varier les décisions explorées. Pour chaque décision, le réseau apprend les points marqués d’ici la fin du match, retour compris, et n’applique la cible qu’à l’action jouée : les autres sorties gardent un gradient nul. Les offsets appris sont ceux effectivement appliqués. Les points tardifs ont le même poids que les points immédiats. Finir plus vite ajoute au plus l’équivalent d’un demi-point aux cibles d’apprentissage.

`train --resume` repart des poids de `reseau.npz`. Lors des matchs guidés en reprise, le réseau explore une autre décision dans 30 % des cas, parmi les quatre suivantes du classement.

L’apprentissage utilise Adam. Le pas part de **0,002** pour un réseau neuf et diminue de moitié tous les **200** matchs joués, jusqu’à un plancher de **0,0002** : le pas ne dépend donc plus du drapeau `--resume` mais du nombre de matchs déjà enregistrés. Une mise à jour parcourt **8 époques** des exemples du candidat, par lots de 64 lignes au plus, avec un plafond de **64 pas** : un lot de six lignes reçoit ainsi huit pas au lieu de soixante-quatre, ce qui évite de le mémoriser. `--learning-rate` impose un pas fixe, utile pour comparer deux réglages avec la même graine. Les moments d’Adam sont enregistrés dans `reseau.npz` ; un ancien fichier sans ces tableaux repart de moments nuls.

Un match d’entraînement sur huit choisit ses décisions au hasard parmi toutes celles que les masques autorisent. Pour chaque ouverture, définie par les deux premières piles prises, l’entraînement conserve les décisions et les récompenses du meilleur match qui a marqué des points de construction. Les candidats réutilisent aussi des exemples tirés de cette mémoire. En fin d’entraînement à durée fixe, `reseau.npz` conserve cette mémoire et le nombre de matchs joués, même quand le meilleur réseau reste le même. Avec `--resume`, les tirages et la fréquence des matchs aléatoires tiennent compte des sessions précédentes.

Les poses de dépôt ne sont plus explorées par mutation : les offsets sont des sorties du réseau de dépôt, apprises comme le reste. `reseau.npz` contient les trois réseaux avec leurs moments d’Adam, le compteur de matchs et la mémoire des ouvertures ; un fichier au schéma précédent est ignoré au démarrage et signalé, sauf avec `--resume` où il lève une erreur explicite.

L’entraînement choisit automatiquement le nombre de processus selon les cœurs logiques disponibles et la taille des lots. Les matchs d’une génération partent du meilleur réseau validé jusque-là. Un candidat privilégie la meilleure trajectoire explorée du lot et les autres apprennent sur l’historique des matchs. Les candidats jouent chacun un match de validation sans exploration sur la table officielle, en parallèle. Le score prime, puis le temps simulé le plus court à score égal. À égalité complète, le meilleur réseau déjà validé garde sa place. Le gagnant sert de point de départ à la génération suivante.

En fin de session, `train` affiche le meilleur résultat autonome et sauvegarde son replay. Si le modèle déjà sur disque obtient un meilleur résultat, ses poids sont conservés. Ouvre le replay de la session avec `python -B -m src.match replay` ou son numéro.

#### Entraînement en boucle

Le mode `--endless` démarre avec des poids aléatoires. Avec `--resume`, seule la première série repart du fichier de poids. Quand le nombre de matchs sans améliorer le record autonome de la série atteint `PROGRESS_WINDOW`, le programme change de graine et recrée un réseau avec des poids aléatoires, une mémoire vide et les poses de dépôt par défaut. `python -B -m src.reseau train --help` indique le seuil actuel.

`reseau.npz` est mis à jour à chaque amélioration du meilleur réseau sauvegardé. À chaque génération, le programme affiche le numéro de série et de génération, les matchs du réseau, le record sauvegardé avec son temps, le meilleur candidat du lot, le temps écoulé depuis la dernière augmentation du record et la stagnation par rapport à `PROGRESS_WINDOW`. Chaque nouvelle série affiche aussi sa graine et le mode de départ, reprise du modèle ou réseau aléatoire. Chaque série sauvegarde son meilleur replay autonome à sa fin et lors d’un `Ctrl+C`, au format `essai-0042-53pts-42.19s.json` ; la série interrompue est incluse. Le programme affiche alors le meilleur résultat toutes séries confondues, avec le numéro de sa série et de son replay.

Le 14 novembre 2026, un essai de **24 matchs d’entraînement** avec la graine 8 a pris **17,9 s** sur 8 processus, dont **11,9 s** pour les matchs d’entraînement. La validation finale a joué 6 matchs, contre 75 avec la validation après chaque mise à jour. Les poids d’origine ont été conservés lors de cet essai.

Le 14 novembre 2026, la réutilisation des poses et des zones de score a ramené le temps médian pour **24 simulations à poids fixes** de **22,76 s à 17,09 s** sur 8 processus déjà lancés. Les deux versions ont produit les mêmes replays et les mêmes données d’entraînement. Cette mesure exclut la mise à jour des poids et la validation finale.

Le 15 novembre 2026, sur les **212 exemples** mémorisés dans `reseau.npz`, une génération de 26 pas a fait passer la perte de **1,63 à 1,05** avec Adam et un pas de 0,002, contre **1,02** avec l’ancien gradient simple et 64 pas à 0,01. Un pas de 0,005 atteint 0,90 mais déplace 25 % de la norme de la première couche par génération. Un pas de 0,02 fait remonter la perte à 0,97, et 0,1 effondrait l’ancien gradient simple sur une sortie constante. Les 10 générations successives restent finies et font baisser la perte jusqu’à 0,38.

Sans `--seed`, l’entraînement utilise la graine `7`. Passe `--seed` avec un autre entier pour changer la suite des tirages. La graine utilisée figure dans le replay.

Le 14 novembre 2026, une reprise de 24 matchs avec mutations et validations sur huit processus a pris **19,91 s au lieu de 37,02 s**, à poids de départ et graines identiques. Les replays sauvegardés et le modèle final étaient identiques dans cet essai.

`compare` recharge les poids, joue le réseau sans exploration et la référence de l’étape 4 sur la même table officielle, affiche leurs scores et leurs durées, puis garde le replay du réseau. L’option `--model` avant la sous-commande choisit le fichier de poids.

### 6. Plusieurs dépôts par zone

**À valider.**

- Chaque rempart propose quatre emplacements standard. Le centre, les deux décalages latéraux de 120 mm et un décalage diagonal de 200 mm (−120 mm dans la longueur et −160 mm dans la largeur) sont échantillonnés de −90° à +80° par pas de 10°. Pour chaque rempart, le réseau peut aussi choisir la pose sauvegardée par l’entraînement, y compris hors grille.
- Le simulateur écarte les emplacements occupés ou hors rempart avant de chercher un trajet, puis vérifie l’approche avec tout le chargement. Le robot peut continuer à prendre des piles lorsque chaque rempart contient déjà une pile.
- Une pile supplémentaire dans le même rempart ajoute **3 points**. Le bonus de **5 points** du rempart est compté une seule fois.

Le 14 novembre 2026, trois matchs avec les poids de reprise (un autonome, puis deux avec exploration, graines 7 et 11) ont pris **43,2 s de temps processeur au lieu de 61,5 s**. La recherche réutilise les vérifications de rotation pour une même pose et les mêmes obstacles, et écarte plus tôt les détours trop longs. Les trois replays et leurs historiques de décisions sont identiques avant et après.

Le 14 novembre 2026, la stratégie multi-piles a marqué **62 points en 55,08 s** avec les nouveaux points de passage et la marge de 5 mm. Elle a déposé neuf piles et est rentrée entièrement dans la salle du trône. Le replay 64 avait donné le même score en 56,90 s. Sur la prise de la pile 4, le trajet est passé de 3,18 m à 0,98 m entre les deux essais.

Le 15 novembre 2026, la réutilisation des contours tournés, le filtrage des remparts éloignés et la préparation des entrées communes ont ramené de **8,42 s à 6,52 s** le total des temps processeur médians sur trois scénarios (autonome et exploration avec les graines 7 et 19). Les replays et les décisions concordaient à poids et grille identiques. Avec la grille réduite de **630 à 360 poses standard**, le réseau de cet essai a marqué **59 points en 51,72 s simulées** sur la table officielle, contre **59 points en 51,15 s** avec sept positions par rempart.

### 7. Construction des murs et des portes

**Prévue après l’étape 6.**

- Ajouter les actions de construction des murs et des portes à partir des placements disponibles. Vérifier les conditions de construction et les points associés selon le règlement.

### 8. Duels contre des robots holonomes et différentiels

- Faire circuler les deux robots sur la même table et la même horloge. L’holonome peut se déplacer latéralement. Le différentiel doit suivre une trajectoire compatible avec ses roues et s’aligner pour la prise.
- Comparer les bases à stratégie et gabarit identiques, puis faire varier les formes, les vitesses et les stratégies adverses. Déclencher un nouveau choix quand une pile est prise ou qu’un passage devient bloqué.
- **Validation.** Rejouer une course vers la même pile contre chaque type de base. Si l’adversaire arrive le premier, vérifier que notre robot peut changer de cible.

### 9. Entraînement et comparaison des stratégies

- Entraîner contre plusieurs adversaires programmés, puis contre d’anciennes versions du réseau. Varier les ouvertures, les vitesses et les départs.
- Ajouter les autres actions de jeu retenues par l’équipe pour refléter son programme de match.
- **Validation.** Comparer le score moyen, les mauvais résultats et le taux de victoire sur des scénarios réservés à l’évaluation.

### 10. Passage au robot réel

- Alimenter la stratégie avec les positions et orientations remontées par le mât. Faire exécuter les actions choisies par le robot.
- Mesurer sur table les durées de roulage, d’alignement, de prise et de dépose. Utiliser ces mesures pour calibrer le simulateur et réévaluer les stratégies.
- **Validation.** Enchaîner une prise et une dépose sur la table réelle, puis vérifier la réaction à un passage bloqué et l’arrêt à la fin du match.

## Source du tapis

L’image du tapis se prépare localement pour le pilotage manuel et la lecture des replays. Télécharge l’archive officielle et extrais `table_FINALE_1.0.pdf` à la racine du projet. Les dimensions et les bordures suivent le règlement de jeu, § D.2 et G.1. [Archive du tapis Eurobot 2027](https://www.eurobot.org/wp-content/uploads/2026/10/playmat.zip) · [Règlement de jeu](https://www.eurobot.org/wp-content/uploads/2026/10/Eurobot2027_Rules_FR.pdf)

Utilise Poppler pour générer `assets/tapis_2027.png` après extraction du PDF.

```powershell
New-Item -ItemType Directory -Force assets | Out-Null
pdftoppm -singlefile -scale-to-x 900 -scale-to-y 600 -png table_FINALE_1.0.pdf assets/tapis_2027
```
