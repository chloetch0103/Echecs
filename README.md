# Échecs multi-agents
[![Tests](https://github.com/chloetch0103/Echecs/actions/workflows/test.yaml/badge.svg)](https://github.com/chloetch0103/Echecs/actions/workflows/test.yaml)

Système d'apprentissage par renforcement multi-agents pour les échecs : chaque pièce est un agent autonome, et toutes coopèrent autour d'une récompense commune. Les agents s'entraînent contre un adversaire aléatoire, puis contre Stockfish, dont la force augmente progressivement.

> **Statut : l'agent bat l'adversaire aléatoire, premiers essais contre Stockfish.** La chaîne complète est en place et testée : environnement de jeu, encodage, réseaux, arbitre, mémoire de rejeu, apprentissage Double DQN, relaxation lagrangienne et orchestration de l'entraînement, avec journal, suivi en temps réel (TensorBoard) et analyse statistique des entraînements. Contre un adversaire aléatoire, l'agent gagne plus souvent qu'il ne perd sur la plupart des graines. Contre Stockfish niveau 0, il perd encore toutes ses parties : un curriculum plus progressif est en préparation.

## Approche

- **Agents** : une pièce = un agent, avec des paramètres partagés par type de pièce (6 réseaux, Roi compris).
- **Coordination** : chaque agent propose ses coups, un arbitre central choisit le meilleur.
- **Apprentissage** : Double DQN avec mémoire de rejeu et réseaux cibles. Chaque réseau estime deux valeurs par coup, le retour attendu ($Q_R$) et le danger attendu ($Q_C$). Le coup suivant $a'$ des cibles est **choisi** avec les réseaux principaux et **évalué** avec les réseaux cibles, recopiés toutes les 2 000 corrections. Perte de Huber sur les deux têtes.
- **Récompense** : résultat de la partie (+1 / 0 / −1), avec un façonnage par potentiel fondé sur l'évaluation de Stockfish (ou sur le bilan matériel).
- **Sécurité du Roi** :
  - relaxation lagrangienne qui limite les échecs subis : chaque échec coûte 0,2, le danger est actualisé par $\gamma$ comme le retour, le budget $d$ et le prix $\lambda$ (plafonné) sont réglés dans la configuration ;
  - contrainte dure ("bouclier") qui écarte tout coup permettant un mat au coup suivant *(prévue)*.
- **Encodage** : la position est vue du côté de l'agent (miroir vertical pour les Noirs), en 21 plans 8×8 : pièces, prise en passant, droits de roque, compteur de demi-coups et trois plans de répétition (position déjà vue 2, 3 et 4 fois). Un 22e plan désigne la pièce qui joue.
- **Fins de partie** : en plus du mat, du pat et du matériel insuffisant, seules les nulles automatiques arrêtent la partie (quintuple répétition, règle des 75 coups). Aucune nulle n'est réclamée à la place des joueurs.

Le détail (formulation, justification du façonnage, contraintes, points ouverts) est dans [`docs/specifications.md`](docs/specifications.md).

## Installation

Prérequis : Python 3.14 et, pour jouer contre Stockfish ou l'utiliser comme évaluateur, [Stockfish](https://stockfishchess.org/download/).

```bash
git clone https://github.com/chloetch0103/Echecs.git
cd Echecs
python -m venv .venv
.venv\Scripts\activate          # Linux / macOS : source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Indiquer ensuite le chemin de l'exécutable Stockfish, soit dans la configuration (`stockfish.chemin`), soit dans la variable d'environnement `STOCKFISH_PATH` :

```bash
setx STOCKFISH_PATH "C:\chemin\vers\stockfish.exe"      # Windows
export STOCKFISH_PATH=/chemin/vers/stockfish            # Linux / macOS
```

## Utilisation

### Entraîner

```bash
python scripts/entrainer.py --config configs/base.yaml
```

La configuration choisit l'adversaire et l'évaluateur. Pour un essai rapide sans Stockfish (adversaire aléatoire, potentiel matériel, petits réseaux) :

```bash
python scripts/entrainer.py --config configs/essai.yaml
```

Chaque entraînement crée son propre dossier dans `runs/` :

```
runs/essai_2026-11-23_11h37/
  config.yaml       # copie de la configuration utilisée
  journal.csv       # une ligne toutes les `journal.frequence` parties (moyennes du bloc)
  parties.csv       # une ligne par partie, sans agrégation
  parties/          # événements TensorBoard, abscisse = numéro de partie
  corrections/      # événements TensorBoard, abscisse = numéro de correction
  checkpoints/      # réseaux et état de l'entraînement, sauvegardés régulièrement
  analyse/          # produit par les scripts d'analyse et de comparaison
```

Le journal suit le résultat moyen z, la répartition victoires / nulles / défaites, le bilan matériel en fin de partie, les raisons de fin de partie, les échecs subis, $\lambda$, $\epsilon$, les erreurs d'apprentissage, le niveau de l'adversaire, la longueur des parties et la durée. Le fichier `parties.csv` garde, pour chaque partie, la couleur jouée, z, la raison de fin, le nombre de coups, le bilan matériel, les échecs subis, $\epsilon$, le niveau de l'adversaire et, pour chaque type de pièce, le nombre de coups joués et le nombre de coups qu'un joueur aléatoire aurait joués.

### Suivre un entraînement en temps réel

```bash
tensorboard --logdir runs
```

puis ouvrir `http://localhost:6006`. Les courbes sont rangées en sections :

- `partie/` : z, bilan matériel, échecs subis, longueur des parties, $\epsilon$, $\lambda$ ;
- `pieces/` : pour chaque type de pièce, le rapport entre les coups qu'il a joués et ceux qu'un joueur aléatoire aurait joués (1 = comme le hasard, au-dessus = favorisé par l'arbitre) ;
- `correction/` : erreurs de $Q_R$ et de $Q_C$ à chaque correction ;
- `Q/` : moyenne du meilleur $Q_R$ et du meilleur $Q_C$ de chaque réseau, toutes les 100 corrections, pour repérer une divergence ou un décalage d'échelle entre réseaux.

Les courbes par partie et par correction sont écrites dans deux sous-dossiers distincts, chacun avec sa propre abscisse.

Pour tracer les mêmes courbes sans TensorBoard, et superposer plusieurs entraînements :

```bash
python scripts/tracer_tensorboard.py runs/essai_A runs/essai_B --tags "partie/(z|bilan_mat)" --lissage 0.9
python scripts/tracer_tensorboard.py runs/essai_A --lister
```

### Analyser un entraînement

```bash
python scripts/analyser.py                                  # le dernier entraînement de runs/
python scripts/analyser.py --dossier runs/essai_2026-11-09_19h30
```

Le script produit dans `<dossier>/analyse/` :

- un **tableau de bord** (`tableau_de_bord.png`) : courbes brutes et lissées de chaque indicateur, et répartition des raisons de fin de partie ;
- un **résumé** (`resume.md`) : déroulement de l'entraînement, statistiques de la **phase d'exploitation** (parties jouées une fois $\epsilon$ au plancher, avec un intervalle de confiance à 95 % par bootstrap pour chaque indicateur), évolution entre la première et la seconde moitié de cette phase, et alertes (divergence des erreurs, $\lambda$ qui grimpe pendant l'exploration, budget de danger dépassé, parties qui tournent en rond…).

Options : `--lissage N` fixe la fenêtre de la moyenne glissante, `--estimer N` estime la durée d'un entraînement de N parties à partir de la vitesse observée.

### Comparer deux entraînements

```bash
python scripts/comparer.py runs/essai_avec_apprentissage runs/essai_temoin
```

Le premier dossier est l'essai, le second le témoin. Pour chaque indicateur de la phase d'exploitation (bilan matériel, victoires, nulles, défaites, z, échecs subis, longueur des parties), le script donne la différence essai − témoin, son intervalle de confiance à 95 % par bootstrap, et indique si elle est significative (intervalle qui exclut 0). Le tableau est écrit dans `<essai>/analyse/comparaison_<témoin>.md`. L'option `--graine` fixe la graine du bootstrap.

Pour que la comparaison isole un seul effet, les deux entraînements doivent avoir la même configuration (graine, nombre de parties, décroissance de $\epsilon$, début de l'apprentissage), à l'exception du réglage étudié.

## Tests

```bash
python -m pytest tests/
```

Les tests n'ont pas besoin de Stockfish : l'adversaire, l'évaluation et parfois les réseaux sont remplacés par des versions scriptées, ce qui rend chaque résultat prévisible (mat, pat, promotion, répétitions, façonnage, échec subi, choix de l'arbitre, calcul des cibles, intervalles de confiance). Pour Double DQN, des réseaux factices volontairement en désaccord vérifient que le coup est choisi par les réseaux principaux et évalué par les réseaux cibles, et la version par lots est comparée à un calcul naïf, pièce par pièce, sur de vraies parties. Les cibles de l'étape d'apprentissage sont vérifiées exactement, en remplaçant la fonction de perte par un « espion » qui enregistre ce qu'elle reçoit.

## Performances

Le profilage (`cProfile`) d'un essai de 20 parties contre un adversaire aléatoire a montré que 90 % du temps partait dans l'étape d'apprentissage : chaque correction faisait environ 500 appels aux réseaux, un par transition pour les prédictions et un par pièce de la position suivante pour les cibles.

Regrouper ces appels par type de pièce (un passage par réseau pour tout le lot) et construire les entrées sans boucle Python (indexation avancée de NumPy) a donné, sur le même essai :

| | Avant         | Après    | Gain |
|---|---------------|----------|---|
| Durée totale | 445 s         | 57 s     | × 7,8 |
| Étape d'apprentissage | 403 s         | 25,6 s   | × 16 |
| Calcul des cibles | 302 s         | 8,5 s    | × 35 |
| Appels aux réseaux par correction | $\approx$ 500 | $\le$ 12 | |

Un test vérifie que la version par lots donne exactement les mêmes cibles que l'ancien calcul, transition par transition.

## Résultats

Sauf mention contraire, chaque comparaison oppose deux entraînements de même configuration (même graine) qui ne diffèrent que par le réglage étudié. Les statistiques portent sur la phase d'exploitation ($\epsilon$ au plancher) et les intervalles sont à 95 %, par bootstrap. Ils mesurent le hasard d'une partie à l'autre : un résultat n'est considéré comme acquis que s'il se retrouve sur plusieurs graines.

### 1. Premières versions (DQN simple, adversaire aléatoire, 300 parties)

**Apprentissage contre agent non entraîné** (témoin : mêmes réseaux, jamais corrigés) :

- Sur 3 graines, l'entraînement améliore le résultat moyen z de $+0,09$ à $+0,11$ (intervalle excluant 0 dans les trois cas), surtout en réduisant les défaites : l'agent apprend à moins perdre, pas encore à gagner (3,5 à 4 % de victoires).
- L'effet sur le bilan matériel en fin de partie est significatif sur 2 graines sur 3 : $+2,2$ et $+2,3$ points.

**Relaxation lagrangienne contre agent sans contrainte** (budget de 13 échecs par partie, une graine) : le lagrangien réduit les échecs subis de $1,7$ par partie (IC : $[-3,1 ; -0,2]$), avec une tendance non significative à jouer moins bien.

### 2. Divergence des valeurs Q et Double DQN

Sur des entraînements plus longs (jusqu'à 2 500 parties), l'agent ne progressait plus. La journalisation des valeurs Q a montré une divergence de $Q_R$ et de $Q_C$ pour tous les réseaux : $Q_R$ montait jusqu'à 20–50, alors que le vrai retour est borné à environ $\pm 2$ (z vaut $\pm 1$ et le façonnage par potentiel se télescope).

![Divergence des valeurs de $Q_R$](docs/divergence_qr.png)

La cause probable est le **biais du maximum** : la cible prend le maximum de $Q(s', a')$ sur tous les coups de toutes les pièces, soit 30 à 40 estimations bruitées, ce qui les surestime systématiquement, et cette surestimation se recopie de cible en cible. Le décalage entre réseaux faussait aussi l'arbitre : une fois $\epsilon$ au plancher, le Roi jouait environ 2,5 fois plus souvent qu'un joueur aléatoire, et les soldats environ 3 fois moins.

**Correction** : Double DQN (le coup $a'$ est choisi par les réseaux principaux et évalué par les réseaux cibles), avec la perte de Huber et un danger actualisé par $\gamma$. Les valeurs Q restent depuis dans la plage attendue, et tous les indicateurs s'améliorent (évaluateur Stockfish, adversaire aléatoire, une graine, ≈ 500 parties d'exploitation par condition) :

| Indicateur | Avant | Avec Double DQN | Différence [IC 95 %] |
|---|---|---|---|
| Bilan matériel (points) | −7,42 | −0,13 | +7,29 [+6,16 ; +8,45] |
| Victoires | 1,0 % | 6,0 % | +5,0 pts [+2,8 ; +7,4] |
| Défaites | 23,8 % | 9,8 % | −14,0 pts [−18,4 ; −9,4] |
| Résultat moyen z | −0,228 | −0,038 | +0,190 [+0,136 ; +0,244] |
| Échecs subis par partie | 17,35 | 11,33 | −6,03 [−7,05 ; −5,03] |
| Longueur des parties (coups) | 264,0 | 219,3 | −44,7 [−56,5 ; −32,8] |

Les essais séparés de la perte de Huber et du danger actualisé n'ont pas montré d'effet mesurable : l'essentiel de l'amélioration revient à Double DQN.

![Correction de la divergence des valeurs de Q](docs/correction_divergence.png)

### 3. Fréquence de recopie du réseau cible

Recopier le réseau cible toutes les 2 000 corrections au lieu de 1 000 rend les cibles plus stables. Sur 3 graines (évaluateur Stockfish, adversaire aléatoire, lagrangien actif) :

- le bilan matériel augmente significativement d'environ 3 points sur chaque graine *(valeurs exactes à compléter)* ;
- les victoires augmentent significativement ;
- les échecs subis et la longueur des parties baissent significativement ;
- l'effet sur les défaites, les nulles et z dépend des graines.

C'est aussi la première configuration où le bilan matériel **continue de progresser** au fil de l'entraînement, au lieu de plafonner après quelques centaines de parties.

### 4. Budget de danger

Avec l'apprentissage stabilisé, l'agent descend de lui-même vers environ 8 échecs par partie (danger ≈ 1,65 avec un coût de 0,2 par échec). L'étude du budget $d$ donne :

- **$d$ ≤ 1,65** (1,5, 1,6, 1,65) : la contrainte n'est pas tenue. $\lambda$ monte jusqu'à son plafond (1 puis 3) sans faire baisser les échecs, et le jeu se dégrade.
- **$d$ entre 1,7 et 2** : la contrainte est tenue mais presque inactive ; entre 1,7 et 2, aucune différence significative sauf une hausse isolée des défaites (+1,6 pt).
- **$d$ = 2** (≈ 10 échecs par partie) est retenu : il ne coûte rien sur la plupart des graines et sert de garde-fou sur les graines difficiles (sur l'une d'elles, $d$ = 1,9 n'était pas tenable).

**Lagrangien ($d$ = 2) contre agent sans contrainte**, sur 2 graines : l'effet est modeste mais toujours en faveur du lagrangien. Sur une graine, le bilan matériel est meilleur de 0,69 point ; sur l'autre, le danger est plus bas de 0,08 (≈ 0,4 échec par partie) ; aucun autre écart n'est significatif. Une fois l'apprentissage stabilisé, l'agent devient prudent de lui-même, et le lagrangien sert surtout de garde-fou. Son coût en calcul est négligeable.

### 5. Premiers essais contre Stockfish (niveau 0)

Contre Stockfish niveau 0, l'agent perd toutes ses parties (z = −1), en une vingtaine de coups au début, puis en 12 à 14. Il apprend pourtant grâce au façonnage par potentiel, qui le récompense coup par coup : sur 7 000 parties, le bilan matériel passe d'environ −16 à environ −4, soit d'environ −0,7 à −0,3 point perdu par coup. Le raccourcissement des parties montre cependant que l'agent ne tient pas plus longtemps : l'écart de niveau reste trop grand pour que le résultat de la partie soit informatif.

## Contenu du dépôt

```
configs/          # fichiers de configuration (base.yaml, essai.yaml)
docs/             # spécification, figures du README
scripts/          # entrainer.py, analyser.py, comparer.py, tracer_tensorboard.py
src/echecs_ma/
  agents/         # réseaux de neurones, arbitre
  entrainement/   # boucle de jeu, mémoire de rejeu, apprentissage (Double DQN), réglages (ε, λ, curriculum)
  env/            # environnement de jeu, adversaires et évaluateurs, valeurs des pièces, encodage
  utils/          # analyse des journaux, statistiques et comparaison d'entraînements
tests/            # tests unitaires
runs/             # entraînements (non versionné)
pyproject.toml    # métadonnées et dépendances du projet
```

## Avancement

- [x] Environnement : coups légaux par agent, récompense façonnée, coût de danger, fins de partie.
- [x] Valeurs des pièces et potentiel matériel de repli.
- [x] Encodage des données pour les réseaux de neurones, dont les répétitions de position.
- [x] Agents et arbitre.
- [x] Mémoire de rejeu.
- [x] Boucle de jeu et étape d'apprentissage DQN, puis Double DQN.
- [x] Orchestration de l'entraînement : exploration $\epsilon$, relaxation lagrangienne, curriculum, journal, sauvegardes.
- [x] Analyse des entraînements : tableau de bord, intervalles de confiance, comparaison de deux entraînements, suivi TensorBoard.
- [x] Calibrage de la relaxation lagrangienne (coût par échec, budget $d$, plafond de $\lambda$).
- [x] Entraînements longs et sur plusieurs graines.
- [ ] Entraînement contre Stockfish : curriculum progressif (coups aléatoires de Stockfish dont la probabilité diminue).
- [ ] Reprise d'un entraînement depuis un checkpoint.
- [ ] Bouclier anti-mat.

## Limites et pistes

- **Adversaire trop fort** : contre Stockfish niveau 0, toutes les parties sont perdues, donc z n'apporte plus d'information. Piste : faire jouer à Stockfish un coup au hasard avec une probabilité qui diminue quand z dépasse un seuil, avant de monter son niveau.
- **Calibrage entre réseaux** : l'arbitre compare des valeurs venant de six réseaux différents. Double DQN a fortement réduit le déséquilibre, mais le Roi reste joué environ 1,5 fois plus souvent qu'un joueur aléatoire. Piste : un réseau partagé entre types de pièces, avec le type en entrée.
- **Interférence entre $Q_R$ et $Q_C$** : les deux têtes partagent les mêmes couches cachées. Avec un coût de 1 par échec, $Q_C$ (environ 5) dominait les gradients et $Q_R$ dérivait ; un coût de 0,2 remet les deux valeurs à la même échelle. Piste : deux troncs séparés.
- **Variabilité d'une graine à l'autre** : les intervalles de confiance mesurent le hasard d'une partie à l'autre, pas celui d'un entraînement à l'autre ; certaines graines restent nettement moins bonnes que les autres. Même à graine égale, deux entraînements ne sont pas identiques (calculs PyTorch non déterministes sur processeur).
- **Lissage des courbes** : un lissage très fort (0,999 dans TensorBoard) donne l'illusion d'une lente dégradation sur des milliers de parties. Les conclusions s'appuient sur les intervalles de confiance du résumé, pas sur l'allure des courbes.
- **Réclamation automatique des nulles** : quand l'environnement réclamait la triple répétition, la majorité des parties finissaient par répétition, y compris quand l'agent menait au matériel. Seules les nulles automatiques sont désormais appliquées.

## Références

- A. Y. Ng, D. Harada, S. Russell (1999). *Policy invariance under reward transformations: Theory and application to reward shaping.* ICML.
- E. Altman (1999). *Constrained Markov Decision Processes.* Chapman & Hall/CRC.
- V. Mnih et al. (2015). *Human-level control through deep reinforcement learning.* Nature.
- H. van Hasselt, A. Guez, D. Silver (2016). *Deep Reinforcement Learning with Double Q-learning.* AAAI.
- [python-chess](https://python-chess.readthedocs.io/) · [Stockfish](https://stockfishchess.org/)