# Synthèse orale — Projet 1 (Filtre de Bayes) et Projet 2 (Imitation learning)

Cours : INFO8006 *Introduction to AI* (Louppe). Projet 1 ↔ cours 6 (raisonnement probabiliste dans le temps). Projet 2 ↔ cours 7 (réseaux de neurones, apprentissage supervisé).

---

# PARTIE 1 — Filtre de Bayes (projet 1)

## 1.1 Le problème

Pacman a un pistolet qui rend les fantômes comestibles mais **invisibles**. Il ne dispose que d'un capteur qui renvoie une **distance de Manhattan bruitée** à chaque fantôme :

```
e = ManhattanDistance(Pacman, Fantôme) + z − n·p      avec z ~ Binomiale(n=4, p=0.5)
```

Il doit (1) **estimer où sont les fantômes** (belief state), (2) **les manger vite** en n'utilisant que sa position et ce belief.

## 1.2 Théorie from scratch

**Pourquoi un modèle probabiliste ?** L'état réel (position du fantôme) est *caché* ; on n'observe que des mesures bruitées. Une seule mesure ne suffit pas : on **accumule** l'information au cours du temps.

**Modèle de Markov caché (HMM)** :
- `X_t` : variable cachée = position du fantôme au temps t.
- `e_t` : observation = distance bruitée.
- **Hypothèse de Markov** : `P(X_t | X_{0:t-1}) = P(X_t | X_{t-1})` (le futur ne dépend que du présent).
- **Hypothèse du capteur** : `P(e_t | X_{0:t}, e_{1:t-1}) = P(e_t | X_t)` (l'observation ne dépend que de l'état courant).
- Deux modèles à connaître : **transition** `P(X_t | X_{t-1})` et **capteur** `P(e_t | X_t)`.

**Belief state** : `b_t(x) = P(X_t = x | e_{1:t})` — distribution sur les cases du labyrinthe (une matrice W×H qui somme à 1).

**Filtrage (Bayes filter)** : on met à jour récursivement en 2 étapes :

1. **Prédiction** (on fait avancer le fantôme d'un pas) :
   `P(X_t | e_{1:t-1}) = Σ_{x_{t-1}} P(X_t | x_{t-1}) · b_{t-1}(x_{t-1})`
2. **Correction** (on pondère par la vraisemblance de l'observation, règle de Bayes) :
   `b_t(x_t) ∝ P(e_t | x_t) · P(x_t | e_{1:t-1})`, puis **normalisation** (on divise par la somme = `P(e_t | e_{1:t-1})`).

Formulation matricielle (celle du code) : `b_t = normalize( O_t ⊙ (Tᵀ b_{t-1}) )` où `T[i,j,k,l] = P(X_t=(k,l) | X_{t-1}=(i,j))` et `O_t[x] = P(e_t | X_t = x)`.

Intuition à dire à l'oral : *la prédiction étale/déplace la masse de probabilité (incertitude qui augmente), la correction la concentre là où la mesure est cohérente (incertitude qui diminue).*

## 1.3 Implémentation — `project1/bayesfilter.py`

### `transition_matrix(walls, position)`
Le fantôme (`ghostAgents.py`, `AfraidGhost`) choisit parmi ses déplacements légaux (sans STOP) avec un poids :
- `2^fear` si le déplacement **ne le rapproche pas** de Pacman (distance de Manhattan successeur ≥ distance courante),
- `1` sinon ; puis on **normalise**.

`fear` : `fearless = 0` (poids 1 partout → marche aléatoire uniforme), `afraid = 1` (poids 2), `terrified = 3` (poids 8). D'où `GHOST_FEAR = {'afraid': 1.0, 'fearless': 0.0, 'terrified': 3.0}`.

Code : pour chaque case non-mur (i,j), on liste les voisins non-mur (`_neighbors`), on met `favored` ou `1.0`, puis `T[i,j] /= T[i,j].sum()`. Cas limite : fantôme sans action légale → il reste en place (`T[i,j,i,j] = 1`).
Point clé : **T dépend de la position de Pacman** → le modèle de transition est *non stationnaire* (recalculé à chaque pas).

### `observation_matrix(walls, evidence, position)`
Pour chaque case `(i,j)` : distance vraie `d = Manhattan((i,j), Pacman)`. Comme `e = d + z − 2`, on a `z = e − d + 2`. Si `z ∈ {0,…,4}`, `P(e | X=(i,j)) = C(4,z)·0.5^4` (loi binomiale : 1/16, 4/16, 6/16, 4/16, 1/16), sinon **0** (observation impossible depuis cette case). Les murs restent à 0.

### `update(walls, belief, evidence, position)`
```python
predicted = np.tensordot(belief, T, axes=2)   # Σ_{i,j} b(i,j)·T[i,j,k,l]  → prédiction
posterior = O_t * predicted                   # correction
return posterior / posterior.sum()            # normalisation (fallback = predicted si somme nulle)
```
Le fallback évite une division par 0 si l'évidence est incompatible avec le belief (ne devrait pas arriver avec un modèle exact, c'est une garde de robustesse).

`get_action` (fourni) : pour chaque fantôme non mangé, appelle `update` ; un fantôme mangé a un belief nul.

### Agent Pacman (`PacmanAgent._get_action`)
Stratégie **gloutonne sur la distance espérée** :
1. **Précalcul** (une fois par labyrinthe) : BFS depuis chaque case → matrice 4D des **distances de labyrinthe** (pas Manhattan : les murs comptent !).
2. Pour chaque mouvement légal `m` et chaque fantôme vivant, calcul de la **distance espérée** `Σ_x belief(x)·dist(m, x)`.
3. Pacman choisit le mouvement qui minimise la distance espérée vers le fantôme **le plus proche** (min sur les fantômes).

Choix à justifier : utiliser l'espérance sur tout le belief (pas juste le mode/argmax) est plus robuste quand le belief est étalé ; le BFS précalculé rend chaque décision peu coûteuse.
Limites honnêtes : pas d'anticipation (horizon 1), l'espérance peut pointer vers une case "moyenne" entre deux hypothèses ; les cases inaccessibles ont distance 0 dans la matrice (sans conséquence ici, les labyrinthes sont connexes).

Évaluation du projet : correction de `transition_matrix`, `observation_matrix`, `update` (testés séparément), score de l'agent (≥ 900 pour 3 fantômes = pleine note), style PEP-8.

---

# PARTIE 2 — Imitation learning avec réseaux de neurones (projet 2)

## 2.1 Le problème

Un **expert** joue bien à Pacman. On a un dataset `pacman_dataset.pkl` de paires **(GameState, action de l'expert)**. Objectif : apprendre un réseau qui, vu un état, **prédit l'action de l'expert**, puis faire jouer Pacman avec ce réseau. Évaluation : *leaderboard* = précision des actions prédites sur `pacman_test.pkl` (états de labyrinthes jamais vus) via `submission.csv`.

## 2.2 Théorie from scratch

**Imitation learning (behavioral cloning)** : on ramène un problème de décision séquentielle à de l'**apprentissage supervisé** : entrée = état, étiquette = action de l'expert. C'est une **classification à 4 classes** (N, S, E, W).
- Avantage : simple, pas besoin de simulateur ni de fonction de récompense.
- Limite : *décalage de distribution* (covariate shift) — dès que l'agent fait une petite erreur, il arrive dans des états que l'expert n'a pas montrés et les erreurs s'accumulent. Le score de jeu ≠ la précision de prédiction.

**Réseau de neurones** : composition de couches `h = σ(Wx + b)`. Non-linéarité (ReLU `max(0,x)`) → approximateur universel. Entraînement par **descente de gradient** : on minimise une perte via la **rétropropagation** (règle de la chaîne).

**Classification** : le réseau sort 4 **logits** ; **softmax** les transforme en probabilités `p_k = e^{z_k}/Σ e^{z_j}` ; la perte est l'**entropie croisée** `−log p_{y}` (maximum de vraisemblance). `nn.CrossEntropyLoss` applique le softmax lui-même → on lui donne les logits bruts.

**Réseau convolutif (CNN)** — pourquoi ici ? L'état est une *image* (grille). Un filtre convolutif 3×3 partage ses poids sur toute la grille : (a) **peu de paramètres**, (b) **équivariance par translation** (un fantôme à gauche d'un mur se traite pareil où qu'il soit), (c) il capture des motifs **locaux** (couloir, carrefour, fantôme proche). Le **max-pooling** réduit la résolution et agrège l'info → champ réceptif plus grand. Une MLP sur pixels aplatis n'aurait aucun de ces biais.

**Généralisation** : le but est de bien prédire sur des états *non vus*. Risque de **surapprentissage** (mémoriser le train). Parades : jeu de **validation** séparé, **augmentation de données**, **ensembles**, régularisation implicite (AdamW, peu d'époques).

**Optimiseur** : AdamW = Adam (taux d'apprentissage adaptatif par paramètre via moments du gradient) + *weight decay* découplé.

## 2.3 Implémentation

### Représentation de l'état — `data.py` (`state_to_tensor`)
Au lieu de donner des coordonnées brutes, on construit une **vue égocentrique** : une image centrée sur Pacman, de taille **39×19** (= 2×20−1 par 2×10−1). Tous les labyrinthes font 20×10, donc cette fenêtre contient *toujours* le labyrinthe entier quelle que soit la position de Pacman ; hors labyrinthe = mur.

**7 canaux** binaires : murs, nourriture, fantômes, + 4 canaux de **direction de déplacement** des fantômes (N/S/E/W). Seule l'information *observable* est utilisée (pas d'info cachée de l'expert). Les directions permettent de savoir où un fantôme va (info temporelle que la position seule ne donne pas).
Intérêt de l'égocentrique : le réseau apprend des règles *relatives à Pacman* ("fantôme à 2 cases à l'est → ne pas y aller"), indépendantes de la position absolue → meilleure généralisation sur de nouveaux labyrinthes.

Dataset : stocké en `uint8` (valeurs 0/1 → 4× moins de mémoire), converti en float à la volée. Chaque état reçoit aussi un **id de labyrinthe** (hash des murs) pour la validation.

### Architecture — `architecture.py`
`ConvNet` : `[Conv3×3(7→32) → ReLU → Conv3×3(32→32) → ReLU → MaxPool2]` → `[Conv(32→64) → ReLU → Conv(64→64) → ReLU → MaxPool2]` → `Flatten (64×9×4 = 2304)` → `Linear(2304→256) → ReLU → Linear(256→4)`.
Dimensions : 39×19 → pool → 19×9 → pool → 9×4.

**Masque de coups légaux** : les logits des directions menant dans un mur sont forcés à `−1e4` (probabilité ≈ 0). Conséquence : l'argmax est **toujours un coup légal** et le réseau n'a pas à apprendre les murs adjacents.

**Ensemble (`PacmanNetwork`)** : **5 CNN** entraînés depuis des initialisations différentes. Prédiction = **moyenne des probabilités** (softmax) de chaque CNN, appliqué à la vue *et* à son **miroir gauche-droite**. Moyenner réduit la **variance** des modèles individuels (accuracy validation : 88.9 % → 92.2 %).

**Miroir** : retourner l'axe x, échanger les canaux "ghost heading E/W" (5↔6) et les actions E↔W (indices 2↔3). Le jeu est symétrique gauche-droite, donc l'action miroir est correcte → *augmentation de données gratuite* à l'entraînement et *test-time augmentation* à la prédiction.

### Entraînement — `train.py`
- Perte : entropie croisée ; optimiseur AdamW (lr 1e-3), batch 128, 15 époques, graine fixée (reproductible).
- **Augmentation** : la moitié de chaque batch est miroitée aléatoirement (avec les étiquettes miroitées).
- **Validation par labyrinthe** : 15 % des *labyrinthes* sont mis de côté (jamais vus à l'entraînement) — pas 15 % d'états au hasard. Pourquoi ? États d'une même partie très corrélés → un split aléatoire fuirait et surestimerait la précision ; or le test est sur de nouveaux labyrinthes, donc on imite cette situation.
- Procédure : (1) entraîner sur 85 % des labyrinthes → mesurer la précision de validation ; (2) **recette identique** sur *toutes* les données → modèle final sauvegardé dans `pacman_model.pth`.

### Agent — `pacmanagent.py` / `run.py`
`get_action` : convertit l'état en tenseur, passe dans le modèle (sans gradient), prend l'`argmax` → action. Le masque garantit la légalité.
`write_submission.py` : prédit les actions de tous les états de `pacman_test.pkl`, dans l'ordre, → `submission.csv`.

---

# PARTIE 3 — Questions probables à l'oral

**Projet 1**
- *Pourquoi un filtre de Bayes et pas juste "aller vers la distance mesurée" ?* La mesure est bruitée (écart ±2) et ne donne qu'une distance, pas une position ; le filtre fusionne les mesures dans le temps et le modèle de mouvement du fantôme.
- *Pourquoi normaliser ?* La correction donne une quantité proportionnelle ; la normalisation (division par `P(e_t|e_{1:t-1})`) restaure une distribution.
- *Qu'est-ce qui change selon `fear` ?* Seule la matrice de transition (biais de fuite). Plus `fear` grand → fantôme plus prévisible → belief plus concentré en avant de lui.
- *Pourquoi T dépend de Pacman ?* Le fantôme réagit à la position de Pacman.
- *Que faire si plusieurs fantômes ?* Un filtre indépendant par fantôme (hypothèse d'indépendance), Pacman vise le plus proche.
- *Complexité ?* `T` est (W·H)² ; `tensordot` coûte O((W·H)²) par fantôme et par pas — acceptable pour 20×10.
- *Améliorations ?* Planification avec horizon (expectimax sur le belief), viser le mode, exploiter le fait que la distance vraie est connue à ±2.

**Projet 2**
- *Pourquoi un CNN et pas une MLP ?* Données image/grille, biais d'invariance locale et partage de poids, moins de paramètres.
- *Pourquoi une vue égocentrique ?* Généralisation sur des labyrinthes jamais vus et invariance à la position absolue.
- *Pourquoi valider par labyrinthe ?* Éviter la fuite de données entre états corrélés ; reproduit les conditions du test.
- *Pourquoi l'ensemble marche ?* Réduit la variance (erreurs partiellement indépendantes entre modèles) ; coût : 5× plus d'inférence/entraînement.
- *Pourquoi l'accuracy ne suffit pas pour juger l'agent ?* Covariate shift : une erreur mène à des états hors distribution ; le score de jeu ≠ le score leaderboard.
- *Surapprentissage ?* Contrôlé par validation sur labyrinthes non vus, augmentation miroir, ensemble, 15 époques seulement.
- *Pourquoi softmax + entropie croisée ?* Classification multi-classe, interprétation maximum de vraisemblance, gradients bien conditionnés.
- *Pourquoi le masque −1e4 ?* Rend les coups illégaux de probabilité ≈ 0 après softmax tout en gardant le calcul différentiable ; inutile d'apprendre les murs voisins.
- *Limites ?* On ne fait que copier l'expert (jamais mieux que lui), pas de mémoire (état seul, d'où les canaux de direction des fantômes), dépend de la taille fixe 20×10.

---

# Fil rouge pour présenter (≈ 10 min)

1. Contexte : Pacman, deux projets, deux paradigmes (raisonnement sous incertitude vs apprentissage).
2. P1 : HMM → équations (prédiction/correction) → matrices T et O → agent glouton sur distances de labyrinthe → limites.
3. P2 : imitation = classification → représentation égocentrique → CNN + masque → ensemble + miroir → validation par labyrinthe → limites (covariate shift).
4. Comparaison : P1 = modèle explicite du monde (génératif, interprétable, besoin de connaître la dynamique) ; P2 = modèle appris des données (pas de modèle, mais besoin d'un expert et de beaucoup de données).
