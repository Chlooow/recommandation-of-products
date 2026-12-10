# Partie 2 : descripteurs visuels (documentation technique)

État au 10/12/2026. Ce document est une base technique pour le rapport (rédigé par l'étudiante) :
il ne contient que des résultats réellement calculés, signalés comme tels, et distingue les
hypothèses des observations. Les analyses « voisins » (grilles) et « t-SNE » sont codées mais
n'ont pas encore été exécutées : aucun résultat n'est donné pour elles.

## 1. Objectif

Comparer des descripteurs d'images de produits capillaires pour un système de recommandation
content-based (pas de données d'usage). Question : un descripteur place-t-il plus près deux
produits de même catégorie que deux produits de catégories différentes ?

## 2. Données et protocole

| Élément | Valeur |
|---|---|
| Table de travail | `hair_products_final.csv` : 2642 lignes, 2599 images uniques |
| Unité | une offre commerciale ; plusieurs lignes peuvent partager une image |
| Variantes | regroupées par `group_id` (même marque + nom ET même image) |
| Split | groupé et stratifié 70/15/15 : 1819 / 390 / 390 images (train / val / test) |
| Étiquette proxy | `category_2` (14 classes « entraînables ») |
| Exclusions | `Unclassified` ; classes de moins de 30 groupes (`MIN_CLASS_SIZE`) |
| Population d'évaluation | validation : 374 images entraînables |
| Test | jamais ouvert à ce stade |

Précaution contre la fuite : le split est fait avant tout apprentissage ; les groupes de variantes
ne sont jamais séparés ; le centrage utilise la moyenne du **train** uniquement ; les paires de
même groupe sont exclues des mesures.

## 3. Les 9 descripteurs

| Nom | Famille | Dim. | Remarque |
|---|---|---|---|
| `hsv` | classique (couleur) | 192 | histogramme HSV |
| `lbp` | classique (texture) | 160 | |
| `gabor` | classique (texture) | 24 | non centré à l'extraction |
| `hog` | classique (forme) | 1764 | |
| `resnet50` | pré-entraîné gelé | 2048 | poids ImageNet `IMAGENET1K_V1` |
| `efficientnet_b0` | pré-entraîné gelé | 1280 | poids ImageNet V1 |
| `clip` | pré-entraîné gelé | 512 | `openai/clip-vit-base-patch32`, révision **non épinglée** (à faire) |
| `scratch` | entraîné sur nos étiquettes | 128 | petit CNN, meilleur epoch retenu sur la validation |
| `resnet50_ft` | entraîné sur nos étiquettes | 2048 | ResNet50, seul `layer4` dégelé + tête, meilleur epoch sur la validation |

Tous les embeddings sont mis en cache (même ordre d'URL, empreinte SHA-1 de la liste d'URL
vérifiée au chargement). Une sonde linéaire (régression logistique, classes équilibrées, C choisi
sur la validation, grille jusqu'à 10000) a servi de baseline sur ResNet50 gelé.

Les deux descripteurs entraînés ont vu les étiquettes du train, et la validation a servi à
choisir leur meilleur epoch : leurs scores sont **légèrement optimistes** et ne se comparent pas
directement aux sept autres.

## 4. Méthodes d'évaluation

**AUC de séparation.** Probabilité qu'une paire de même classe soit plus similaire (cosinus)
qu'une paire de classes différentes. 0,5 = hasard, 1 = séparation parfaite. Indépendante de
l'échelle des similarités, donc comparable entre descripteurs. Limites : dominée par les grandes
classes ; intervalle de confiance par bootstrap sur les images (200 tirages), pas sur les paires.

**Distances intra/inter-classe.** Distance cosinus moyenne (1 − similarité). Descriptive
seulement : l'échelle dépend du descripteur (ResNet50 et CLIP sont compressés, HSV et scratch
sont étalés), donc on ne compare pas ces valeurs d'un descripteur à l'autre.

**Variantes `raw` et `centered`.** Le centrage soustrait la moyenne du train puis renormalise : il
modifie les classements de similarités, pas seulement leur échelle.

**Précision@5.** Chaque image de validation est une requête ; part de ses 5 plus proches voisins
(validation, hors variantes du même produit) de même classe. Comparée au hasard (0,091) ; gain =
précision / hasard. Bootstrap sur les requêtes.

**AUC par classe.** Paires internes de la classe contre paires avec les autres classes ; à lire
avec l'effectif (`support`).

## 5. Résultats calculés (validation, 374 images ; 6355 paires intra, 63384 inter)

### AUC et précision@5, variante centrée

| Descripteur | AUC [IC 95 %] | Précision@5 [IC 95 %] | Gain vs hasard |
|---|---|---|---|
| resnet50_ft (entraîné) | 0,749 [0,718 ; 0,781] | 0,395 [0,360 ; 0,428] | 4,3 |
| scratch (entraîné) | 0,628 [0,598 ; 0,661] | 0,211 [0,187 ; 0,235] | 2,3 |
| clip | 0,609 [0,585 ; 0,634] | 0,239 [0,216 ; 0,262] | 2,6 |
| hog | 0,594 [0,567 ; 0,629] | 0,214 [0,193 ; 0,239] | 2,4 |
| resnet50 | 0,577 [0,558 ; 0,599] | 0,222 [0,199 ; 0,244] | 2,4 |
| efficientnet_b0 | 0,575 [0,555 ; 0,598] | 0,218 [0,196 ; 0,240] | 2,4 |
| lbp | 0,559 [0,536 ; 0,588] | 0,168 [0,147 ; 0,189] | 1,8 |
| hsv | 0,521 [0,505 ; 0,541] | 0,136 [0,119 ; 0,154] | 1,5 |
| gabor | 0,520 [0,506 ; 0,538] | 0,151 [0,134 ; 0,169] | 1,7 |

Variante brute (AUC) : resnet50_ft 0,745 ; scratch 0,610 ; hog 0,583 ; lbp 0,557 ; resnet50 0,548 ;
efficientnet_b0 0,542 ; clip 0,540 ; gabor 0,531 ; hsv 0,519. Le centrage améliore surtout les
modèles profonds (CLIP : 0,540 → 0,609) ; il change peu HSV, LBP et Gabor. En précision@5 brute :
resnet50_ft 0,387 ; hog 0,220 ; efficientnet_b0, resnet50, clip, scratch 0,217-0,218 ; lbp 0,163 ;
gabor 0,160 ; hsv 0,132.

### AUC par classe, variante centrée

| Classe | n | clip | effnet | gabor | hog | hsv | lbp | resnet50 | resnet50_ft | scratch |
|---|---|---|---|---|---|---|---|---|---|---|
| Oil / Serum / Butter | 53 | 0,62 | 0,55 | 0,54 | 0,50 | 0,60 | 0,51 | 0,60 | 0,76 | 0,55 |
| Routine | 52 | 0,64 | 0,61 | 0,51 | 0,71 | 0,49 | 0,65 | 0,57 | 0,81 | 0,73 |
| Shampoo | 45 | 0,57 | 0,58 | 0,51 | 0,58 | 0,51 | 0,56 | 0,57 | 0,70 | 0,60 |
| Conditioner | 32 | 0,55 | 0,54 | 0,50 | 0,56 | 0,49 | 0,52 | 0,55 | 0,72 | 0,55 |
| Duo / Trio | 32 | 0,70 | 0,58 | 0,55 | 0,76 | 0,53 | 0,66 | 0,58 | 0,86 | 0,79 |
| Cream | 28 | 0,55 | 0,48 | 0,50 | 0,49 | 0,50 | 0,50 | 0,48 | 0,64 | 0,52 |
| Mask / Treatment | 26 | 0,57 | 0,59 | 0,57 | 0,51 | 0,49 | 0,51 | 0,59 | 0,71 | 0,59 |
| Leave-in | 25 | 0,63 | 0,61 | 0,51 | 0,57 | 0,52 | 0,52 | 0,62 | 0,68 | 0,56 |
| Gel | 24 | 0,55 | 0,53 | 0,49 | 0,51 | 0,50 | 0,49 | 0,53 | 0,59 | 0,56 |
| Spray | 24 | 0,69 | 0,66 | 0,52 | 0,67 | 0,48 | 0,57 | 0,64 | 0,82 | 0,76 |
| Mousse / Foam | 10 | 0,61 | 0,69 | 0,49 | 0,68 | 0,52 | 0,55 | 0,70 | 0,87 | 0,67 |
| Mini / Travel | 10 | 0,79 | 0,72 | 0,56 | 0,77 | 0,44 | 0,82 | 0,74 | 0,97 | 0,82 |
| Chemical Treatment | 7 | 0,69 | 0,67 | 0,61 | 0,59 | 0,47 | 0,57 | 0,69 | 0,97 | 0,59 |
| Edge control | 6 | 0,89 | 0,91 | 0,69 | 0,67 | 0,48 | 0,59 | 0,89 | 0,71 | 0,80 |

Les quatre dernières classes (6 à 10 images de validation) donnent des valeurs instables : à ne
pas interpréter.

## 6. Lecture prudente

**Observé**
- Tous les descripteurs font mieux que le hasard, mais aucun non entraîné ne dépasse 0,61 d'AUC
  ni 0,24 de précision@5.
- `resnet50_ft` est nettement premier sur les deux mesures (son intervalle ne recoupe celui
  d'aucun autre).
- Les intervalles de CLIP, HOG, ResNet50, EfficientNet (et scratch en précision@5) se recouvrent :
  pas de classement strict entre eux.
- HSV et Gabor sont proches du hasard (AUC ≈ 0,52).
- Les classes de format (Duo / Trio, Routine, Spray, Mini / Travel) sont mieux séparées que les
  classes de fonction (Shampoo, Conditioner, Cream, Gel).

**Hypothèses (non vérifiées)**
- Les descripteurs visuels captent la forme ou le format de l'image (plusieurs produits, petit
  flacon, spray) plus que la fonction du produit. Les grilles de voisins permettront de le voir.
- La couleur et la texture seules sont peu informatives sur la catégorie.

## 7. Limites

- **Étiquette proxy** : « même `category_2` » ≠ « bon voisin ». Un voisin de catégorie différente
  mais proche en usage compte comme faux ; la précision réelle d'un recommandeur est
  probablement plus haute, sans que l'on puisse la quantifier.
- **Pas de vérité terrain** annotée ; pas de données d'usage.
- **Optimisme** de `scratch` et `resnet50_ft` (étiquettes du train vues, epoch choisi sur la
  validation).
- **Petites classes** (≤ 10 images de validation) : résultats instables ; déséquilibre de classes
  non corrigé dans l'AUC globale.
- **Un seul split** : pas encore de validation croisée groupée (module `cv.py` prévu).
- **Hyperparamètres des descripteurs classiques** non optimisés.
- **CLIP** : version du modèle non épinglée.
- **Test** non évalué (volontairement).

## 8. Reproductibilité

- Graine unique (`SEED = 42`), paramètres dans `src/config.py`.
- Cache d'embeddings avec empreinte des URL ; relance automatique si l'ordre change.
- Interrupteurs `RUN_*` dans le notebook pour éviter tout réentraînement involontaire.
- Code : `src/partie2/comparison.py` (mesures), `src/viz.py` (graphiques),
  `src/partie2/deep_learning/finetuning.py` (sonde, fine-tuning).
- Tests : 67 réussis, 1 ignoré (Word2Vec, `gensim` absent de l'environnement de test) ; lint propre.

## 9. POC vs production

POC : un split, une étiquette proxy, embeddings calculés une fois. Pour industrialiser : relance
du pipeline sur nouvelles données (split regroupé, cache invalidé), contrôle qualité des
images, réentraînement planifié, évaluation sur annotations humaines, suivi de la dérive des
embeddings, épinglage de toutes les versions de modèles.

## 10. Questions de soutenance possibles

1. Pourquoi l'AUC plutôt que la distance moyenne intra/inter ?
2. Pourquoi centrer sur la moyenne du train, et pas sur celle de la validation ?
3. Pourquoi exclure les paires du même groupe ? Que se passerait-il sinon ?
4. Pourquoi `resnet50_ft` n'est-il pas comparable aux autres ? Comment le rendre équitable ?
5. Que mesure la précision@5 que l'AUC ne mesure pas ?
6. Que vaut une étiquette de catégorie comme proxy de « produit pertinent » ?
7. Pourquoi les intervalles de confiance se recouvrent-ils ; que peut-on conclure ?
8. Pourquoi geler tout sauf `layer4` ? Pourquoi garder les blocs gelés en mode évaluation ?
9. Que change le centrage pour CLIP, et pourquoi si peu pour HSV ?
10. Pourquoi le test n'a-t-il pas été utilisé, et quand le sera-t-il ?

## 11. Reste à faire dans cette partie

- Exécuter et interpréter : grilles de voisins, t-SNE (validation, t-SNE seul).
- Épingler la révision de CLIP ; renseigner les métadonnées de Gabor.
- Validation croisée groupée (si le temps le permet) ; analyse du déséquilibre de classes.