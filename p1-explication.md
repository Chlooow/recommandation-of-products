# Prétraitement (documentation technique)

État au 10/12/2026. Deux volets : le nettoyage des données tabulaires et le prétraitement des
images. Le volet images est documenté à partir du code (`src/image_transforms.py`, `src/config.py`).
Le volet nettoyage ne reprend, pour l'instant, que des décisions déclarées par l'étudiante : il
reste à le vérifier et à le compléter avec `preprocessing.py` et `02-Preprocessing.ipynb`
(voir la section 3).

## 1. Nettoyage des données tabulaires (à compléter)

### Décisions déclarées (à confirmer contre le code)

| Décision | Statut |
|---|---|
| Garder le jeu de données capillaire (cheveux texturés) | validé par l'enseignant |
| Descriptions générées abandonnées : seules les descriptions d'origine sont utilisées (évite la fuite : la description fabriquée contenait la catégorie, la texture et le besoin) | décision de l'étudiante |
| 23 produits sans description et sans besoin capillaire connu conservés (surtout des kits) | décision de l'étudiante |
| 3 produits « factices » techniques d'une boutique Shopify retirés | décision de l'étudiante |
| 2 lots promotionnels Pattern Beauty retirés ; 2 produits Creme of Nature partageant la même image conservés | décision de l'étudiante |
| Vrais doublons retirés ; les lignes de même nom restantes sont des variantes ou des offres (formats, boutiques) | décision de l'étudiante |
| Casse : aucune modification du jeu de données ; mise en minuscules faite dans le code au moment de construire les entrées des descripteurs textuels, originaux conservés pour l'affichage | décision de l'étudiante |
| Jeu de données nettoyé enregistré dans `data/intermediate` | fait |

### Effectifs observés dans le projet

| Fichier | Lignes | Colonnes |
|---|---|---|
| `hair_product_cleaned_2026.csv` | 2651 | 12 |
| `hair_products_final.csv` (table de travail de la partie 2) | 2642 | 15 |

Images uniques dans la table de travail : 2599.

À documenter une fois le code relu : le passage d'un effectif à l'autre (quelles règles, combien
de lignes retirées à chaque étape), les colonnes ajoutées ou renommées (`category_1/2/3`,
`label`, `group_id`, `trainable`, `split`…), la conversion des prix en euros, la définition de
`price_range`, l'origine de `hair_texture` et `hair_needs` (source ou extraction par règles).

## 2. Prétraitement des images

### Chaîne

1. **Téléchargement et cache disque** : les images sont mises en cache sur disque à une taille
   carrée de 256 px (`IMAGE_CACHE_SIZE`). Le détail du carré (recadrage ou remplissage) est à
   documenter depuis `src/images.py`.
2. **Entrée des modèles** : `make_transform(stats, size)` redimensionne en **carré de 224 px**
   (`MODEL_INPUT_SIZE`) par interpolation bicubique, convertit en tenseur puis normalise.
3. **Normalisation** (`NORMALIZATION`) : statistiques ImageNet (moyenne 0,485 / 0,456 / 0,406,
   écart-type 0,229 / 0,224 / 0,225) pour ResNet50, EfficientNet-B0, le CNN scratch et le
   fine-tuning ; statistiques propres à CLIP pour son encodeur d'images.
4. **Augmentation** (`make_augmentation`, entraînement uniquement) : rotation aléatoire de ±15°
   avec fond blanc, retournement horizontal (p = 0,5), jitter de couleur (luminosité,
   contraste, saturation ±0,2 ; teinte ±0,02).
5. **Dénormalisation** (`denormalize`) pour réafficher des tenseurs.

### Choix et limites

- **Redimensionnement sans conservation du rapport** : `Resize((size, size))` étire l'image. Les
  flacons hauts et étroits sont déformés ; effet non mesuré.
- **Une seule normalisation par modèle** : CLIP exige ses propres statistiques ; ne pas les
  confondre avec celles d'ImageNet.
- **Augmentation** : le fond blanc de la rotation suppose des fonds de produit clairs, ce qui
  correspond aux images de boutiques ; à vérifier sur les cas à fond coloré. Le retournement
  horizontal change l'orientation du texte sur les emballages (sans effet sur la catégorie).
- **Pas d'augmentation à l'extraction** : les embeddings en cache sont calculés sans
  augmentation, donc déterministes.
- **Fuite** : aucune statistique n'est apprise sur les données (normalisation à valeurs fixes) ;
  l'augmentation n'est appliquée qu'au train.

## 3. Éléments nécessaires pour terminer ce document

- `preprocessing.py` et `02-Preprocessing.ipynb` (règles de nettoyage, effectifs par étape).
- `src/images.py` et le notebook 03 (cache, format carré, images manquantes).
- La liste des colonnes de `hair_products_final.csv` et leur origine (`df.dtypes`, `df.shape`).