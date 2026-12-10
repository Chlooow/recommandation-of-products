# recommandation-of-products

Système multimodal de recommandation de produits Chanel. Le projet explore la comparaison de produits à partir d’images, de texte ou des deux.

## Architecture

Les notebooks sont les principaux points d’entrée des analyses. Ils s’appuient sur les modules réutilisables du dossier `src`.

```text
.
├── notebooks/
│   ├── 01-EDA.ipynb
│   ├── 02-Preprocessing.ipynb
│   ├── 03-images.ipynb
│   ├── 04-descripteurs_visuels.ipynb
│   └── 05-descripteurs_textuels.ipynb
├── src/
│   ├── config.py
│   ├── load_data.py
│   ├── preprocessing.py
│   ├── images.py
│   ├── image_transforms.py
│   ├── language.py
│   ├── scripts/
│   ├── partie2/
│   │   ├── classique/
│   │   ├── deep_learning/
│   │   ├── splits.py
│   │   ├── embeddings.py
│   │   ├── comparison.py
│   │   └── neighbors.py
│   └── partie3/
│       └── text_features.py
├── tests/
├── data/
│   ├── raw/
│   ├── intermediate/
│   ├── processed/
│   └── images/
├── models/
│   ├── scratch/
│   └── finetune/
└── reports/
    └── figures/
```

### Rôle des composants

- `src/load_data.py` charge les données brutes et vérifie leur schéma ; `src/preprocessing.py` contient les fonctions de nettoyage.
- `src/images.py` et `src/image_transforms.py` gèrent le cache et la préparation des images. Les scripts de `src/scripts` regroupent les traitements liés aux produits et aux images.
- `src/partie2/classique` contient les descripteurs de couleur, de texture et de forme. `src/partie2/deep_learning` regroupe l’extraction avec des modèles pré-entraînés, le CNN entraîné depuis zéro et le fine-tuning.
- `src/partie2/splits.py` construit les groupes et les partitions ; `embeddings.py` sauvegarde et recharge les représentations ; `comparison.py` et `neighbors.py` fournissent les analyses comparatives et les voisins.
- `src/partie3/text_features.py` définit les encodeurs textuels, notamment TF-IDF, les modèles de phrases, CLIP et les vecteurs de mots.
- `src/config.py` centralise les chemins et paramètres. Les tests de `tests/` couvrent les principaux modules.

### Flux de données

Les données sources sont préparées puis utilisées pour les analyses exploratoires et le traitement des images. Les notebooks de la partie visuelle extraient et comparent les descripteurs ; ceux de la partie textuelle expérimentent avec les encodeurs de texte. Les embeddings et modèles sont conservés dans `data/processed/embeddings` et `models/`, et les graphiques produits dans `reports/figures`.
