# CURLFIND : recommandation multimodale de produits capillaires

Système de recommandation multimodal pour produits de soin capillaire (cheveux
texturés, ondulés, bouclés, crépus). Le projet permet de retrouver des
produits à partir d'une image, d'un texte, ou des deux combinés, et expose
une application Streamlit de démonstration.

Projet réalisé dans le cadre du M2 Big Data, Université Paris 8.

## Architecture

Les notebooks sont les principaux points d'entrée des analyses (EDA,
descripteurs visuels, descripteurs textuels). Ils s'appuient sur les modules
réutilisables du dossier `src`. La partie 4 (plateforme de recommandation)
vit dans `src/partie4/` (moteur) et `curlfind/` (application Streamlit).

```text
.
├── notebooks/
│   ├── 01-eda.ipynb
│   ├── 02-preprocessing.ipynb
│   ├── 03-images.ipynb
│   ├── 04-descripteurs_visuels.ipynb
│   └── 05-descripteurs_textuels.ipynb
├── src/
│   ├── config.py
│   ├── load_data.py
│   ├── preprocessing.py
│   ├── embeddings.py
│   ├── comparison.py
│   ├── crossval.py
│   ├── utils_eda.py
│   ├── viz.py
│   ├── scripts/
│   │   ├── add_products.py
│   │   └── build_hair_product_2026.py
│   ├── partie2/
│   │   ├── classique/
│   │   ├── deep_learning/
│   │   ├── images.py
│   │   ├── image_transforms.py
│   │   ├── splits.py
│   │   ├── neighbors.py
│   │   └── base.py
│   ├── partie3/
│   │   ├── text_features.py
│   │   ├── language.py
│   │   └── analysis.py
│   └── partie4/
│       ├── similarity.py
│       └── report.py
├── curlfind/
│   ├── app.py
│   ├── common.py
│   ├── assets/
│   └── pages/
│       ├── home.py
│       ├── discover.py
│       ├── profile.py
│       ├── catalog.py
│       └── about.py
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

- `src/load_data.py` charge les données brutes et vérifie leur schéma ;
  `src/preprocessing.py` contient les fonctions de nettoyage.
- `src/partie2/images.py` et `src/partie2/image_transforms.py` gèrent le
  cache et la préparation des images. Les scripts de `src/scripts/`
  regroupent les traitements liés aux produits et aux images.
- `src/partie2/classique/` contient les descripteurs de couleur, de texture
  et de forme. `src/partie2/deep_learning/` regroupe l'extraction avec des
  modèles pré-entraînés, le CNN entraîné depuis zéro et le fine-tuning.
- `src/partie2/splits.py` construit les groupes et les partitions ;
  `src/embeddings.py` sauvegarde et recharge les représentations ;
  `src/comparison.py` et `src/partie2/neighbors.py` fournissent les analyses
  comparatives et les voisins.
- `src/partie3/text_features.py` définit les encodeurs textuels : TF-IDF,
  modèles de phrases (e5), et autres représentations avancées.
- `src/partie4/similarity.py` indexe le catalogue (`ProductIndex`) et expose
  les trois modes de recherche (texte, image, combinée pondérée) ainsi que le
  filtrage par texture/besoin capillaire. `src/partie4/report.py` génère le
  PDF de recommandation personnalisée à partir du questionnaire.
- `curlfind/` contient l'application Streamlit : `app.py` (point d'entrée,
  routage, sidebar), `common.py` (traductions, thème, chargement du moteur)
  et `pages/` (une page par écran : Accueil, Découvrir, Profil, Catalogue, À
  propos).
- `src/config.py` centralise les chemins et paramètres. Les tests de
  `tests/` couvrent les principaux modules.

### Flux de données

Les données sources sont préparées puis utilisées pour les analyses
exploratoires et le traitement des images. Les notebooks de la partie
visuelle extraient et comparent les descripteurs ; ceux de la partie
textuelle expérimentent avec les encodeurs de texte. Les embeddings et
modèles sont conservés dans `data/processed/embeddings` et `models/`, et les
graphiques produits dans `reports/figures`. L'application `curlfind/`
réutilise ces mêmes embeddings au moment de la recherche, sans
retraitement.

## Lancer l'application

Depuis la racine du projet :

```bash
streamlit run curlfind/app.py
```

## Limites connues

- Les recommandations sont fondées sur une similarité de contenu
  (texte/image), pas sur un diagnostic capillaire ni un historique d'achats.
- Les produits dont `hair_texture`/`hair_needs` sont `unknown` sont exclus
  des filtres par texture/besoin : ils ne sont donc jamais recommandés
  lorsqu'un filtre est actif, par prudence plutôt que par défaut technique.
- Dans le questionnaire de profil, la requête texte est construite par
  simple concaténation (problématique + texture + besoin), sans pondération
  explicite entre les champs : un terme de vocabulaire contrôlé (ex. un
  besoin capillaire) peut dominer une formulation libre (la problématique)
  si ce terme correspond plus directement au vocabulaire du catalogue.