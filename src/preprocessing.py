
import re
import pandas as pd


def filter_hair_products(
    df: pd.DataFrame,
    return_excluded: bool = False
):
    """
    Conserve les produits capillaires consommables.

    Exclut les accessoires, les extensions, les perruques,
    les articles non capillaires et les produits techniques
    non destinés à la vente.

    Si return_excluded=True, retourne également les lignes exclues.
    """
    df = df.copy()

    # Normalisation des noms de colonnes pour les identifier
    def normalize_column(col):
        return (
            str(col)
            .strip()
            .lower()
            .replace("é", "e")
            .replace("è", "e")
            .replace("ê", "e")
            .replace(" ", "_")
            .replace("/", "_")
        )

    columns = {normalize_column(col): col for col in df.columns}

    # Recherche des colonnes utiles
    name_col = next(
        (columns[c] for c in ["nom_du_produit", "name", "title"]
         if c in columns),
        None
    )

    category_col = next(
        (columns[c] for c in [
            "categorie_de_produit", "categorie", "category_product",
            "category"
        ] if c in columns),
        None
    )

    type_col = next(
        (columns[c] for c in [
            "type_de_produit", "type_de_produit_cible",
            "type_product", "product_type"
        ] if c in columns),
        None
    )

    if name_col is None:
        raise KeyError("Colonne du nom du produit introuvable.")

    # Champs utilisés pour identifier les articles hors périmètre
    name = df[name_col].fillna("").astype(str).str.lower()

    category = (
        df[category_col].fillna("").astype(str).str.lower()
        if category_col else pd.Series("", index=df.index)
    )

    product_type = (
        df[type_col].fillna("").astype(str).str.lower()
        if type_col else pd.Series("", index=df.index)
    )

    # Catégories explicitement hors périmètre
    accessory_pattern = (
        r"\b(accessor(?:y|ies)|accessoire(?:s)?|"
        r"bonnet|beanie|wig|wigs|perruque(?:s)?|"
        r"extension(?:s)?|hair extension(?:s)?|"
        r"comb|comb(?:s)?|peigne(?:s)?|brush(?:es)?|"
        r"brosse(?:s)?|scrunchie(?:s)?|chouchou(?:s)?|"
        r"hair clip(?:s)?|pince(?:s)?|"
        r"pillowcase(?:s)?|taie(?:s)? d'oreiller|"
        r"gift card|carte cadeau|shipping|livraison|"
        r"wig cap|shower cap|bonnet de douche)\b"
    )

    # Produits techniques ou offres gratuites non commercialisables
    technical_pattern = (
        r"gift\s*card|carte[- ]cadeau|shipping protection|"
        r"freegift|free gift|bogos\.io|do not delete"
    )

    # On examine le nom et le type pour éviter qu'une mention
    # accessoire dans une description exclue un véritable soin.
    is_accessory = (
        name.str.contains(accessory_pattern, regex=True, na=False)
        | category.str.contains(accessory_pattern, regex=True, na=False)
        | product_type.str.contains(accessory_pattern, regex=True, na=False)
    )

    is_technical = (
        name.str.contains(technical_pattern, regex=True, na=False)
    )

    excluded = is_accessory | is_technical

    df_kept = df.loc[~excluded].copy()
    df_excluded = df.loc[excluded].copy()

    print(f"Lignes initiales : {len(df)}")
    print(f"Produits conservés : {len(df_kept)}")
    print(f"Articles exclus : {len(df_excluded)}")

    if return_excluded:
        return df_kept, df_excluded

    return df_kept


def drop_unnecessary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Supprime les colonnes inutiles pour le système de recommandation.
    La gamme de prix est conservée.
    """
    df = df.copy()

    columns_to_remove = [
        "Volume/poids",
        "Prix au litre",
        "promo",
        "disponibilité",
        "note_client",
        "date_scraping",
    ]

    # Recherche insensible à la casse et aux espaces superflus
    normalized_columns = {
        str(col).strip().casefold(): col
        for col in df.columns
    }

    columns_found = [
        normalized_columns[col.casefold()]
        for col in columns_to_remove
        if col.casefold() in normalized_columns
    ]

    df = df.drop(columns=columns_found)

    print(f"Colonnes supprimées ({len(columns_found)}) : {columns_found}")
    print(f"Dimensions après suppression : {df.shape}")

    return df


def rename_product_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Renomme les colonnes pour obtenir des noms homogènes en anglais.
    """
    df = df.copy()

    column_mapping = {
        "Nom du produit": "name",
        "Marque": "brand",
        "Prix(Euro)": "price_eur",
        "Gamme de prix": "price_range",
        "categorie de produit": "category_product",
        "Type de produit": "type_product",
        "type de cheveux ciblés": "hair_type",
    }

    # Ne renommer que les colonnes présentes dans le DataFrame
    mapping_found = {
        old_name: new_name
        for old_name, new_name in column_mapping.items()
        if old_name in df.columns
    }

    df = df.rename(columns=mapping_found)

    print(f"Colonnes renommées ({len(mapping_found)}) :")
    for old_name, new_name in mapping_found.items():
        print(f"  {old_name} -> {new_name}")

    print(f"Dimensions après renommage : {df.shape}")

    return df

def check_zero_prices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identifie les produits dont le prix est nul ou manquant.
    Ne supprime aucune ligne.
    """
    df = df.copy()

    price_col = "price_eur"

    if price_col not in df.columns:
        raise KeyError(f"Colonne introuvable : {price_col}")

    # Conversion en numérique
    df[price_col] = pd.to_numeric(
        df[price_col].astype(str).str.replace(",", ".", regex=False),
        errors="coerce"
    )

    # Identifier les prix nuls ou manquants
    mask = df[price_col].isna() | (df[price_col] <= 0)
    df_zero_prices = df.loc[mask].copy()

    print(f"Nombre de produits avec un prix nul ou manquant : {len(df_zero_prices)}")
    print(f"Nombre de produits conservés : {len(df)}")

    return df_zero_prices

def correct_zero_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Corrige les prix nuls ou manquants des produits identifiés."""
    df = df.copy()

    corrected_prices = {
        "Baomint™ Leave In Conditioning Styler": 24.00,
        "Baomint™ Deep Conditioning Treatment": 40.50,
        "Melonberry Hair Milk Leave-In Conditioner": 22.00,
        "Baomint™ Moisturizing Curl Defining Gel": 29.50,
        "Blue Tansy Leave in Conditioning Styler": 24.00,
        "Baomint™ Moisturizing Shampoo": 25.80,
        "Melonberry Vitamin C Frizz-Fighting Hair Gel": 22.00,
        "Hydrating Treatment Mask with Melonberry": 42.50,
        "Hydrating Conditioning Oil Mist with Melonberry™": 31.30,
        "Blue Tansy Reparative Mask": 40.50,
        "Baomint™ Moisturizing Curl Defining Cream": 31.30,
        "Blue Tansy Clarifying Gel Shampoo": 25.80,
        "Baomint™ Protect + Shine Oil Blend": 24.00,
        "Scalp Exfoliating Shampoo with Melonberry": 38.70,
        "Hydrating Texture Hair Foam": 24.00,
        "Blue Tansy Treatment Serum": 33.00,
        "Blue Tansy Reparative Conditioner": 25.80,
        "Evashair • Baume Fondant • Anse-à-Galets": 18.90,
        "Wash Cycle - 10 fl oz / 300 ml": 13.80,
        "Everything Serum - 1.7 fl oz / 50 ml": 16.50,
        "Get Rich - 15 fl oz / 450 ml": 18.40,
        "Soft Serve+ - 10 fl oz / 300 ml": 13.80,
        "Soft Serve - 10 fl oz / 300 ml": 13.80,
        "Wash Cycle+ - 10 fl oz / 300 ml": 13.80,
    }

    if "name" not in df.columns or "price_eur" not in df.columns:
        raise KeyError("Les colonnes 'name' et 'price_eur' sont nécessaires.")

    # Convertir les prix en nombres, y compris les décimales avec virgule
    df["price_eur"] = pd.to_numeric(
        df["price_eur"].astype(str).str.replace(",", ".", regex=False),
        errors="coerce"
    )

    # Identifier les prix nuls ou manquants
    mask = (
        df["name"].isin(corrected_prices)
        & (df["price_eur"].isna() | (df["price_eur"] <= 0))
    )

    df.loc[mask, "price_eur"] = df.loc[mask, "name"].map(corrected_prices)

    remaining = df["price_eur"].isna() | (df["price_eur"] <= 0)

    print(f"Prix corrigés : {mask.sum()}")
    print(f"Produits restants avec un prix nul ou manquant : {remaining.sum()}")

    return df

def normalize_product_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nettoie les noms des produits sans supprimer les informations utiles.
    """
    df = df.copy()

    if "name" not in df.columns:
        raise KeyError("Colonne 'name' introuvable.")

    def clean_name(value):
        if pd.isna(value):
            return value

        value = str(value)

        # Supprimer les emojis et caractères de contrôle
        value = value.encode("utf-8", "ignore").decode("utf-8")
        value = re.sub(r"[\U00010000-\U0010ffff]", "", value)

        # Remplacer les espaces multiples par un seul espace
        value = re.sub(r"\s+", " ", value)

        # Supprimer les espaces en début et fin
        value = value.strip()

        return value

    df["name"] = df["name"].apply(clean_name)

    return df

import re
import pandas as pd

def normalize_descriptions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nettoie les descriptions en conservant les informations utiles.
    """
    df = df.copy()

    if "description" not in df.columns:
        raise KeyError("Colonne 'description' introuvable.")

    def clean_description(value):
        if pd.isna(value):
            return ""

        value = str(value)

        # Supprimer les balises HTML
        value = re.sub(r"<[^>]+>", " ", value)

        # Supprimer les emojis
        value = re.sub(r"[\U00010000-\U0010ffff]", "", value)

        # Normaliser les espaces et les retours à la ligne
        value = re.sub(r"\s+", " ", value)

        # Supprimer les espaces en début et fin
        return value.strip()

    df["description"] = df["description"].apply(clean_description)

    return df