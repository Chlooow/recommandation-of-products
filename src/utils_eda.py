import pandas as pd
import unicodedata

__all__ = [
    "audit_summary",
    "check_unique_values",
    "concentration",
    "find_label_variants",
    "normalize_label",
]

def audit_summary(df: pd.DataFrame, n_examples: int = 3, max_len: int = 40) -> pd.DataFrame:
    """Résume chaque colonne : type, manquants, cardinalité, valeurs fréquentes.
 
    Args:
        df: tableau à auditer.
        n_examples: nombre de valeurs fréquentes affichées par colonne.
        max_len: longueur maximale (en caractères) d'une valeur affichée.
 
    Returns:
        Un tableau indexé par nom de colonne.
    """
    rows = []
    for col in df.columns:
        series = df[col]
        top_values = series.dropna().astype(str).str.strip().value_counts().head(n_examples).index
        rows.append(
            {
                "colonne": col,
                "dtype": str(series.dtype),
                "n_manquants": int(series.isna().sum()),
                "pct_manquant": round(series.isna().mean() * 100, 1),
                "n_uniques": int(series.nunique()),
                "valeurs_frequentes": " | ".join(v[:max_len] for v in top_values),
            }
        )
    return pd.DataFrame(rows).set_index("colonne")
 
 
def normalize_label(value: object) -> str:
    """Normalise une valeur pour la comparer : sans accents, minuscule, sans espaces.
 
    Exemple : ``normalize_label("  Crème ")`` renvoie ``"creme"``.
    """
    decomposed = unicodedata.normalize("NFD", str(value))
    without_accents = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return without_accents.lower().strip()
 
 
def find_label_variants(series: pd.Series) -> pd.DataFrame:
    """Repère les modalités qui ne diffèrent que par la casse, les accents ou les espaces.
 
    Returns:
        Les modalités concernées, groupées par clé normalisée, avec leur effectif.
        Le tableau est vide si aucune variante n'existe.
    """
    counts = series.dropna().value_counts().reset_index()
    counts.columns = ["valeur", "n"]
    counts["cle"] = counts["valeur"].map(normalize_label)
    variants = counts[counts.duplicated("cle", keep=False)]
    return variants.sort_values(["cle", "n"], ascending=[True, False])
 
 
def check_unique_values(df: pd.DataFrame) -> None:
    """Affiche le nombre de valeurs uniques de chaque colonne."""
    print("Nombre de valeurs uniques par colonne:\n")
    for col, n_unique in df.nunique().items():
        print(f"{col:20s} -> {n_unique} valeurs uniques")
 
 
def concentration(series: pd.Series) -> dict[str, float]:
    """Mesure la concentration d'une variable catégorielle.
 
    Returns:
        Un dictionnaire avec :
        - ``n_modalites`` : nombre de modalités distinctes ;
        - ``top5`` et ``top10`` : part cumulée des 5 et 10 modalités les plus fréquentes ;
        - ``n_effectif`` : nombre effectif de modalités, soit l'inverse de la somme
          des carrés des parts (1 / Herfindahl). Il vaut ``n_modalites`` si toutes
          les parts sont égales, et se rapproche de 1 si une modalité domine.
 
        Si la série est vide, les parts valent 0 et ``n_effectif`` vaut NaN.
    """
    shares = series.dropna().value_counts(normalize=True)
    herfindahl = float((shares**2).sum())
    return {
        "n_modalites": len(shares),
        "top5": round(shares.head(5).sum(), 3),
        "top10": round(shares.head(10).sum(), 3),
        "n_effectif": round(1 / herfindahl, 1) if herfindahl else float("nan"),
    }