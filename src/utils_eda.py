import pandas as pd
import unicodedata


## EDA utils
# Fonction pour resumer les informations sur le dataset
def audit_summary(df: pd.DataFrame, n_examples: int = 3, max_len: int = 40) -> pd.DataFrame:
    """Type, manquants, cardinalité et valeurs les plus fréquentes de chaque colonne."""
    rows = []
    for col in df.columns:
        s = df[col]
        top = s.dropna().astype(str).str.strip().value_counts().head(n_examples).index
        rows.append({
            "colonne": col,
            "dtype": str(s.dtype),
            "n_manquants": int(s.isna().sum()),
            "pct_manquant": round(s.isna().mean() * 100, 1),
            "n_uniques": int(s.nunique()),
            "valeurs_frequentes": " | ".join(v[:max_len] for v in top),
        })
    return pd.DataFrame(rows).set_index("colonne")

def _norm(value) -> str:
    text = unicodedata.normalize("NFD", str(value))
    return "".join(c for c in text if unicodedata.category(c) != "Mn").lower().strip()


def find_label_variants(s: pd.Series) -> pd.DataFrame:
    """Modalités qui ne diffèrent que par la casse, les accents ou les espaces."""
    counts = s.dropna().value_counts().reset_index()
    counts.columns = ["valeur", "n"]
    counts["cle"] = counts["valeur"].map(_norm)
    dup = counts[counts.duplicated("cle", keep=False)]
    return dup.sort_values(["cle", "n"], ascending=[True, False])

def check_unique_values(df):
    """
    Affiche le nombre de valeurs uniques par colonne dans un DataFrame.
    """
    print("Nombre de valeurs uniques par colonne:\n")
    for col in df.columns:
        print(f"{col:20s} -> {df[col].nunique()} valeurs uniques")

def concentration(s: pd.Series) -> dict:
    """Mesures de concentration d'une variable catégorielle."""
    p = s.dropna().value_counts(normalize=True)
    return {"n_modalites": len(p), "top5": round(p.head(5).sum(), 3),
            "top10": round(p.head(10).sum(), 3),
            "n_effectif": round(1 / (p ** 2).sum(), 1)}