from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.config import FIGURES_DIR

sns.set_theme(style="whitegrid")


## -------- Pour L'EDA -----------

def _ax(ax: Axes | None, figsize: tuple[int, int] = (8, 5)) -> Axes:
    """Retourne l'axe fourni, ou en crée un."""
    return ax if ax is not None else plt.subplots(figsize=figsize)[1]


def plot_missing(df: pd.DataFrame, ax: Axes | None = None) -> Axes:
    """Pourcentage de valeurs manquantes par colonne."""
    pct = (df.isna().mean() * 100).sort_values()
    ax = _ax(ax)
    ax.barh(pct.index, pct.values)
    ax.set(xlabel="% manquant", xlim=(0, 100), title="Valeurs manquantes par colonne")
    return ax


def plot_top_counts(df: pd.DataFrame, col: str, top: int = 15, ax: Axes | None = None) -> Axes:
    """Effectifs des modalités les plus fréquentes d'une colonne."""
    counts = df[col].value_counts().head(top).sort_values()
    ax = _ax(ax)
    ax.barh(counts.index.astype(str), counts.values)
    ax.set(xlabel="Nombre de produits", title=f"{col} : {top} modalités les plus fréquentes")
    return ax


def plot_distribution(df: pd.DataFrame, col: str, log_x: bool = False,
                      bins: int = 50, ax: Axes | None = None) -> Axes:
    """Histogramme d'une variable numérique (échelle log optionnelle)."""
    ax = _ax(ax)
    sns.histplot(df[col].dropna(), bins=bins, log_scale=log_x, ax=ax)
    ax.set_title(f"Distribution de {col}")
    return ax


def plot_box_by(df: pd.DataFrame, x: str, y: str, top: int = 10,
                log_y: bool = False, ax: Axes | None = None) -> Axes:
    """Boîtes à moustaches de y selon les `top` modalités de x."""
    keep = df[x].value_counts().head(top).index
    ax = _ax(ax, (10, 5))
    sns.boxplot(data=df[df[x].isin(keep)], x=x, y=y, ax=ax)
    if log_y:
        ax.set_yscale("log")
    ax.tick_params(axis="x", rotation=45)
    ax.set_title(f"{y} selon {x}")
    return ax


def plot_crosstab_heatmap(df: pd.DataFrame, row: str, col: str,
                          normalize: str | bool = False, top_rows: int = 15,
                          ax: Axes | None = None) -> Axes:
    """Carte de chaleur du croisement de deux variables catégorielles.

    normalize : False (effectifs), "index" (% par ligne), "columns" ou "all".
    top_rows  : ne garde que les modalités les plus fréquentes de `row`.
    """
    keep = df[row].value_counts().head(top_rows).index
    ct = pd.crosstab(df.loc[df[row].isin(keep), row], df[col], normalize=normalize)
    ax = _ax(ax, (8, 6))
    sns.heatmap(ct, annot=True, fmt=".2f" if normalize else "d", cmap="Blues", ax=ax)
    ax.set_title(f"{row} x {col} ({top_rows} premières modalités de {row})")
    return ax


def save_figure(fig: Figure, name: str, dpi: int = 150) -> Path:
    """Enregistre la figure dans reports/figures/<name>.png."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path

def plot_category_counts(df, column="category"):
    plt.figure(figsize=(10,5))
    df[column].value_counts().plot(kind='bar')
    plt.title(f"Nombre de produits par {column}")
    plt.xlabel(column)
    plt.ylabel("Nombre de produits")
    plt.show()

def plot_color_swatches(colors, n: int = 40, ax=None):
    """Affiche des pastilles de couleurs (liste de triplets RGB)."""
    ax = _ax(ax, (10, 2))
    for i, rgb in enumerate(colors[:n]):
        ax.add_patch(plt.Rectangle((i, 0), 1, 1, color=[c / 255 for c in rgb]))
    ax.set(xlim=(0, min(n, len(colors))), ylim=(0, 1))
    ax.axis("off")
    return ax

def plot_rate_by(df: pd.DataFrame, group: str, flag: str, min_n: int = 30,
                 ax: Axes | None = None) -> Axes:
    """Taux d'une variable booléenne par modalité (modalités de plus de min_n lignes)."""
    g = df.groupby(group)[flag].agg(n="size", taux="mean").query("n >= @min_n").sort_values("taux")
    ax = _ax(ax)
    ax.barh(g.index.astype(str), g["taux"] * 100)
    ax.set(xlabel=f"% de {flag}", title=f"Taux de {flag} par {group} (n >= {min_n})")
    return ax

