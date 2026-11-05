from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from src.config import FIGURES_DIR
from collections.abc import Sequence
from PIL import Image

__all__ = [
    "plot_box_by",
    "plot_color_swatches",
    "plot_crosstab_heatmap",
    "plot_distribution",
    "plot_missing",
    "plot_rate_by",
    "plot_top_counts",
    "plot_image_grid",
    "save_figure",
]

sns.set_theme(style="whitegrid")

FigSize = tuple[float, float]
DEFAULT_FIGSIZE: FigSize = (8, 5)


## -------- Pour L'EDA -----------


def _ax(ax: Axes | None, figsize: FigSize = DEFAULT_FIGSIZE) -> Axes:
    """Renvoie l'axe fourni, ou en crée un dans une nouvelle figure."""
    return ax if ax is not None else plt.subplots(figsize=figsize)[1]
 
 
def plot_missing(df: pd.DataFrame, ax: Axes | None = None) -> Axes:
    """Trace le pourcentage de valeurs manquantes par colonne."""
    pct_missing = (df.isna().mean() * 100).sort_values()
    ax = _ax(ax)
    ax.barh(pct_missing.index, pct_missing.values)
    ax.set(xlabel="% manquant", xlim=(0, 100), title="Valeurs manquantes par colonne")
    return ax
 
 
def plot_top_counts(df: pd.DataFrame, col: str, top: int = 15, ax: Axes | None = None) -> Axes:
    """Trace les effectifs des `top` modalités les plus fréquentes d'une colonne."""
    counts = df[col].value_counts().head(top).sort_values()
    ax = _ax(ax)
    ax.barh(counts.index.astype(str), counts.values)
    ax.set(xlabel="Nombre de produits", title=f"{col} : {top} modalités les plus fréquentes")
    return ax
 
 
def plot_distribution(
    df: pd.DataFrame,
    col: str,
    log_x: bool = False,
    bins: int = 50,
    ax: Axes | None = None,
) -> Axes:
    """Trace l'histogramme d'une variable numérique (échelle logarithmique en option)."""
    ax = _ax(ax)
    sns.histplot(df[col].dropna(), bins=bins, log_scale=log_x, ax=ax)
    ax.set_title(f"Distribution de {col}")
    return ax
 
 
def plot_box_by(
    df: pd.DataFrame,
    x: str,
    y: str,
    top: int = 10,
    log_y: bool = False,
    ax: Axes | None = None,
) -> Axes:
    """Trace les boîtes à moustaches de `y` pour les `top` modalités les plus fréquentes de `x`."""
    kept = df[x].value_counts().head(top).index
    ax = _ax(ax, (10, 5))
    sns.boxplot(data=df[df[x].isin(kept)], x=x, y=y, ax=ax)
    if log_y:
        ax.set_yscale("log")
    ax.tick_params(axis="x", rotation=45)
    ax.set_title(f"{y} selon {x}")
    return ax
 
 
def plot_crosstab_heatmap(
    df: pd.DataFrame,
    row: str,
    col: str,
    normalize: str | bool = False,
    top_rows: int = 15,
    ax: Axes | None = None,
) -> Axes:
    """Trace la carte de chaleur du croisement de deux variables catégorielles.
 
    Args:
        row: colonne placée en lignes.
        col: colonne placée en colonnes.
        normalize: ``False`` (effectifs), ``"index"`` (% par ligne),
            ``"columns"`` (% par colonne) ou ``"all"`` (% du total).
        top_rows: ne garde que les modalités les plus fréquentes de `row`.
    """
    kept = df[row].value_counts().head(top_rows).index
    table = pd.crosstab(df.loc[df[row].isin(kept), row], df[col], normalize=normalize)
    ax = _ax(ax, (8, 6))
    sns.heatmap(table, annot=True, fmt=".2f" if normalize else "d", cmap="Blues", ax=ax)
    ax.set_title(f"{row} x {col} ({top_rows} premières modalités de {row})")
    return ax
 
 
def plot_color_swatches(
    colors: list[tuple[int, int, int]], n: int = 40, ax: Axes | None = None
) -> Axes:
    """Affiche des pastilles de couleur à partir d'une liste de triplets RGB (0-255)."""
    ax = _ax(ax, (10, 2))
    for i, rgb in enumerate(colors[:n]):
        ax.add_patch(plt.Rectangle((i, 0), 1, 1, color=[c / 255 for c in rgb]))
    ax.set(xlim=(0, min(n, len(colors))), ylim=(0, 1))
    ax.axis("off")
    return ax
 
 
def plot_rate_by(
    df: pd.DataFrame,
    group: str,
    flag: str,
    min_n: int = 30,
    ax: Axes | None = None,
) -> Axes:
    """Trace le taux d'une variable booléenne par modalité de `group`.
 
    Seules les modalités d'au moins `min_n` lignes sont tracées, pour éviter
    des taux peu fiables.
    """
    stats = df.groupby(group)[flag].agg(n="size", taux="mean")
    stats = stats[stats["n"] >= min_n].sort_values("taux")
    ax = _ax(ax)
    ax.barh(stats.index.astype(str), stats["taux"] * 100)
    ax.set(xlabel=f"% de {flag}", title=f"Taux de {flag} par {group} (n >= {min_n})")
    return ax

def plot_image_grid(
    paths: Sequence[Path | str],
    titles: Sequence[str] | None = None,
    n_cols: int = 4,
    cell_size: float = 2.5,
) -> Figure:
    """Affiche des images en grille, avec un titre optionnel au-dessus de chacune."""
    if not paths:
        raise ValueError("Aucune image à afficher.")
    n_rows = -(-len(paths) // n_cols)  # division entière par excès
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(cell_size * n_cols, cell_size * n_rows), squeeze=False
    )
    for i, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if i < len(paths):
            ax.imshow(Image.open(paths[i]))
            if titles is not None:
                ax.set_title(titles[i], fontsize=8)
    fig.tight_layout()
    return fig
 
 
def save_figure(fig: Figure, name: str, dpi: int = 150) -> Path:
    """Enregistre la figure dans ``reports/figures/<name>.png`` et renvoie son chemin."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path