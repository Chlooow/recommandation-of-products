from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from src.config import FIGURES_DIR
from collections.abc import Mapping, Sequence
from PIL import Image
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from src.partie2.comparison import nearest_neighbors

__all__ = [
    "plot_box_by",
    "plot_color_swatches",
    "plot_crosstab_heatmap",
    "plot_distribution",
    "plot_missing",
    "plot_rate_by",
    "plot_top_counts",
    "plot_image_grid",
    "plot_metric_comparison",
    "plot_neighbor_grid",
    "plot_per_class_heatmap",
    "plot_projection_grid",
    "plot_similarity_ecdf",
    "plot_term_frequencies",
    "plot_idf_distribution",
    "plot_word_map",
    "plot_fold_scores",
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


## -------- Comparaison des descripteurs visuels (partie 2) -----------


FAMILIES: dict[str, str] = {
    "hsv": "Classique",
    "lbp": "Classique",
    "gabor": "Classique",
    "hog": "Classique",
    "resnet50": "Pré-entraîné (gelé)",
    "efficientnet_b0": "Pré-entraîné (gelé)",
    "clip": "Pré-entraîné (gelé)",
    "scratch": "Entraîné sur nos étiquettes",
    "resnet50_ft": "Entraîné sur nos étiquettes",
    # partie 3 (texte)
    "bow": "Classique",
    "bow_stop": "Classique",
    "tfidf_mots": "Classique",
    "tfidf_mots_1_2": "Classique",
    "tfidf_car_3_5": "Classique",
    "word2vec_nom": "Appris sur notre corpus",
    "word2vec_texte_complet": "Appris sur notre corpus",
    "fasttext_nom": "Appris sur notre corpus",
    "e5_small": "Pré-entraîné (gelé)",
    "e5_base": "Pré-entraîné (gelé)",
    "minilm": "Pré-entraîné (gelé)",
    "clip_texte": "Pré-entraîné (gelé)",
}
# Ordre fixe des familles ; trois teintes catégorielles (bleu, orange, aqua) + hachures.
FAMILY_STYLE: dict[str, tuple[str, str]] = {
    "Classique": ("#257de0", ""),
    "Pré-entraîné (gelé)": ("#f47230", ""),
    "Entraîné sur nos étiquettes": ("#00b894", "//"),
    "Appris sur notre corpus": ("#6a4ce2", "xx"),  # Word2Vec : appris sans étiquettes
}
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"
POSITIVE, NEGATIVE, NEUTRAL = "#257de0", "#f47230", "#f2f2f2"


def _style_axes(ax: plt.Axes) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, labelcolor=INK_SECONDARY, labelsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _bars(
    ax: plt.Axes,
    table: pd.DataFrame,
    value: str,
    low: str,
    high: str,
    reference: float,
    title: str,
    reference_label: str,
) -> None:
    table = table.sort_values(value, ascending=True)
    names = table["descripteur"].tolist()
    for pos, (_, row) in enumerate(table.iterrows()):
        color, hatch = FAMILY_STYLE[FAMILIES.get(row["descripteur"], "Classique")]
        ax.barh(pos, row[value], height=0.62, color=color, hatch=hatch, edgecolor="white",
                linewidth=0)  # fmt: skip
        ax.errorbar(row[value], pos, xerr=[[row[value] - row[low]], [row[high] - row[value]]],
                    color=INK, capsize=3, linewidth=1)  # fmt: skip
        ax.text(row[high] + 0.008, pos, f"{row[value]:.2f}", va="center", fontsize=9, color=INK)
    ax.axvline(reference, color=INK_SECONDARY, linestyle="--", linewidth=1)
    ax.text(reference, len(table) - 0.35, reference_label, ha="center", va="bottom",
            fontsize=8, color=INK_SECONDARY)  # fmt: skip
    ax.set_yticks(range(len(names)), names)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=28)  # pad : libère la place du libellé « hasard »
    ax.set_xlim(0, max(table[high].max() + 0.07, reference + 0.1))
    _style_axes(ax)


def plot_metric_comparison(
    auc: pd.DataFrame, precision: pd.DataFrame, *, variant: str = "centered", k: int = 5,
    title: str = "Descripteurs visuels",
) -> Figure:  # fmt: skip
    """Deux panneaux : AUC de séparation et précision@k (avec intervalles à 95 %).

    La légende ne liste que les familles présentes dans les tableaux.
    """
    auc_v = auc[auc["variante"] == variant]
    prec_v = precision[(precision["variante"] == variant) & (precision["k"] == k)]
    if auc_v.empty or prec_v.empty:
        raise ValueError(f"Variante « {variant} » absente des tableaux")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    _bars(left, auc_v, "auc", "auc_lo", "auc_hi", 0.5, "AUC de séparation (0,5 = hasard)",
          "hasard")  # fmt: skip
    chance = float(prec_v["hasard"].iloc[0])
    _bars(right, prec_v, "precision", "p_lo", "p_hi", chance, f"Précision@{k} (voisins de même classe)",
          f"hasard {chance:.2f}")  # fmt: skip
    present = {FAMILIES.get(name, "Classique") for name in auc_v["descripteur"]}
    handles = [
        Patch(facecolor=color, hatch=hatch, edgecolor="white", label=family)
        for family, (color, hatch) in FAMILY_STYLE.items()
        if family in present
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.07))  # fmt: skip
    fig.suptitle(f"{title}, validation, variante « {variant} »", fontsize=11,
                 x=0.01, ha="left", color=INK)  # fmt: skip
    return fig


def plot_per_class_heatmap(
    per_class: pd.DataFrame, *, variant: str = "centered", min_support: int = 15
) -> Figure:
    """AUC par classe et par descripteur ; centre neutre à 0,5 (hasard).

    Les lignes dont le support est inférieur à `min_support` sont marquées d'un astérisque :
    leurs valeurs reposent sur très peu de paires.
    """
    data = per_class[per_class["variante"] == variant]
    table = data.pivot(index="classe", columns="descripteur", values="auc")
    support = data.groupby("classe")["support"].first()
    order = support.sort_values(ascending=False).index
    columns = [c for c in FAMILIES if c in table.columns]
    table = table.loc[order, columns]
    cmap = LinearSegmentedColormap.from_list("diverging", [NEGATIVE, NEUTRAL, POSITIVE])
    norm = TwoSlopeNorm(vmin=0.35, vcenter=0.5, vmax=1.0)
    fig, ax = plt.subplots(figsize=(10, 0.46 * len(table) + 2), constrained_layout=True)
    image = ax.imshow(table.to_numpy(dtype=float), cmap=cmap, norm=norm, aspect="auto")
    ax.grid(False)
    for (i, j), value in np.ndenumerate(table.to_numpy(dtype=float)):
        if np.isnan(value):
            continue
        strong = value > 0.82 or value < 0.4
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8.5,
                color="white" if strong else INK)  # fmt: skip
    ax.set_xticks(range(len(columns)), columns, rotation=30, ha="right")
    labels = [
        f"{name}  (n={support[name]}){'*' if support[name] < min_support else ''}"
        for name in table.index
    ]
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0, labelsize=9, labelcolor=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    colorbar.set_label("AUC (0,5 = hasard)", fontsize=9, color=INK_SECONDARY)
    colorbar.outline.set_visible(False)
    ax.set_title(f"Séparation par classe, validation, variante « {variant} »   "
                 f"(* : moins de {min_support} images)", loc="left", fontsize=10.5, color=INK)  # fmt: skip
    return fig


def plot_neighbor_grid(
    embeddings: Mapping[str, np.ndarray],
    aligned: pd.DataFrame,
    paths: Sequence[Path | str],
    query: int,
    descriptors: Sequence[str],
    *,
    k: int = 5,
    centered: bool = True,
    population: str = "val",
    one_per_group: bool = True,
    cell_size: float = 2.0,
) -> Figure:
    """Une ligne par descripteur : la requête puis ses k voisins (validation, variantes exclues).

    Chaque voisin porte « = classe » (même classe que la requête) ou « ≠ classe », avec sa
    similarité cosinus ; la classe est écrite sous l'image. Si `one_per_group`, un produit
    (groupe de variantes) n'apparaît qu'une fois.
    """
    if len(paths) != len(aligned):
        raise ValueError("`paths` et `aligned` n'ont pas la même longueur")
    labels = aligned["label"].to_numpy()
    fig, axes = plt.subplots(
        len(descriptors),
        k + 1,
        figsize=(cell_size * (k + 1), cell_size * 1.15 * len(descriptors) + 0.6),
        squeeze=False,
    )
    for row, name in zip(axes, descriptors, strict=True):
        found = nearest_neighbors(
            embeddings[name], aligned, query, k=k, population=population, centered=centered,
            one_per_group=one_per_group,
        )  # fmt: skip
        shown = [(query, f"{name}\nrequête : {labels[query]}", None)]
        shown += [
            (
                r.index,
                f"{'=' if r.meme_classe else '≠'} classe  sim {r.similarite:.2f}\n{r.classe}",
                bool(r.meme_classe),
            )
            for r in found.itertuples()
        ]
        for ax, (index, caption, ok) in zip(row, shown, strict=True):
            with Image.open(paths[index]) as img:
                ax.imshow(img)
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            frame = INK if ok is None else (POSITIVE if ok else "#bbbbbb")
            for side in ax.spines.values():
                side.set_edgecolor(frame)
                side.set_linewidth(3 if ok else 1.2)
            ax.set_title(caption, fontsize=7.5, color=INK)
    fig.suptitle(f"Voisins en validation (variante {'centrée' if centered else 'brute'})",
                 fontsize=10, color=INK)  # fmt: skip
    fig.tight_layout()
    return fig


CLASS_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
CLASS_MARKERS = ["o", "s", "^", "D", "P", "X"]
OTHER_COLOR = "#c8c8c8"


def plot_projection_grid(
    projections: Mapping[str, pd.DataFrame], *, top_n: int = 6, n_cols: int = 3, title: str = ""
) -> Figure:
    """Un nuage 2D par descripteur ; les `top_n` classes les plus fréquentes sont colorées.

    Les autres classes sont en gris. Couleur ET forme de marqueur portent la classe (lisible
    en niveaux de gris). Seules les distances locales sont interprétables (t-SNE/UMAP).
    """
    first = next(iter(projections.values()))
    shown = first["classe"].value_counts().head(top_n).index.tolist()
    n_rows = -(-len(projections) // n_cols)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(4.0 * n_cols, 3.8 * n_rows), squeeze=False,
        constrained_layout=True,
    )  # fmt: skip
    for ax, (name, frame) in zip(axes.ravel(), projections.items(), strict=False):
        other = ~frame["classe"].isin(shown)
        ax.scatter(frame.loc[other, "x"], frame.loc[other, "y"], s=14, color=OTHER_COLOR,
                   linewidths=0)  # fmt: skip
        for i, label in enumerate(shown):
            sel = frame["classe"] == label
            ax.scatter(frame.loc[sel, "x"], frame.loc[sel, "y"], s=22, color=CLASS_COLORS[i],
                       marker=CLASS_MARKERS[i], edgecolors="white", linewidths=0.4)  # fmt: skip
        ax.set_title(f"{name}  ({FAMILIES.get(name, '')})", fontsize=9, loc="left", color=INK)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color(GRID)
    for ax in axes.ravel()[len(projections) :]:
        ax.axis("off")
    handles = [
        plt.Line2D([], [], marker=CLASS_MARKERS[i], color="none", markerfacecolor=CLASS_COLORS[i],
                   markeredgecolor="white", markersize=7, label=label)
        for i, label in enumerate(shown)
    ] + [plt.Line2D([], [], marker="o", color="none", markerfacecolor=OTHER_COLOR,
                    markersize=7, label="autres classes")]  # fmt: skip
    fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 4),
               frameon=False, fontsize=9)  # fmt: skip
    if title:
        fig.suptitle(title, fontsize=11, x=0.01, ha="left", color=INK)
    return fig


## -------- Visuels des méthodes textuelles (partie 3) -----------


def plot_similarity_ecdf(
    similarities: Mapping[str, tuple[np.ndarray, np.ndarray]], *, n_cols: int = 3, title: str = ""
) -> Figure:
    """Un panneau par descripteur : courbes cumulées des similarités (même classe / autre classe).

    `similarities[nom] = (paires de même classe, paires de classes différentes)`. Lecture : à une
    similarité donnée, la courbe donne la part des paires MOINS similaires. Plus la courbe bleue
    (même classe) est à droite de l'orange, mieux le descripteur sépare ; deux courbes confondues
    = aucune séparation. L'AUC affichée est celle du tableau (probabilité qu'une paire de même
    classe soit plus similaire qu'une paire de classes différentes). Les échelles de cosinus
    diffèrent d'un descripteur à l'autre : chaque panneau a son axe.
    """
    from sklearn.metrics import roc_auc_score

    n_rows = -(-len(similarities) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.0 * n_cols, 3.0 * n_rows), squeeze=False,
                             constrained_layout=True)  # fmt: skip
    for ax, (name, (intra, inter)) in zip(axes.ravel(), similarities.items(), strict=False):
        for values, color, label in ((inter, NEGATIVE, "classes différentes"),
                                     (intra, POSITIVE, "même classe")):  # fmt: skip
            ordered = np.sort(values)
            ax.plot(ordered, np.arange(1, len(ordered) + 1) / len(ordered), color=color,
                    linewidth=1.8, label=label)  # fmt: skip
        auc = roc_auc_score(np.r_[np.ones(len(intra)), np.zeros(len(inter))], np.r_[intra, inter])
        ax.text(0.97, 0.05, f"AUC {auc:.2f}", transform=ax.transAxes, ha="right", fontsize=9,
                color=INK)  # fmt: skip
        ax.set_title(f"{name}  ({FAMILIES.get(name, '')})", fontsize=9, loc="left", color=INK)
        ax.set_ylim(0, 1)
        ax.set_xlabel("similarité cosinus", fontsize=8, color=INK_SECONDARY)
        ax.set_ylabel("part des paires moins similaires", fontsize=8, color=INK_SECONDARY)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=8, labelcolor=INK_SECONDARY)
        ax.grid(True, color=GRID, linewidth=0.7)
    for ax in axes.ravel()[len(similarities) :]:
        ax.axis("off")
    handles = [plt.Line2D([], [], color=POSITIVE, linewidth=2, label="même classe"),
               plt.Line2D([], [], color=NEGATIVE, linewidth=2, label="classes différentes")]  # fmt: skip
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    if title:
        fig.suptitle(title, fontsize=11, x=0.01, ha="left", color=INK)
    return fig


def plot_term_frequencies(
    panels: Mapping[str, Sequence[tuple[str, int]]], *, highlight: Sequence[str] = (),
    title: str = ""
) -> Figure:  # fmt: skip
    """Barres horizontales des termes les plus fréquents, un panneau par vocabulaire.

    `panels[titre] = [(terme, effectif), ...]`. Les termes de `highlight` (ex. mots vides) sont en
    orange : on voit ce que le filtre de mots vides retire.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.8), squeeze=False,
                             constrained_layout=True)  # fmt: skip
    marked = set(highlight)
    for ax, (name, terms) in zip(axes.ravel(), panels.items(), strict=True):
        words = [t for t, _ in terms][::-1]
        counts = [c for _, c in terms][::-1]
        ax.barh(words, counts, height=0.7,
                color=[NEGATIVE if w in marked else POSITIVE for w in words])  # fmt: skip
        for pos, count in enumerate(counts):
            ax.text(count + max(counts) * 0.01, pos, str(count), va="center", fontsize=8,
                    color=INK_SECONDARY)  # fmt: skip
        ax.set_title(name, loc="left", fontsize=10, color=INK)
        _style_axes(ax)
    handles = [Patch(facecolor=POSITIVE, label="mot du métier"),
               Patch(facecolor=NEGATIVE, label="mot vide (filtré dans la variante « stop »)")]  # fmt: skip
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    if title:
        fig.suptitle(title, fontsize=11, x=0.01, ha="left", color=INK)
    return fig


def plot_idf_distribution(
    terms: Sequence[str], idf: np.ndarray, *, n_label: int = 5, title: str = "Poids IDF des termes"
) -> Figure:  # fmt: skip
    """Histogramme des poids IDF, avec les termes les moins et les plus pondérés.

    Un IDF bas = terme présent dans beaucoup de produits ; un IDF haut = terme rare.
    """
    terms = np.asarray(terms)
    idf = np.asarray(idf, dtype=float)
    order = np.argsort(idf, kind="stable")
    fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    ax.hist(idf, bins=30, color=POSITIVE, edgecolor="white", linewidth=0.6)
    low = ", ".join(f"{t} ({v:.2f})" for t, v in zip(terms[order[:n_label]], idf[order[:n_label]]))
    top_value = idf.max()
    rare = terms[idf == top_value]
    high = f"{len(rare)} termes à {top_value:.2f}, ex. " + ", ".join(rare[:n_label])
    ax.text(0.02, 0.95, f"IDF le plus bas (termes très courants)\n{low}", transform=ax.transAxes,
            va="top", fontsize=8.5, color=INK)  # fmt: skip
    ax.text(0.98, 0.95, f"IDF le plus haut (termes rares)\n{high}", transform=ax.transAxes,
            va="top", ha="right", fontsize=8.5, color=INK)  # fmt: skip
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)  # marge pour les deux encadrés de texte
    ax.set(xlabel="IDF (appris sur le train)", ylabel="nombre de termes")
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(False)
    return fig


def plot_word_map(frame: pd.DataFrame, *, title: str = "Voisinage de mots (Word2Vec)") -> Figure:
    """Carte 2D de mots : chaque groupe = une requête (en gras) et ses plus proches voisins.

    `frame` : colonnes mot, groupe, requete, x, y (voir `analysis.word_neighborhood_coords`).
    Projection par ACP : seules les proximités locales se lisent.
    """
    groups = frame["groupe"].drop_duplicates().tolist()
    fig, ax = plt.subplots(figsize=(9, 6.4), constrained_layout=True)
    for i, group in enumerate(groups):
        part = frame[frame["groupe"] == group]
        color = CLASS_COLORS[i % len(CLASS_COLORS)]
        ax.scatter(part["x"], part["y"], s=np.where(part["requete"], 90, 36), color=color,
                   marker=CLASS_MARKERS[i % len(CLASS_MARKERS)], edgecolors="white",
                   linewidths=0.5, label=f"voisins de « {group} »")  # fmt: skip
        for row in part.itertuples():
            ax.annotate(row.mot, (row.x, row.y), xytext=(4, 4), textcoords="offset points",
                        fontsize=9 if row.requete else 8,
                        fontweight="bold" if row.requete else "normal", color=INK)  # fmt: skip
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(GRID)
    ax.legend(loc="best", frameon=False, fontsize=8.5)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    return fig


def plot_fold_scores(
    per_fold: pd.DataFrame, value: str = "auc", *, reference: float | None = 0.5,
    reference_label: str = "hasard", single_split: pd.DataFrame | None = None,
    title: str = "Stabilité entre plis (K-fold)",
) -> Figure:  # fmt: skip
    """Un panneau par variante : un point par pli, la moyenne (trait épais) et ± 1 écart-type.

    `per_fold` : table de `CVResult` (colonnes descripteur, variante, fold, `value`).
    `single_split` (optionnel) : colonnes descripteur, variante, `value`, pour marquer le score du
    split fixe (losange noir) et voir s'il tombe dans la dispersion des plis. Lecture : des points
    serrés = score stable d'un découpage à l'autre ; un écart-type comparable à la distance entre
    deux descripteurs = ces descripteurs ne se distinguent pas avec ce volume de données.
    """
    variants = list(dict.fromkeys(per_fold["variante"]))
    fig, axes = plt.subplots(1, len(variants), figsize=(5.6 * len(variants), 3.6), squeeze=False,
                             constrained_layout=True)  # fmt: skip
    rng = np.random.default_rng(0)
    for ax, variant in zip(axes.ravel(), variants, strict=False):
        part = per_fold[per_fold["variante"] == variant]
        order = part.groupby("descripteur")[value].mean().sort_values().index.tolist()
        for pos, name in enumerate(order):
            values = part.loc[part["descripteur"] == name, value].to_numpy()
            color, _ = FAMILY_STYLE[FAMILIES.get(name, "Classique")]
            mean, std = values.mean(), values.std(ddof=1) if len(values) > 1 else 0.0
            ax.plot([mean - std, mean + std], [pos, pos], color=color, linewidth=5, alpha=0.35,
                    solid_capstyle="round")  # fmt: skip
            ax.scatter(values, pos + rng.uniform(-0.12, 0.12, len(values)), s=22, color=color,
                       zorder=3)  # fmt: skip
            ax.plot([mean, mean], [pos - 0.28, pos + 0.28], color=INK, linewidth=2, zorder=4)
            right = max(values.max(), mean + std)
            if single_split is not None:
                ref = single_split[(single_split["descripteur"] == name)
                                   & (single_split["variante"] == variant)][value]  # fmt: skip
                right = max(right, ref.iloc[0]) if len(ref) else right
            ax.text(right + 0.008, pos, f"{mean:.3f} ± {std:.3f}", va="center", fontsize=8.5,
                    color=INK)  # fmt: skip
            if single_split is not None:
                ref = single_split[(single_split["descripteur"] == name)
                                   & (single_split["variante"] == variant)][value]  # fmt: skip
                if len(ref):
                    ax.scatter(ref.iloc[0], pos, marker="D", s=34, color="white", edgecolor=INK,
                               linewidth=1.2, zorder=5)  # fmt: skip
        if reference is not None:
            ax.axvline(reference, color=INK_SECONDARY, linestyle="--", linewidth=1)
            ax.text(reference + 0.004, len(order) - 0.45, reference_label, ha="left", va="bottom",
                    fontsize=8, color=INK_SECONDARY)  # fmt: skip
        ax.set_yticks(range(len(order)), order)
        lows = part[value].min()
        ax.set_xlim(min(lows - 0.03, reference - 0.02 if reference is not None else lows),
                    part[value].max() + 0.14)  # fmt: skip
        ax.set_ylim(-0.6, len(order) - 0.1)
        ax.set_title(f"variante : {variant}", loc="left", fontsize=10, color=INK, pad=14)
        _style_axes(ax)
    handles = [plt.Line2D([], [], marker="o", color="none", markerfacecolor=INK_SECONDARY, label="un pli"),
               plt.Line2D([], [], color=INK, linewidth=2, label="moyenne"),
               plt.Line2D([], [], color=INK_SECONDARY, linewidth=5, alpha=0.35, label="± 1 écart-type")]  # fmt: skip
    if single_split is not None:
        handles.append(plt.Line2D([], [], marker="D", color="none", markerfacecolor="white",
                                  markeredgecolor=INK, label="split fixe (validation)"))  # fmt: skip
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8.5)
    fig.suptitle(title, fontsize=11, x=0.01, ha="left", color=INK)
    return fig


def save_figure(fig: Figure, name: str, dpi: int = 150) -> Path:
    """Enregistre la figure dans ``reports/figures/<name>.png`` et renvoie son chemin."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path