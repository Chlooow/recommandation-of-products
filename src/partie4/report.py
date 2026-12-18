"""Génère le PDF de recommandations personnalisées (questionnaire -> top 10).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fpdf import FPDF

from src.partie4.similarity import ProductIndex, filter_mask, search_by_text

# Couleurs CURLFIND (charte graphique, mode clair)
ACCENT = (168, 95, 67)      # terracotta
TEXT = (73, 49, 38)         # chocolat
MUTED = (128, 107, 93)      # beige grisé
BG_PANEL = (237, 226, 214)  # beige clair


@dataclass
class ClientProfile:
    """Réponses du questionnaire."""

    prenom: str
    problematique: str           # ex. "pousse des cheveux", "frisottis"
    hair_texture: str | None     # une valeur de catalog["hair_texture"]
    hair_needs: str | None       # une valeur de catalog["hair_needs"]
    budget: str | None           # "affordable" / "mid-range" / "luxury"


def build_query(profile: ClientProfile) -> str:
    """Transforme le profil en une requête texte pour `search_by_text`."""
    parts = [profile.problematique]
    if profile.hair_texture:
        parts.append(profile.hair_texture)
    if profile.hair_needs:
        parts.append(profile.hair_needs)
    return " ".join(p for p in parts if p).strip()


def recommend_for_profile(index: ProductIndex, profile: ClientProfile, k: int = 10):
    """Top k produits pour ce profil, filtrés par budget si renseigné."""
    query = build_query(profile)
    mask = filter_mask(index.catalog, price_range=profile.budget) if profile.budget else None
    return search_by_text(index, query, k=k, dedupe=True, mask=mask)


class _ReportPDF(FPDF):
    def header(self):
        self.set_fill_color(*ACCENT)
        self.rect(0, 0, self.w, 22, style="F")
        self.set_xy(10, 6)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 16)
        self.cell(0, 10, "CURLFIND", ln=0)
        self.set_font("Helvetica", "", 9)
        self.set_xy(-70, 9)
        self.cell(60, 10, "Your hair deserves the right match.", align="R")
        self.set_y(26)

    def footer(self):
        self.set_y(-15)
        self.set_text_color(*MUTED)
        self.set_font("Helvetica", "", 8)
        self.cell(0, 10, "CURLFIND - Recommandation personnalisee", align="C")


def build_pdf(profile: ClientProfile, results, output_path: str | Path) -> Path:
    """Construit le PDF à partir de résultats déjà calculés et l'écrit sur disque.

    `results` : la sortie de `recommend_for_profile` (ou `search_by_text`), déjà calculée côté
    appelant pour pouvoir aussi l'afficher dans l'app avant de générer le PDF.
    """
    pdf = _ReportPDF(format="A4", unit="mm")
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    pdf.set_text_color(*TEXT)
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, f"La routine de {profile.prenom}", ln=1)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*MUTED)
    details = [
        f"Problematique : {profile.problematique}",
        f"Texture : {profile.hair_texture}" if profile.hair_texture else None,
        f"Besoin : {profile.hair_needs}" if profile.hair_needs else None,
        f"Budget : {profile.budget}" if profile.budget else None,
    ]
    for line in filter(None, details):
        pdf.cell(0, 6, line, ln=1)
    pdf.ln(4)

    pdf.set_draw_color(*BG_PANEL)
    pdf.set_line_width(0.5)
    pdf.line(10, pdf.get_y(), pdf.w - 10, pdf.get_y())
    pdf.ln(6)

    pdf.set_text_color(*TEXT)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "Vos produits recommandes", ln=1)
    pdf.ln(2)

    for rank, (_, row) in enumerate(results.iterrows(), start=1):
        pdf.set_fill_color(*BG_PANEL)
        pdf.rect(10, pdf.get_y(), pdf.w - 20, 16, style="F")
        y = pdf.get_y()
        pdf.set_xy(13, y + 2)
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(*ACCENT)
        pdf.cell(8, 6, f"{rank}.")
        pdf.set_text_color(*TEXT)
        name = str(row.get("name", ""))[:60]
        pdf.cell(120, 6, name)
        price = row.get("price")
        price_label = f"{price:.2f} EUR" if isinstance(price, (int, float)) else "-"
        pdf.set_text_color(*ACCENT)
        pdf.cell(0, 6, price_label, align="R")
        pdf.set_xy(13, y + 8)
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(*MUTED)
        pdf.cell(0, 5, str(row.get("brand", "")))
        pdf.set_y(y + 18)

    output_path = Path(output_path)
    pdf.output(str(output_path))
    return output_path