import re
import urllib.parse
import openpyxl
import pandas as pd
import requests

# -----------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------
# URL du produit / variant à ajouter
PRODUCTS_JSON_URL = "https://growgood.beauty/products.json"

# Fichier Excel cible (modifie le nom si le tien est différent)
EXCEL_FILE = "produits_cheveux_afro_2026-10-03.xlsx"
SHEET_NAME = "Sheet1"

HEADERS = {"User-Agent": "Mozilla/5.0 (academic data pipeline project)"}

def clean_html(html: str) -> str:
    """Nettoie le HTML Shopify pour obtenir une description en texte brut."""
    if not html:
        return ""
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:500]


def fetch_all_shopify_products(base_json_url: str) -> list[dict]:
    """Récupère l'intégralité du catalogue via la pagination du JSON Shopify."""
    all_items = []
    page = 1

    while True:
        url = f"{base_json_url}?limit=250&page={page}"
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            print(
                f"Erreur HTTP {resp.status_code} lors de la lecture de la page {page}."
            )
            break

        products = resp.json().get("products", [])
        if not products:
            break

        for prod in products:
            vendor = prod.get("vendor", "Grow Good")
            body_html = prod.get("body_html", "")
            desc = clean_html(body_html)
            handle = prod.get("handle", "")
            prod_base_url = f"https://growgood.beauty/products/{handle}"

            images = prod.get("images", [])
            images_by_id = {
                img["id"]: img["src"] for img in images if "id" in img
            }
            default_img = images[0]["src"] if images else None

            for variant in prod.get("variants", []):
                variant_title = variant.get("title", "")
                title = prod.get("title", "")
                if variant_title and variant_title != "Default Title":
                    title += f" - {variant_title}"

                variant_id = variant.get("id")
                product_url = (
                    f"{prod_base_url}?variant={variant_id}"
                    if variant_id
                    else prod_base_url
                )

                img_id = variant.get("image_id")
                image_url = images_by_id.get(img_id, default_img)

                all_items.append(
                    {
                        "Nom du produit": title,
                        "Marque": vendor,
                        "Prix": float(variant.get("price", 0)),
                        "product_url": product_url,
                        "image_url": image_url,
                        "description": desc,
                        "match_score": 100,
                    }
                )

        page += 1

    return all_items


def append_catalog_to_excel(
    new_products: list[dict], file_path: str, sheet: str
):
    """Ajoute les nouveaux produits au fichier Excel sans écraser ni doubler les existants."""
    try:
        df_existing = pd.read_excel(file_path, sheet_name=sheet)
    except FileNotFoundError:
        print(f"Erreur : Le fichier {file_path} est introuvable.")
        return
    except Exception as e:
        print(f"Erreur de lecture : {e}")
        return

    existing_urls = (
        set(df_existing["product_url"].dropna())
        if "product_url" in df_existing.columns
        else set()
    )
    existing_titles = (
        set(df_existing["Nom du produit"].dropna())
        if "Nom du produit" in df_existing.columns
        else set()
    )

    added_rows = []
    skipped_count = 0

    for item in new_products:
        if (
            item["product_url"] in existing_urls
            or item["Nom du produit"] in existing_titles
        ):
            skipped_count += 1
            continue

        row = {col: None for col in df_existing.columns}
        for k, v in item.items():
            if k in row:
                row[k] = v
        added_rows.append(row)

    if not added_rows:
        print(
            f"Aucun nouveau produit à ajouter ({skipped_count} doublon(s) ignoré(s))."
        )
        return

    df_updated = pd.concat(
        [df_existing, pd.DataFrame(added_rows)], ignore_index=True
    )

    with pd.ExcelWriter(
        file_path, engine="openpyxl", mode="a", if_sheet_exists="replace"
    ) as writer:
        df_updated.to_excel(writer, sheet_name=sheet, index=False)

    print(
        f"{len(added_rows)} produit(s) ajouté(s) au fichier ({skipped_count} doublon(s) ignoré(s))."
    )
    print(f"Total des lignes dans la base : {len(df_updated)}")


def main():
    print("Récupération du catalogue via products.json...")
    products = fetch_all_shopify_products(PRODUCTS_JSON_URL)
    print(f"{len(products)} variante(s) extraite(s).")

    print("Insertion dans le fichier Excel...")
    append_catalog_to_excel(products, EXCEL_FILE, SHEET_NAME)


if __name__ == "__main__":
    main()