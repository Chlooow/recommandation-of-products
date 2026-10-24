"""Construit hair_product_2026.csv à partir du CSV prétraité.

Étapes : normalisation marques -> exclusion marques -> conversion USD->EUR ciblée
-> suppression non-capillaire -> catégories (3 niveaux, EN) -> texture / besoins
-> price_range -> export.  Toutes les règles sont en haut du fichier (config).
"""
from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------- CONFIG ---
INPUT = Path("/mnt/project/produits_cheveux_afro_preprocessed.csv")
OUT_DIR = Path("/mnt/user-data/outputs")
USD_TO_EUR = 0.8909  # BCE, 1 EUR = 1.1225 USD au 2 oct. 2026 (dernier jour ouvré avant le 3 oct.)
PRICE_AFFORDABLE_MAX = 15.0  # < 15 : affordable
PRICE_MIDRANGE_MAX = 35.0  # 15..35 : mid-range ; > 35 : luxury

EXCLUDED_BRANDS = {"ruka hair", "lufyra hair", "leidi hair", "pure iris"}
EXCLUDED_URL = r"rukahair\.|lufyra\.|leidihair\.|pureiris\."
# marques (clé normalisée) dont le prix est en USD
USD_BRANDS = {
    "cecred", "tph by taraji", "pattern beauty", "mielle organics", "the doux",
    "camille rose naturals", "innersense", "design essentials", "kinky curly",
    "olaplex", "moroccanoil", "amika", "keracare", "miche beauty", "as i am",
    "aphogee",
}
USD_URL = r"tropicisleliving\."  # Tropic Isle : marque saisie "Jamaican Black Castor Oil"
EUR_URL = r"douda|colorfulblack|magicafro"  # revendeurs EUR : jamais convertis
BRAND_ALIASES = {"as i am - born curly": "As I Am", "as i am": "As I Am"}

TEXTURE_MAP = {"crepus": "Kinky", "frises": "Curly", "boucles": "Wavy", "tous types": "All types"}
TEXTURE_ORDER = ["Kinky", "Curly", "Wavy", "All types"]


# ---------------------------------------------------------------- HELPERS ---
def norm(s: object) -> str:
    """Minuscule, sans accents, espaces compactés."""
    s = "" if pd.isna(s) else str(s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s.lower().replace("’", "'")).strip()


def rx(p: str) -> re.Pattern:
    return re.compile(p, re.I)


# ------------------------------------------------- NON-CAPILLAIRE (delete) ---
BODY_FACE = rx(r"corps|corporel|visage|\bface\b|facial|body\b|perfume|parfum|fragrance|huile essentielle|essential oil")
KEEP_GUMMIES = rx(r"gummies|gommes pour cheveux|gummy")
NON_HAIR = rx(
    r"sticker|autocollant|\bposters?\b|wall chart|cling\b|shelf sitter|glorifier|hero sign|"
    r"prescription pad|product labels|technical manual|swatch|card collection|carte postale|"
    r"postcard|cadeau offert|merchandising|tote|\bbags?\b|\bsacs?\b|duffle|cooler|stanley|"
    r"water bottle|bouteille d'eau|\bbol\b|\bbowl|whisk|crimper|measuring|apron|\bcapes?\b|"
    r"hoodie|sweat|pajama|pyjama|scarf|echarpe|visiere|chapeau|bucket hat|socks|tank top|"
    r"carry ?all|\brobe\b|chaussettes|\blivre\b|donation|shipinsure|package protection|ordre de neutralite|soutien aux technologies|complexe k|make your own|pot 1000|\bcap\b|\blash|lashbond|\bbrows?\b|necklace|bijoux|\bpins?\b|enamel|candle|bougie|soap|savon|body (lotion|wash|scrub|souffle|butter)|"
    r"hand (lotion|wash|cream)|lip (balm)|baume a levres|eau de parfum|ponytail|\bwig|perruque|"
    r"braid-it|meche a tresser|durag|head ?wrap|bonnet|bandeau|cagoule|doublure|scrunchie|headband|"
    r"serre-tete|\bcombs?\b|peigne|\bbrush|brosse|dryer|seche-cheveux|flat iron|steamer|dermaroller|"
    r"loofah|mitten|applicator|replacement pump|pompe|cotons|mica |sel d'epsom|sel rose|poudre de "
    r"(baobab|curcuma|hibiscus|ashwagandha|pepins)|feuilles de lalo|poudre de lalo|gelules|complement alimentaire|"
    r"supplement|hair vitamins|serum a la vitamine|vitamine c|(detox|herbal|growth) tea|nettoyant visage|"
    r"skincare|argile|rhassoul|eau florale|glycerine|"
    r"lavande|diagnostic|dry exfoliating body|color purity|balayage lightener board|color mixing|"
    r"hair color tube|clean developer|true color shades|pure brilliance powder|glass cleaner|"
    r"museum|bicycle|pochette mystere|compose ta trousse|coffret enfant|fabrique a cosmetiques|"
    r"premieres tambouilles|zinc pca|bronzage|brumes d'ambiance|liniment|duo anti|routine corps|"
    r"routine visage|routine anti-imperfections|in&out|fula powder|trousse transparente|flacon de"
)
HAIR_WORDS = rx(
    r"cheveu|capillaire|hair|boucle|curl|crepu|frise|shampo|conditioner|conditionneur|"
    r"apres-shampo|scalp|cuir chevelu|coil|kink|locks?\b|braid|tresse|pousse|edge|lisiere"
)

# ----------------------------------------------------------- CATEGORIES ---
# (cat1, cat2, cat3, regex sur le nom normalisé) — ordre = priorité
GUMMY = ("Accessories & Other", "Supplements", "Gummies", KEEP_GUMMIES)

SET_RX = rx(
    r"\b(set|kit|routine|duo|trio|pack|coffret|trousse|box|ensemble|bundle|ceremony|"
    r"collection|lot de|offre groupee|gamme|cure|regimen|system|paquet|starter|minis|packettes?)\b|essentials\b|\d-step"
)
SET_EXCL = rx(r"set foam|twist (and|&) set|set lotion|setting|sculpting|wave lock|set it|sets? it\b|hair ?food")

RULES: list[tuple[str, str, str, re.Pattern]] = [
    # --- chimie / couleur
    ("Care", "Chemical Treatment", "Relaxer / Texturizer", rx(r"relaxer|texturizer|assouplissant|rearranger|neutralizer|permanent wave|wave booster")),
    ("Care", "Chemical Treatment", "Hair color / Lightener", rx(r"curl color|color depositing|hair color|hair dye|temporary color|couleur des boucles|decolor|bleach|lightener|developer|teinture")),
    # --- Cleansing (co-wash, gommage)
    ("Cleansing", "Co-wash", "Co-wash", rx(r"co-?wash|cleansing conditioner|conditioning cleanser")),
    ("Cleansing", "Scalp care", "Scalp scrub", rx(r"gommage|exfoli|scalp scrub|scrub")),
    # --- protection thermique / démêlant / leave-in
    ("Styling", "Spray", "Heat protectant", rx(r"heat|thermal|chaleur")),
    ("Styling", "Spray", "Detangling spray", rx(r"(detangl|demel)\w*.*(spray|mist|brum|primer|lotion)|spray demelant|primer")),
    ("Care", "Leave-in", "Leave-in spray", rx(r"leave-?in.*(spray|mist)|(spray|mist).*leave-?in")),
    ("Care", "Leave-in", "Leave-in cream / milk", rx(r"leave-?in|sans rincage|lait capillaire|hair milk|eau d'|eau de (coco|riz|romarin|oignon)|bond water|\bwater\b$")),
    # --- conditioner (avant shampoo : "apres-shampooing")
    ("Care", "Conditioner", "Detangling conditioner", rx(r"(conditioner|conditionneur|apres-? ?shampo\w*|rinse).*(detangl|demel)|(detangl|demel).*(conditioner|conditionneur|apres)")),
    ("Care", "Conditioner", "Rinse-out conditioner", rx(r"conditioner|conditionneur|apres-? ?shampo\w*|rinse|conditionnant|assouplissant")),
    # --- shampoo
    ("Cleansing", "Shampoo", "Dry shampoo", rx(r"dry shampoo|shampooing sec")),
    ("Cleansing", "Shampoo", "Solid shampoo", rx(r"shampoing solide|shampoo bar")),
    ("Cleansing", "Shampoo", "Clarifying", rx(r"(?=.*(?:shampo|cleanser|nettoyant|hairbath|hair bath|gel lavant|lotion moussante|\\bwash\\b))(clarif|purif|detox)")),
    ("Cleansing", "Shampoo", "Color-care shampoo", rx(r"(?=.*(?:shampo|cleanser|nettoyant|hairbath|hair bath|gel lavant|lotion moussante|\\bwash\\b))(brass|toning|purple|color)")),
    ("Cleansing", "Shampoo", "Sulfate-free", rx(r"(?=.*(?:shampo|cleanser|nettoyant|hairbath|hair bath|gel lavant|lotion moussante|\\bwash\\b))sulfate|sans sulf")),
    ("Cleansing", "Shampoo", "Moisturizing shampoo", rx(r"(?=.*(?:shampo|cleanser|nettoyant|hairbath|hair bath|gel lavant|lotion moussante|\\bwash\\b))(hydrat|moistur|nourri|doux|gentle|cream|creme)")),
    ("Cleansing", "Shampoo", "Standard shampoo", rx(r"shampo\w*|\bcleanser|nettoyant|hairbath|hair bath|\bwash\b|gel lavant|lotion moussante")),
    # --- styling : edge / gel / mousse
    ("Styling", "Edge control", "Edge control", rx(r"edge|lisiere|laid")),
    ("Styling", "Gel", "Curl gel / Jelly", rx(r"gel(ee)?\b.*(boucl|curl)|(boucl|curl).*gel|jelly|gelee|gel bouclant|gel-creme")),
    ("Styling", "Gel", "Styling gel", rx(r"\bgel\b|eco styl|gel coiffant")),
    ("Styling", "Mousse / Foam", "Wrap foam / lotion", rx(r"wrap")),
    ("Styling", "Mousse / Foam", "Curl mousse", rx(r"mousse|\bfoam")),
    # --- soins ciblés
    ("Care", "Oil / Serum / Butter", "Growth serum", rx(r"(growth|pousse|croissance|antichute|anti-chute|regrowth)|hair booster|elixir de croissance")),
    ("Care", "Oil / Serum / Butter", "Scalp treatment / oil", rx(r"scalp (oil|serum|treatment)|huile (pour le )?cuir")),
    ("Care", "Mask / Treatment", "Bond repair", rx(r"(mask|masque|treatment|soin).*(bond|repair|reparat)|(bond|repair|reparat)\w*.*(mask|masque|treatment|soin)|bond (multiplier|perfector|smoother)|reconstructor|restructuri")),
    ("Care", "Mask / Treatment", "Protein treatment", rx(r"(mask|masque|treatment|soin|booster).*(protein|proteine|keratin|kerat)|protein|proteine")),
    ("Care", "Mask / Treatment", "Deep conditioner / Mask", rx(r"mask|masque|deep (conditioning|conditioner|treatment)|hot oil|pre-?poo|bain d'huile|soin capillaire|soin nourrissant|treatment|hydratation (en profondeur|intense)")),
    # --- styling : cires / poudres
    ("Styling", "Wax / Pomade / Clay", "Texture powder", rx(r"powder|poudre|texture clay|\bclay\b")),
    ("Styling", "Wax / Pomade / Clay", "Wax / Pomade", rx(r"wax|\bcire\b|pomade|paste|\bpate\b|gloss pomade")),
    # --- spray (fragrance, hairspray, texturizing)
    ("Styling", "Spray", "Hair fragrance", rx(r"perfume|parfum|fragrance")),
    ("Styling", "Spray", "Hairspray / Hold spray", rx(r"hairspray|hair spray|hold spray|finishing spray|shape set")),
    ("Styling", "Spray", "Refresh / Texturizing spray", rx(r"refresh|texturi|sea salt|spritz|brumisateur|\bmist\b|\bbrume|spray")),
    # --- huiles / beurres / sérums
    ("Care", "Oil / Serum / Butter", "Whipped butter", rx(r"chantilly|whipped")),
    ("Care", "Oil / Serum / Butter", "Hair butter", rx(r"butter|beurre|butta\b|ghee")),
    ("Care", "Oil / Serum / Butter", "Balm / Sealant", rx(r"baume|balm|seal|sealant|silken")),
    ("Care", "Oil / Serum / Butter", "Shine / Gloss serum", rx(r"shine|sheen|brillance|gloss")),
    ("Care", "Oil / Serum / Butter", "Serum", rx(r"serum|elixir")),
    ("Care", "Oil / Serum / Butter", "Hair oil", rx(r"\boil\b|huile|castor|batana|ricin|oils\b|macerat")),
    # --- mots résiduels de soin
    ("Care", "Mask / Treatment", "Bond repair", rx(r"\bbond\b|\brepair|restor|n[o°º]\.? ?[0-9]\b")),
    ("Care", "Mask / Treatment", "Strengthening treatment", rx(r"strengthen|fortifi|strength")),
    # --- crèmes de coiffage
    ("Styling", "Cream", "Curl custard", rx(r"custard|pudding")),
    ("Styling", "Cream", "Twist-out cream", rx(r"twist|twisting|puff|coil")),
    ("Styling", "Cream", "Smoothing / Blowout cream", rx(r"smooth|blow ?dry|lissant|silk press|straight")),
    ("Styling", "Cream", "Curl defining cream", rx(r"defin\w*|bouclant|curl (cream|enhanc|activ|smoothie|souffle|potion)|activateur|souffle|smoothie|potion|sculpteur|embellisseur")),
    ("Care", "Leave-in", "Leave-in cream / milk", rx(r"moisturizer|moisturising|creme hydratante|hydrating cream|daily moisture|lait hydratant|lait unifiant|hydratant|lotion hydratante")),
    ("Styling", "Cream", "Styling lotion / milk", rx(r"lotion|lait coiffant|styling milk|milk\b")),
    ("Styling", "Cream", "Styling cream", rx(r"cream|creme|styler|styling|stylers|coiffant|setting|hold")),
]

# type_product source -> catégories (fallback si le nom ne suffit pas)
TYPE_FALLBACK = {
    "shampoing": ("Cleansing", "Shampoo", "Standard shampoo"),
    "apres-shampoing": ("Care", "Conditioner", "Rinse-out conditioner"),
    "creme coiffante": ("Styling", "Cream", "Styling cream"),
    "huile": ("Care", "Oil / Serum / Butter", "Hair oil"),
    "gel coiffant": ("Styling", "Gel", "Styling gel"),
    "masque": ("Care", "Mask / Treatment", "Deep conditioner / Mask"),
    "spray": ("Styling", "Spray", "Refresh / Texturizing spray"),
    "beurre": ("Care", "Oil / Serum / Butter", "Hair butter"),
    "leave-in": ("Care", "Leave-in", "Leave-in cream / milk"),
    "serum": ("Care", "Oil / Serum / Butter", "Serum"),
    "mousse": ("Styling", "Mousse / Foam", "Curl mousse"),
    "soin cuir chevelu": ("Cleansing", "Scalp care", "Scalp scrub"),
    "co-wash": ("Cleansing", "Co-wash", "Co-wash"),
    "edge control": ("Styling", "Edge control", "Edge control"),
    "lait coiffant": ("Styling", "Cream", "Styling lotion / milk"),
    "creme hydratante": ("Care", "Leave-in", "Leave-in cream / milk"),
}
# fallback sur le début de la description (mots-clés produit génériques)
DESC_FALLBACK = [
    ("Cleansing", "Shampoo", "Standard shampoo", rx(r"^.{0,200}?(shampoo|shampooing)")),
    ("Care", "Conditioner", "Rinse-out conditioner", rx(r"^.{0,200}?(conditioner|apres-shampoing)")),
    ("Care", "Mask / Treatment", "Deep conditioner / Mask", rx(r"^.{0,200}?(mask|masque|treatment)")),
    ("Care", "Leave-in", "Leave-in cream / milk", rx(r"^.{0,200}?(leave-in|lait)")),
    ("Care", "Oil / Serum / Butter", "Hair oil", rx(r"^.{0,200}?(oil|huile)")),
    ("Styling", "Cream", "Styling cream", rx(r"^.{0,200}?(cream|creme|gel|mousse|define|definition)")),
]

SET_CAT2 = [
    ("Mini / Travel", rx(r"mini|travel|voyage|sample|echantillon|discovery|decouverte|trial|starter")),
    ("Duo / Trio", rx(r"\b(duo|trio)\b|lot de|offre groupee|bundle|2 pack|set of 2")),
    ("Routine", rx(r".*")),
]
SET_CAT3 = [
    ("Wash day kit", rx(r"wash day|shampo.*condition|shampoo \+|hairbath|ceremony")),
    ("Growth set", rx(r"pousse|croissance|growth|antichute|hair ?boost")),
    ("Repair set", rx(r"repair|bond|reconstruct|restor|damage|abim")),
    ("Curl routine", rx(r"boucl|curl|ondul|wavy|friz|frise|crepu|kink|coil|definition")),
    ("General set", rx(r".*")),
]

# --------------------------------------------------- BESOINS / TEXTURES ---
NEEDS_RX = {
    "dry": rx(r"\bdry\b|dryness|sec\b|secs\b|seche|dessech|moisture|moisturi|hydrat"),
    "damaged": rx(r"damag|abim|repair|repar|restor|heat damage|chemically"),
    "colored": rx(r"color|colour|colore|teint|decolor|bleach|highlight|dye"),
    "frizzy": rx(r"frizz|frisotti|anti-?frisottis|smooth"),
    "breakage": rx(r"breakage|casse\b|cassant|fragile|strengthen|fortifi|brittle"),
    "thinning": rx(r"thinning|hair loss|chute|growth|pousse|croissance|regrowth|alopec|antichute|densit"),
    "scalp issues": rx(r"dandruff|pellicule|itch|demangeaison|flak|scalp|cuir chevelu|gratouille|sensitive scalp"),
    "fine / low volume": rx(r"fine hair|cheveux fins|\bfins\b|volumi|volume|thicken|limp|flat hair"),
    "curl definition": rx(r"curl definition|defin\w* (des )?(boucles|curls)|boucles definies|curl pattern|spring|definition"),
    "oily": rx(r"oily|gras|sebum|greasy|excess oil|purif"),
}
NEEDS_ORDER = list(NEEDS_RX)
SRC_NEEDS = {"secs/abimes": ["dry", "damaged"], "fins": ["fine / low volume"]}
TEXTURE_RX = {
    "Kinky": rx(r"kink|coil|4[abc]\b|4a|4b|4c|crepu|afro|type 4|type4|natural hair"),
    "Curly": rx(r"curl|3[abc]\b|boucl|frise|type 3|type3|ringlet"),
    "Wavy": rx(r"wav|2[abc]\b|ondul|type 2|type2"),
}
ALL_TYPES_RX = rx(r"all hair types|all (curl|hair) |every hair type|tous (types|les types)|tout type|toutes? (les )?textures|all textures|all types")


# ------------------------------------------------------------- PIPELINE ---
def canonical_brand(b: object) -> str:
    key = norm(b)
    if key in BRAND_ALIASES:
        return BRAND_ALIASES[key]
    return str(b).strip() if not pd.isna(b) else ""


def classify_set(name_n: str) -> tuple[str, str, str]:
    c2 = next(c for c, r in SET_CAT2 if r.search(name_n))
    c3 = next(c for c, r in SET_CAT3 if r.search(name_n))
    return "Sets & Kits", c2, c3


def classify(name: str, type_src: str, desc: str, cat_src: str) -> tuple[str, str, str]:
    n = norm(name)
    t = norm(type_src)
    d = norm(desc)
    if KEEP_GUMMIES.search(n):
        return GUMMY[:3]
    if SET_RX.search(n) and not SET_EXCL.search(n):
        # "cure" / "ceremony" seuls : vrai set uniquement si pas de produit unitaire évident
        return classify_set(n)
    for c1, c2, c3, r in RULES:
        if r.search(n):
            return c1, c2, c3
    if t in TYPE_FALLBACK:
        return TYPE_FALLBACK[t]
    for c1, c2, c3, r in DESC_FALLBACK:
        if r.search(d):
            return c1, c2, c3
    return "Unclassified", "Unclassified", "Unclassified"


def derive_texture(src: object, name: str, desc: str) -> str:
    found: list[str] = []
    if not pd.isna(src):
        for part in re.split(r"[;,]", str(src)):
            v = TEXTURE_MAP.get(norm(part))
            if v and v not in found:
                found.append(v)
    if not found:
        txt = norm(f"{name} {desc}")
        if ALL_TYPES_RX.search(txt):
            return "All types"
        found = [k for k, r in TEXTURE_RX.items() if r.search(txt)]
    if "All types" in found and len(found) > 1:
        found = ["All types"]
    return "; ".join(sorted(found, key=TEXTURE_ORDER.index))


def derive_needs(src: object, name: str, desc: str) -> str:
    found: set[str] = set()
    if not pd.isna(src):
        for part in re.split(r"[;,]", str(src)):
            found.update(SRC_NEEDS.get(norm(part), []))
    txt = norm(f"{name} {str(desc)[:500] if not pd.isna(desc) else ''}")
    for k, r in NEEDS_RX.items():
        if r.search(txt):
            found.add(k)
    return "; ".join(k for k in NEEDS_ORDER if k in found)


def price_range(p: float) -> str:
    if p < PRICE_AFFORDABLE_MAX:
        return "affordable"
    return "mid-range" if p <= PRICE_MIDRANGE_MAX else "luxury"


def main() -> None:
    df = pd.read_csv(INPUT, encoding="utf-8-sig")
    df.columns = [c.lstrip("\ufeff") for c in df.columns]
    n0 = len(df)
    log: dict[str, object] = {"rows_input": n0}

    # 1. marques
    df["brand_key"] = df["brand"].map(norm)
    df["brand"] = df["brand"].map(canonical_brand)
    df["brand_key"] = df["brand"].map(norm)
    excl = df["brand_key"].isin(EXCLUDED_BRANDS) | df["product_url"].fillna("").str.contains(EXCLUDED_URL, case=False)
    log["rows_excluded_brands"] = int(excl.sum())
    df = df[~excl].copy()

    # 2. conversion
    url = df["product_url"].fillna("")
    is_eur_site = url.str.contains(EUR_URL, case=False)
    is_usd = (df["brand_key"].isin(USD_BRANDS) | url.str.contains(USD_URL, case=False)) & ~is_eur_site
    df["price"] = df["price_eur"].where(~is_usd, df["price_eur"] * USD_TO_EUR).round(2)
    log["rows_converted"] = int(is_usd.sum())
    log["rows_usd_brand_but_eur_site"] = int((df["brand_key"].isin(USD_BRANDS) & is_eur_site).sum())

    # 3. non-capillaire
    name_n = df["name"].map(norm)
    desc_n = df["description"].map(norm)
    is_gummy = name_n.str.contains(KEEP_GUMMIES)
    body_no_hair = name_n.str.contains(BODY_FACE) & ~name_n.str.contains(HAIR_WORDS)
    hair_override = name_n.str.contains(r"shampo|conditioner|conditionneur|apres-? ?shampo|masque|\bmask\b")
    non_hair = (name_n.str.contains(NON_HAIR) | body_no_hair) & ~is_gummy & ~hair_override
    # produits sans aucun mot capillaire ni nom de produit capillaire reconnu
    no_hair_signal = ~(name_n + " " + desc_n.str[:400]).str.contains(HAIR_WORDS) & (df["brand_key"] == "waam")
    removed = df[non_hair | no_hair_signal].copy()
    df = df[~(non_hair | no_hair_signal)].copy()
    log["rows_removed_non_hair"] = len(removed)

    # 4. catégories
    cats = [classify(n, t, d, c) for n, t, d, c in zip(df["name"], df["type_product"], df["description"], df["category_product"])]
    df[["Category1_product", "Category2_product", "Category3_product"]] = pd.DataFrame(cats, index=df.index)

    # 5. texture / besoins / gamme de prix
    df["hair_texture"] = [derive_texture(s, n, d if not pd.isna(d) else "") for s, n, d in zip(df["hair_texture"], df["name"], df["description"])]
    df["hair_needs"] = [derive_needs(s, n, d) for s, n, d in zip(df["hair_needs"], df["name"], df["description"])]
    df["price_range"] = df["price"].map(price_range)

    cols = ["name", "brand", "price", "price_range", "Category1_product", "Category2_product",
            "Category3_product", "hair_texture", "hair_needs", "product_url", "image_url", "description"]
    out = df[cols]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_DIR / "hair_product_2026.csv", index=False, encoding="utf-8-sig")
    removed[["name", "brand", "price", "product_url"]].to_csv(OUT_DIR / "hair_product_2026_removed.csv", index=False, encoding="utf-8-sig")
    log["rows_output"] = len(out)
    for k, v in log.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    sys.exit(main())
