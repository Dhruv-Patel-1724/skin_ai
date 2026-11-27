"""Face-mask catalogue (data/products.csv) + recommender. Client records stay in data/records.csv."""
import base64
import io
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "products.csv"
ASSETS = ROOT / "assets" / "masks"
COLS = ["id", "name", "brand", "image", "description", "ingredients", "how_to_use", "price_inr", "mrp_inr",
        "rating", "review_count", "bought_text", "skin_types", "concerns", "avoid_types",
        "harsh", "buy_url", "top_review", "is_sample"]


def load_products() -> pd.DataFrame:
    if not CSV.exists():
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(CSV, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    for c in COLS:
        if c not in df.columns:
            df[c] = ""
    return df[COLS]


def save_products(df: pd.DataFrame) -> None:
    CSV.parent.mkdir(parents=True, exist_ok=True)
    df.reindex(columns=COLS, fill_value="").to_csv(CSV, index=False, encoding="utf-8-sig")


def _tags(s) -> set:
    return {t.strip().lower() for t in str(s).replace(",", ";").split(";") if t.strip()}


def _num(v, default=0.0) -> float:
    try:
        return float(str(v).replace(",", "").strip())
    except ValueError:
        return default


def image_for(p):
    """URL, local file in assets/masks/, or None."""
    img = str(p["image"]).strip()
    if img.lower().startswith("http"):
        return img
    for cand in (ASSETS / img if img else None, ASSETS / "placeholder.png"):
        if cand is not None and cand.exists() and cand.is_file():
            return str(cand)
    return None


def concerns_of(res) -> set:
    c = set()
    if res.pimple_count > 0:
        c.add("pimple")
    if res.acne_count > 0:
        c.add("acne")
    if res.skin_type == "dry":
        c.add("dryness")
    return c


WHY = {"pimple": "Soothes red, inflamed pimples",
       "acne": "Helps with blackheads / whiteheads",
       "dryness": "Boosts hydration for dry skin"}


def recommend(res, df: pd.DataFrame, k: int = 3):
    """-> [(product_row, [reasons])] best first. Uses skin type + acne + pimple result."""
    stype, concerns = res.skin_type, concerns_of(res)
    out = []
    for _, p in df.iterrows():
        if not str(p["name"]).strip():
            continue
        types, cons, avoid = _tags(p["skin_types"]), _tags(p["concerns"]), _tags(p["avoid_types"])
        if stype in avoid:
            continue
        if res.level == "Severe" and str(p["harsh"]).strip().lower() in ("1", "yes", "true"):
            continue                                            # no strong actives on heavy breakouts
        score, why = 0.0, []
        if stype in types or "all" in types:
            score += 3
            why.append(f"Suits {stype} skin")
        elif stype == "combination" and types & {"oily", "normal"}:
            score += 1
            why.append("Works on parts of combination skin")
        for c in ("pimple", "acne", "dryness"):
            if c in concerns and c in cons:
                score += 2
                why.append(WHY[c])
        score += _num(p["rating"]) * 0.1                         # small tie-break by rating
        if why:
            out.append((score, p, why))
    out.sort(key=lambda x: -x[0])
    return [(p, why) for _, p, why in out[:k]]


def save_photo(pid: str, fileobj) -> str:
    """Save an uploaded photo as assets/masks/<pid>.jpg and point the product's `image` cell to it."""
    from PIL import Image, ImageOps
    ASSETS.mkdir(parents=True, exist_ok=True)
    im = ImageOps.exif_transpose(Image.open(fileobj)).convert("RGB")
    im.thumbnail((800, 800))
    name = f"{pid}.jpg"
    im.save(ASSETS / name, quality=90)
    df = load_products()
    df.loc[df["id"] == pid, "image"] = name
    save_products(df)
    return name


@lru_cache(maxsize=64)
def _data_uri(path: str, mtime: float) -> str:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im.thumbnail((520, 520))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def image_src(p) -> str:
    """Value for <img src=...>: https URL as is, local file embedded as a small data-URI."""
    path = image_for(p)
    if not path:
        return ""
    if path.lower().startswith("http"):
        return path
    return _data_uri(path, Path(path).stat().st_mtime)
