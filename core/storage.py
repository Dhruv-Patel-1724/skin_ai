"""CSV storage for all scan records (data/records.csv)."""
import csv
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
IMG_DIR = DATA_DIR / "images"
CSV_PATH = DATA_DIR / "records.csv"

FIELDS = [
    "id", "timestamp", "name", "age", "gender", "phone", "email", "source",
    "skin_type", "confidence", "oily_pct", "dry_pct", "normal_pct",
    "acne_count", "acne_pct", "pimple_count", "pimple_pct", "total_lesions",
    "acne_share_pct", "pimple_share_pct", "acne_level", "image_quality", "user_skin_type",
    "recommended_ids",
]
_lock = threading.Lock()


def _safe(v) -> str:
    """Prevent CSV/Excel formula injection."""
    s = "" if v is None else str(v).strip()
    return "'" + s if s[:1] in ("=", "+", "-", "@") else s


def _ensure_schema():
    """If an older records.csv has fewer columns, upgrade it in place (nothing is lost)."""
    if CSV_PATH.exists():
        df = load_records()
        if list(df.columns) != FIELDS:
            _write(df.reindex(columns=FIELDS, fill_value=""))


def save_record(rec: dict) -> str:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with _lock:
        _ensure_schema()
    rid = uuid.uuid4().hex[:10]
    row = {f: "" for f in FIELDS}
    for k, v in rec.items():
        if k in row:
            row[k] = _safe(v)
    row["id"] = rid
    row["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row["phone"] = re.sub(r"\D", "", str(rec.get("phone", "")))
    with _lock:
        new = not CSV_PATH.exists()
        with open(CSV_PATH, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
    return rid


def load_records() -> pd.DataFrame:
    if not CSV_PATH.exists():
        return pd.DataFrame(columns=FIELDS)
    return pd.read_csv(CSV_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def _write(df: pd.DataFrame):
    df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")


def update_record(rid: str, updates: dict) -> bool:
    with _lock:
        df = load_records()
        m = df["id"] == rid
        if not m.any():
            return False
        for k, v in updates.items():
            if k in df.columns:
                df.loc[m, k] = _safe(v)
        _write(df)
    return True


def delete_record(rid: str) -> bool:
    with _lock:
        df = load_records()
        keep = df[df["id"] != rid]
        if len(keep) == len(df):
            return False
        _write(keep)
        p = IMG_DIR / f"{rid}.jpg"
        if p.exists():
            p.unlink()
    return True


def save_image(rid: str, bgr) -> None:
    import cv2
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(IMG_DIR / f"{rid}.jpg"), bgr)
