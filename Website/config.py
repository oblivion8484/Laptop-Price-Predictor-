"""Shared settings, input parsing and feature engineering (used by training AND recommendation)."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATASET_FILE = "laptop_price.csv"                     # change here, or: python train_model.py other.csv
MODEL_PATH = BASE_DIR / "model.joblib"
SCORES_PATH = BASE_DIR / "scores.csv"

TARGET = "Price_rupee"
PREDICT_COLUMNS = ["Company", "TypeName", "Inches", "ScreenResolution", "Cpu",
                   "Ram", "Memory", "Gpu", "OpSys", "Weight"]   # Product/laptop_ID are not model features
REQUIRED_COLUMNS = PREDICT_COLUMNS + [TARGET]
NUM_FEATURES = ["inches", "ram_gb", "weight_kg", "res_w", "res_h", "touch", "ips",
                "cpu_ghz", "ssd_gb", "hdd_gb", "other_gb"]
CAT_FEATURES = ["company", "typename", "opsys", "cpu_brand", "cpu_family", "gpu_brand", "gpu_model"]

RANDOM_STATE = 42
TEST_SIZE = 0.2
MIN_FIELDS_FOR_PREDICTION = 3     # specified model-relevant fields needed to attempt a price estimate
MIN_SIMILARITY = 0.60             # below this a laptop is not considered a suitable match
TOP_N = 3

MISSING = {"", "na", "n/a", "nan", "none", "null", "-", "--"}


def is_missing(v):
    return v is None or bool(pd.isna(v)) or str(v).strip().lower() in MISSING


def norm(v):
    s = re.sub(r"\s+", " ", str(v).lower().strip())
    s = re.sub(r"(\d)\s+(ghz|gb|tb|kg|g|mhz)\b", r"\1\2", s)
    return re.sub(r"(?<=\d)\s*[x\u00d7]\s*(?=\d)", "x", s)


def _num(v):
    if is_missing(v):
        return np.nan
    m = re.search(r"\d+(?:\.\d+)?", norm(v))
    return float(m.group()) if m else np.nan


def parse_weight(v):
    x = _num(v)
    if np.isnan(x):
        return x
    s = norm(v)
    if re.search(r"lb|pound", s):
        return x * 0.4536
    if re.search(r"\dg\b", s):
        return x / 1000
    return x


def parse_memory(v):
    """-> (ssd_gb, hdd_gb, other_gb, storage types); all NaN/'' when no size can be read."""
    nan4 = (np.nan, np.nan, np.nan, "")
    if is_missing(v):
        return nan4
    ssd = hdd = oth = 0.0
    types = []
    for part in re.split(r"\+|,|&|\band\b", norm(v)):
        m = re.search(r"(\d+(?:\.\d+)?)\s*(tb|gb)?", part)
        if not m:
            continue
        gb = float(m.group(1)) * (1000 if m.group(2) == "tb" else 1)
        if "ssd" in part:
            ssd += gb; types.append("ssd")
        elif "hdd" in part or "hard" in part:
            hdd += gb; types.append("hdd")
        else:
            oth += gb
            if "hybrid" in part: types.append("hybrid")
            elif "flash" in part: types.append("flash")
    if ssd + hdd + oth == 0:
        return nan4
    return ssd, hdd, oth, " ".join(sorted(set(types)))


def parse_res(v):
    if is_missing(v):
        return (np.nan,) * 4
    s = norm(v)
    m = re.search(r"(\d{3,4})x(\d{3,4})", s)
    w, h = (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)
    return w, h, float("touch" in s), float("ips" in s)


def parse_cpu(v):
    if is_missing(v):
        return "unknown", "unknown", np.nan
    s = norm(v)
    toks = [t for t in s.split() if not t.endswith("ghz")]
    fam = " ".join(t for t in toks[1:3] if not re.fullmatch(r"\d+[a-z]*", t)) or "unknown"
    m = re.search(r"(\d+(?:\.\d+)?)ghz", s)
    return (toks[0] if toks else "unknown"), fam, (float(m.group(1)) if m else np.nan)


def parse_gpu(v):
    if is_missing(v):
        return "unknown", "unknown"
    toks = norm(v).split()
    return toks[0], " ".join(toks[1:]) or "unknown"


def parse_specs(df):
    """Raw laptop columns -> engineered numeric / categorical / text columns (tolerates missing columns)."""
    col = lambda c: df[c] if c in df.columns else pd.Series(np.nan, index=df.index, dtype=object)
    cat = lambda c: col(c).map(lambda v: "unknown" if is_missing(v) else norm(v))
    txt = lambda c: col(c).map(lambda v: "" if is_missing(v) else norm(v))
    frame = lambda s, cols: pd.DataFrame(s.tolist(), columns=cols, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["inches"] = col("Inches").map(_num)
    out["ram_gb"] = col("Ram").map(_num)
    out["weight_kg"] = col("Weight").map(parse_weight)
    out = pd.concat([out,
                     frame(col("ScreenResolution").map(parse_res), ["res_w", "res_h", "touch", "ips"]),
                     frame(col("Memory").map(parse_memory), ["ssd_gb", "hdd_gb", "other_gb", "storage_types"]),
                     frame(col("Cpu").map(parse_cpu), ["cpu_brand", "cpu_family", "cpu_ghz"]),
                     frame(col("Gpu").map(parse_gpu), ["gpu_brand", "gpu_model"])], axis=1)
    out["storage_gb"] = out["ssd_gb"] + out["hdd_gb"] + out["other_gb"]
    out["company"], out["typename"], out["opsys"] = cat("Company"), cat("TypeName"), cat("OpSys")
    out["cpu_text"], out["gpu_text"] = txt("Cpu"), txt("Gpu")
    out["res_text"], out["product_text"] = txt("ScreenResolution"), txt("Product")
    for c in NUM_FEATURES + ["storage_gb"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def load_dataset(filename):
    path = BASE_DIR / filename
    if not path.exists():
        sys.exit(f"ERROR: dataset not found: {path}\nPut the CSV next to the scripts or edit DATASET_FILE in config.py.")
    try:
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="cp1252")
    except Exception as e:
        sys.exit(f"ERROR: could not read {path}: {e}")
    df.columns = df.columns.str.strip()
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: dataset schema incompatible. Missing columns: {missing}\nRequired: {REQUIRED_COLUMNS}")
    return df


def clean(df):
    """Shared cleaning. Returns (clean_df, list of human-readable notes)."""
    df, notes = df.copy(), []
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    price = df[TARGET]
    if not pd.api.types.is_numeric_dtype(price):
        price = price.astype(str).str.replace(r"[^\d.]", "", regex=True)
    df[TARGET] = pd.to_numeric(price, errors="coerce")

    n = len(df); df = df[df[TARGET] > 0]
    if n - len(df): notes.append(f"Removed {n - len(df)} rows with missing/non-positive price")
    n = len(df); df = df.drop_duplicates(subset=[c for c in df.columns if c != "laptop_ID"])
    if n - len(df): notes.append(f"Removed {n - len(df)} duplicate rows (ignoring laptop_ID)")
    S = parse_specs(df)
    bad = (S[["inches", "ram_gb", "weight_kg"]] <= 0).any(axis=1).to_numpy()
    if bad.sum(): notes.append(f"Removed {int(bad.sum())} rows with non-positive Inches/Ram/Weight")
    df = df[~bad].reset_index(drop=True)
    na = parse_specs(df)[NUM_FEATURES].isna().sum()
    na = na[na > 0]
    if len(na):
        notes.append("Unparseable/missing numeric values (median-imputed in the model): "
                     + ", ".join(f"{k}={v}" for k, v in na.items()))
    return df, notes
