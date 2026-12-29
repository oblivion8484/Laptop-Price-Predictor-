import re
import sys
from urllib.parse import quote_plus

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import OneHotEncoder

import config as C

FIELDS = ["Company", "Product", "TypeName", "Inches", "ScreenResolution", "Cpu",
          "Ram", "Memory", "Gpu", "OpSys", "Weight"]
WEIGHTS = {"Company": 1.0, "Product": 2.0, "TypeName": 1.0, "Inches": 1.0, "ScreenResolution": 1.0,
           "Cpu": 1.5, "Ram": 1.5, "Memory": 1.5, "StorageType": 0.5, "Gpu": 1.5, "OpSys": 1.0, "Weight": 1.0}
SHOW_PRICE = "Price_rupee"
TOKEN = r"[a-z0-9.\-]+"


def heading(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


# ---------- loading ----------
def load_all():
    if not C.MODEL_PATH.exists():
        sys.exit(f"ERROR: {C.MODEL_PATH} not found. Run 'python train_model.py' first.")
    art = joblib.load(C.MODEL_PATH)
    raw = C.load_dataset(art["dataset_file"])
    if len(raw) != art["raw_rows"]:
        print(f"WARNING: dataset has {len(raw)} rows but the model was trained on {art['raw_rows']}. "
              "Re-run train_model.py to retrain.")
    df, _ = C.clean(raw)
    return art, df


# ---------- input handling ----------
def parse_budget(v):
    if C.is_missing(v):
        return None
    s = re.sub(r"[,\s]|rs\.?|inr|rupees", "", str(v).lower())
    m = re.search(r"(\d+(?:\.\d+)?)(k|lakhs?|lacs?|l)?", s)
    if not m:
        return None
    mult = {"k": 1e3, "l": 1e5}.get((m.group(2) or "")[:1], 1)
    return float(m.group(1)) * mult or None


def collect_inputs():
    print("Enter laptop specifications. Type NA or press Enter to skip any field.\n")
    raw = {}
    try:
        for f in FIELDS:
            raw[f] = input(f"{f}: ")
        raw["Budget"] = input("Maximum budget (INR): ")
    except (EOFError, KeyboardInterrupt):
        sys.exit("\nInput cancelled.")
    return raw


def clean_inputs(raw):
    spec, warns = {}, []
    for f in FIELDS:
        v = raw.get(f)
        if C.is_missing(v):
            continue
        s = C.norm(v)
        if f in ("Ram", "Inches", "Weight"):
            x = C.parse_weight(s) if f == "Weight" else C._num(s)
            if np.isnan(x) or x <= 0:
                warns.append(f"Could not read a valid number for {f} ('{v}'); ignored.")
                continue
            spec[f] = {"Ram": f"{x:g}GB", "Weight": f"{x:g}kg", "Inches": x}[f]
        elif f == "Memory":
            if np.isnan(C.parse_memory(s)[0]):
                warns.append(f"Could not read a storage size from Memory ('{v}'); ignored.")
                continue
            spec[f] = s.upper()
        else:
            spec[f] = s
    budget = parse_budget(raw.get("Budget"))
    if not C.is_missing(raw.get("Budget")) and budget is None:
        warns.append(f"Could not read the budget ('{raw['Budget']}'); ignored.")
    return spec, budget, warns


# ---------- price prediction ----------
def predict_price(art, spec):
    used = {c: spec[c] for c in art["predict_columns"] if c in spec}
    if len(used) < C.MIN_FIELDS_FOR_PREDICTION:
        return None
    ref = art["reference"]
    ref = ref.sample(min(len(ref), 500), random_state=C.RANDOM_STATE).copy()
    unseen = []
    for c, v in used.items():
        if c in ("Company", "TypeName", "OpSys") and v not in set(ref[c].map(C.norm)):
            unseen.append(c)
        ref[c] = v
    p = art["model"].predict(ref)
    return {"mean": p.mean(), "low": np.percentile(p, 10), "high": np.percentile(p, 90),
            "used": list(used), "unseen": unseen}


# ---------- vector similarity ----------
def onehot_cosine(col, val):
    enc = OneHotEncoder(handle_unknown="ignore").fit(col.to_frame())
    q = enc.transform(pd.DataFrame([[val]], columns=[col.name]))
    if q.nnz == 0:
        return None
    return enc.transform(col.to_frame()).dot(q.T).toarray().ravel()   # cosine of unit one-hot vectors


def token_containment(col, val):
    toks = set(re.findall(TOKEN, val))
    if not toks:
        return None
    cv = CountVectorizer(binary=True, lowercase=False, token_pattern=TOKEN).fit(col)
    q = cv.transform([val])
    return cv.transform(col).dot(q.T).toarray().ravel() / len(toks)   # share of query tokens present


def numeric_sim(col, val, log=False):
    c, v = (np.log2(col.clip(lower=1e-9)), np.log2(max(val, 1e-9))) if log else (col, val)
    rng = (c.max() - c.min()) or 1.0
    return np.nan_to_num(np.exp(-3 * np.abs(c - v) / rng), nan=0.0)


def rank_similar(df, spec, budget):
    S = C.parse_specs(df)
    Q = C.parse_specs(pd.DataFrame([spec])).iloc[0]
    parts, ignored = [], []

    def add(field, sim):
        if sim is None:
            ignored.append(field)
        else:
            parts.append((WEIGHTS[field], np.asarray(sim, dtype=float)))

    if "Company" in spec: add("Company", onehot_cosine(S["company"], Q["company"]))
    if "TypeName" in spec: add("TypeName", onehot_cosine(S["typename"], Q["typename"]))
    if "OpSys" in spec: add("OpSys", onehot_cosine(S["opsys"], Q["opsys"]))
    if "Product" in spec and "Product" in df.columns: add("Product", token_containment(S["product_text"], Q["product_text"]))
    if "Cpu" in spec: add("Cpu", token_containment(S["cpu_text"], Q["cpu_text"]))
    if "Gpu" in spec: add("Gpu", token_containment(S["gpu_text"], Q["gpu_text"]))
    if "ScreenResolution" in spec: add("ScreenResolution", token_containment(S["res_text"], Q["res_text"]))
    if "Inches" in spec: add("Inches", numeric_sim(S["inches"], Q["inches"]))
    if "Weight" in spec: add("Weight", numeric_sim(S["weight_kg"], Q["weight_kg"]))
    if "Ram" in spec: add("Ram", numeric_sim(S["ram_gb"], Q["ram_gb"], log=True))
    if "Memory" in spec:
        add("Memory", numeric_sim(S["storage_gb"], Q["storage_gb"], log=True))
        if Q["storage_types"]:
            add("StorageType", token_containment(S["storage_types"], Q["storage_types"]))

    if not parts:
        return None, ignored
    w = np.array([p[0] for p in parts])
    score = sum(wi * s for wi, s in parts) / w.sum()
    out = df.assign(similarity=score)
    if budget:
        out = out[out[SHOW_PRICE] <= budget]
    spec_cols = [c for c in out.columns if c not in ("laptop_ID", SHOW_PRICE, "similarity")]
    out = out.sort_values(["similarity", SHOW_PRICE], ascending=[False, True]).drop_duplicates(subset=spec_cols)
    return out, ignored


# ---------- search links ----------
AMAZON, FLIPKART = "https://www.amazon.in/s?k=", "https://www.flipkart.com/search?q="


def links(query):
    q = quote_plus(re.sub(r"\s+", " ", query).strip())
    return AMAZON + q, FLIPKART + q


def laptop_query(r):
    cpu = re.sub(r"\s*\d+(?:\.\d+)?\s*ghz", "", str(r.get("Cpu", "")), flags=re.I)
    ram = f"{r['Ram']} RAM" if "Ram" in r and pd.notna(r["Ram"]) else ""
    parts = [r.get("Company", ""), r.get("Product", ""), ram, r.get("Memory", ""), cpu]
    return " ".join(str(p) for p in parts if pd.notna(p) and str(p).strip())


def spec_query(spec, budget):
    p = [spec.get(k) for k in ("Company", "Product", "TypeName", "Cpu", "Gpu", "ScreenResolution")]
    if "Inches" in spec: p.append(f"{spec['Inches']:g} inch")
    if "Ram" in spec: p.append(f"{spec['Ram']} RAM")
    p += [spec.get("Memory"), spec.get("Weight"), spec.get("OpSys")]
    q = " ".join(str(x) for x in p if x)
    if not q and not budget:
        return None
    return (q + " laptop" + (f" under {budget:.0f}" if budget else "")).strip()


# ---------- display ----------
def inr(x):
    return f"INR {x:,.0f}"


def show(r, rank):
    g = lambda k: r[k] if k in r.index and pd.notna(r[k]) else "n/a"
    print(f"\n#{rank}  {g('Company')} {g('Product')}   [similarity {r['similarity']:.2f}]")
    print(f"    Type: {g('TypeName')} | Screen: {g('Inches')} in | Weight: {g('Weight')}")
    print(f"    RAM: {g('Ram')} | Memory: {g('Memory')}")
    print(f"    CPU: {g('Cpu')}\n    GPU: {g('Gpu')}")
    print(f"    Dataset price (recorded, not live): {inr(r[SHOW_PRICE])}")
    a, f = links(laptop_query(r))
    print(f"    Amazon India: {a}\n    Flipkart    : {f}")


def main():
    art, df = load_all()
    heading("LAPTOP PRICE ESTIMATE & RECOMMENDER")
    print(f"Model: {art['model_name']} (test RMSE INR {art['metrics']['RMSE']:,.0f}, R2 {art['metrics']['R2']:.3f}) | "
          f"Dataset laptops: {len(df)}\n")
    spec, budget, warns = clean_inputs(collect_inputs())

    heading("YOUR SPECIFICATIONS")
    for w in warns:
        print("WARNING:", w)
    print("\n".join(f"  {k}: {v}" for k, v in spec.items()) or "  (none specified)")
    print(f"  Maximum budget: {inr(budget) if budget else 'not specified'}")

    heading("PREDICTED PRICE (model estimate - not a live market price)")
    pred = predict_price(art, spec)
    if pred is None:
        print(f"WARNING: too little information. At least {C.MIN_FIELDS_FOR_PREDICTION} of "
              f"{', '.join(art['predict_columns'])} are needed. Prediction skipped.")
    else:
        print(f"Predicted price: {inr(pred['mean'])}  (typical range {inr(pred['low'])} - {inr(pred['high'])})")
        print(f"Based on: {', '.join(pred['used'])}. Unspecified fields were averaged over real dataset laptops,")
        print("not assumed to have any particular value.")
        for c in pred["unseen"]:
            print(f"WARNING: your {c} value was not seen in training data; it adds no information.")

    heading(f"TOP SIMILAR LAPTOPS (from dataset; threshold similarity >= {C.MIN_SIMILARITY})")
    ranked, ignored = rank_similar(df, spec, budget) if spec else (None, [])
    for f in ignored:
        print(f"NOTE: {f} value not found in the dataset; excluded from similarity.")
    shown = 0
    if ranked is None:
        print("No hardware specification could be used, so no similarity search was performed.")
    elif ranked.empty:
        print(f"No laptops found within your budget of {inr(budget)}.")
    else:
        good = ranked[ranked["similarity"] >= C.MIN_SIMILARITY].head(C.TOP_N)
        if good.empty:
            print(f"No sufficiently close match (best similarity {ranked['similarity'].iloc[0]:.2f} "
                  f"< {C.MIN_SIMILARITY}). Try relaxing your specifications or budget.")
        for rank, (_, r) in enumerate(good.iterrows(), 1):
            show(r, rank)
            shown += 1

    heading("SEARCH LINK FROM YOUR SPECIFICATIONS ONLY")
    q = spec_query(spec, budget)
    if q:
        a, f = links(q)
        print(f"Search phrase: {q}\nAmazon India: {a}\nFlipkart    : {f}")
    else:
        print("No specifications or budget provided; no search link generated.")
    print("\nLinks open marketplace SEARCH results: no guaranteed matches, live prices or availability.")


if __name__ == "__main__":
    main()
