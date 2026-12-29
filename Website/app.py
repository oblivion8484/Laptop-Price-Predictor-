"""Tiny Flask server: serves the 2 pages and exposes the existing model/recommender as an API.
Run:  python app.py   then open http://127.0.0.1:5000
Keep this file in the same folder as config.py, recommend.py, model.joblib and laptop_price.csv.
"""
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

import config as C
import recommend as R

app = Flask(__name__)
art, df = R.load_all()          # model + cleaned dataset (same as the command-line tool)

MODEL_FIELDS = [c for c in art["predict_columns"]]


def build_options():
    opts = {}
    for f in R.FIELDS:
        if f not in df.columns:
            continue
        vals = {str(v).strip() for v in df[f].dropna() if not C.is_missing(v)}
        if f == "Inches":
            opts[f] = sorted(vals, key=float)
        else:
            opts[f] = sorted(vals, key=str.lower)
    return opts


OPTIONS = build_options()


def laptop_out(r):
    g = lambda k: None if k not in r.index or pd.isna(r[k]) else str(r[k])
    amazon, flipkart = R.links(R.laptop_query(r))
    return {
        "company": g("Company"), "product": g("Product"), "type": g("TypeName"),
        "inches": g("Inches"), "weight": g("Weight"), "ram": g("Ram"),
        "memory": g("Memory"), "cpu": g("Cpu"), "gpu": g("Gpu"),
        "similarity": round(float(r["similarity"]), 2),
        "price": float(r[R.SHOW_PRICE]),
        "amazon": amazon, "flipkart": flipkart,
    }


@app.get("/api/options")
def api_options():
    return jsonify({"options": OPTIONS, "min_fields": C.MIN_FIELDS_FOR_PREDICTION,
                    "model_fields": MODEL_FIELDS})


@app.post("/api/predict")
def api_predict():
    raw = request.get_json(silent=True) or {}
    spec, budget, warns = R.clean_inputs(raw)

    used = [c for c in MODEL_FIELDS if c in spec]
    if len(used) < C.MIN_FIELDS_FOR_PREDICTION:
        return jsonify({"error": f"Please fill at least {C.MIN_FIELDS_FOR_PREDICTION} fields "
                                 f"(valid values only; {len(used)} usable so far)."}), 400

    pred = R.predict_price(art, spec)
    result = {
        "warnings": warns,
        "spec": {k: str(v) for k, v in spec.items()},
        "budget": budget,
        "model": {"name": art["model_name"], "rmse": float(art["metrics"]["RMSE"]),
                  "r2": float(art["metrics"]["R2"])},
        "prediction": None, "matches": [], "match_note": "", "search": None,
    }
    if pred:
        result["prediction"] = {
            "mean": float(pred["mean"]), "low": float(pred["low"]), "high": float(pred["high"]),
            "used": pred["used"], "unseen": pred["unseen"],
        }

    ranked, ignored = R.rank_similar(df, spec, budget)
    notes = [f"{f} value not found in the dataset; excluded from similarity." for f in ignored]
    if ranked is None:
        notes.append("No hardware specification could be used for the similarity search.")
    elif ranked.empty:
        notes.append("No laptops found within your budget.")
    else:
        good = ranked[ranked["similarity"] >= C.MIN_SIMILARITY].head(C.TOP_N)
        if good.empty:
            notes.append(f"No sufficiently close match (best similarity "
                         f"{ranked['similarity'].iloc[0]:.2f} < {C.MIN_SIMILARITY}). "
                         "Try relaxing your specifications or budget.")
        result["matches"] = [laptop_out(r) for _, r in good.iterrows()]
    result["match_note"] = " ".join(notes)

    q = R.spec_query(spec, budget)
    if q:
        a, f = R.links(q)
        result["search"] = {"phrase": q, "amazon": a, "flipkart": f}
    return jsonify(result)


# ---- static pages (only these files are served) ----
STATIC_FILES = {"style.css", "script.js", "index.html", "about.html"}


@app.get("/")
def home():
    return send_from_directory(C.BASE_DIR, "index.html")


@app.get("/<path:name>")
def static_files(name):
    if name in STATIC_FILES:
        return send_from_directory(C.BASE_DIR, name)
    return "Not found", 404


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
