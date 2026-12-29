import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import config as C


def heading(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


def build(estimator):
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), C.NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), C.CAT_FEATURES),
    ], sparse_threshold=0)
    pipe = Pipeline([("features", FunctionTransformer(C.parse_specs)), ("prep", prep), ("model", estimator)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else C.DATASET_FILE
    raw = C.load_dataset(name)

    heading(f"DATASET: {name}")
    print(f"Dimensions : {raw.shape[0]} rows x {raw.shape[1]} columns")
    print("Columns    :", ", ".join(raw.columns))
    print("\nData types:\n" + raw.dtypes.astype(str).to_string())
    miss = raw.isna().sum()
    print("\nMissing values:", "none" if miss.sum() == 0 else "\n" + miss[miss > 0].to_string())

    df, notes = C.clean(raw)
    heading("PREPROCESSING")
    print("\n".join(notes) if notes else "No rows removed.")
    print(f"Rows used: {len(df)}")
    if len(df) < 50:
        sys.exit("ERROR: too few valid rows to train a reliable model (need at least 50).")

    X, y = df[C.PREDICT_COLUMNS], df[C.TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE)
    print(f"Train/test split: {len(X_tr)} / {len(X_te)} (seed={C.RANDOM_STATE}); preprocessing is fitted on train only.")

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=C.RANDOM_STATE, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=300, random_state=C.RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=C.RANDOM_STATE),
    }
    models, rows = {}, []
    for label, est in candidates.items():
        model = build(est).fit(X_tr, y_tr)
        pred = model.predict(X_te)
        models[label] = model
        rows.append({"Algorithm": label,
                     "MAE": mean_absolute_error(y_te, pred),
                     "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
                     "R2": r2_score(y_te, pred)})
    scores = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)

    heading("TEST-SET EVALUATION (INR; same held-out test set for every algorithm)")
    print(scores.to_string(index=False, float_format=lambda v: f"{v:,.4f}" if abs(v) < 10 else f"{v:,.2f}"))

    best = scores.iloc[0]
    heading("WINNER")
    print(f"Selected algorithm: {best['Algorithm']}")
    print("Reason: it has the LOWEST RMSE on the held-out test set. RMSE is in rupees and penalises")
    print("large pricing errors more than MAE does. Training scores are never used for selection.")
    print(f"  MAE  : INR {best['MAE']:,.2f}\n  RMSE : INR {best['RMSE']:,.2f}\n  R2   : {best['R2']:.4f}")
    print("\nNote: picking the winner by test RMSE makes its reported score slightly optimistic")
    print("(the test set influenced the choice). A nested CV or a separate final test set would fix this.")

    artifact = {
        "model": models[best["Algorithm"]],          # full pipeline: feature engineering -> encoding -> regressor
        "model_name": best["Algorithm"],
        "metrics": {k: float(best[k]) for k in ("MAE", "RMSE", "R2")},
        "predict_columns": C.PREDICT_COLUMNS,
        "reference": X.reset_index(drop=True),       # real configurations, used to handle unspecified fields
        "dataset_file": name,
        "raw_rows": len(raw),
    }
    joblib.dump(artifact, C.MODEL_PATH)
    scores.round(4).to_csv(C.SCORES_PATH, index=False)

    heading("SAVED")
    print(f"Model  saved to: {C.MODEL_PATH}\nScores saved to: {C.SCORES_PATH}")


if __name__ == "__main__":
    main()
