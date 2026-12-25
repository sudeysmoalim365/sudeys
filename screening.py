"""Exploratory workload analysis. Run after analyse.py.
OpenAI ChatGPT generated this code for the follow-up screening experiment.
Only original training rows are used. No claim of prospective validation.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from analyse import OUT, EXTERNAL, SEED, FIELDS, ROOT


def candidates():
    # A fixed C avoids picking the regularisation strength from these outcomes.
    regressor = RandomForestRegressor(n_estimators=120, max_features=.75,
                                      min_samples_leaf=15, random_state=SEED)
    return {
        "Count forest": make_pipeline(SimpleImputer(strategy="median"), regressor),
        "Logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LogisticRegression(C=1.0, max_iter=2000)),
        "Quadratic logistic": make_pipeline(SimpleImputer(strategy="median"),
            StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
            LogisticRegression(C=1.0, max_iter=2000))
    }


def main():
    frame = pd.read_csv(ROOT/"data"/"abalone.csv", names=FIELDS)
    frame.index += 1
    ids = pd.read_csv(OUT/"training_rows.csv").row
    assert len(ids) == ids.nunique() == 3341
    train = frame.loc[ids].copy()
    train.loc[(train.height <= 0) | (train.height > train.length), "height"] = np.nan
    X = train[EXTERNAL]
    high = train.rings.ge(15).astype(int)
    folds = StratifiedKFold(5, shuffle=True, random_state=73)
    details = []
    for fold, (fit, valid) in enumerate(folds.split(X, high), start=1):
        for name, pipeline in candidates().items():
            target = train.rings if name == "Count forest" else high
            pipeline.fit(X.iloc[fit], target.iloc[fit])
            # A higher score means a higher priority for microscopy.
            if name == "Count forest":
                score = pipeline.predict(X.iloc[valid])
            else:
                score = pipeline.predict_proba(X.iloc[valid])[:, 1]
            batch = pd.DataFrame({"fold": fold, "model": name, "row": X.index[valid],
                                  "high": high.iloc[valid].values, "score": score})
            # Resolve any ties deterministically using the source row.
            batch = batch.sort_values(["score","row"], ascending=[False,True])
            batch["rank"] = np.arange(1, len(batch)+1)
            batch["review"] = (batch["rank"] <= round(len(batch)*.20)).astype(int)
            batch["found"] = batch.review * batch.high
            details.append(batch)
    rows = pd.concat(details, ignore_index=True)
    rows.to_csv(OUT/"screening_rows.csv", index=False)
    byfold = rows.groupby(["model","fold"])[["review","high","found"]].sum()
    byfold.to_csv(OUT/"screening_folds.csv")
    totals = byfold.groupby("model").sum()
    totals["recall"] = totals.found / totals.high
    totals["precision"] = totals.found / totals.review
    totals.to_csv(OUT/"screening.csv")
    print(byfold, totals, sep="\n")


if __name__ == "__main__":
    main()
