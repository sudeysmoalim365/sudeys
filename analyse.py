# OpenAI ChatGPT generated this analysis for a demonstration.
"""Compare external measurements with a laboratory benchmark for ring counts.
Run with Python 3.12. Paths resolve relative to this script.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SEED = 42
EXTERNAL = ["length", "diameter", "height", "whole"]
LAB = EXTERNAL + ["shucked", "viscera", "shell"]
FIELDS = ["sex"] + LAB + ["rings"]
TEAL, NAVY, RED = "#087970", "#163855", "#B7442F"


def load():
    """Use Nash et al. (1994), UCI Abalone, doi:10.24432/C55C7W, CC BY 4.0.
    Source, mirror and file verification details are in README.md.
    """
    path = ROOT / "data" / "abalone.csv"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == "eb2de13be807e9bb9ec4128b9c89b98ab23d7739121cfd17b7dde69b46ba7bf6"
    data = pd.read_csv(path, header=None, names=FIELDS)
    data.index += 1  # Stable one-based source row for independent checks.
    assert data.shape == (4177, 9) and data.rings.gt(0).all()
    assert set(data.sex) == {"I", "F", "M"}
    assert not data.isna().any().any() and not data.duplicated().any()
    # These bounds use within-row geometry only, never the target or fitted statistics.
    bad = (data.height <= 0) | (data.height > data.length)
    data[bad].to_csv(OUT / "height_flags.csv", index_label="row")
    data.loc[bad, "height"] = np.nan
    # Flag only the suspect component. The true cause cannot be recovered.
    components = ["shucked", "viscera", "shell"]
    invalid = data[components].gt(data.whole, axis=0)
    data[invalid.any(axis=1)].to_csv(OUT / "component_flags.csv", index_label="row")
    data[components] = data[components].mask(invalid)
    return data


def explore(train):
    train.describe().T.to_csv(OUT / "summary.csv")
    corr = train[LAB + ["rings"]].corr(method="spearman")
    corr.to_csv(OUT / "correlations.csv")
    print(train.describe().T, corr.round(3), sep="\n")
    print(train.rings.value_counts().sort_index())
    print(train.groupby("sex").rings.agg(["size", "mean", "median"]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    counts = train.rings.value_counts().sort_index()
    a.bar(counts.index, counts, width=.92, color=[RED if i >= 15 else TEAL for i in counts.index])
    a.set(xlabel="Observed rings", ylabel="Specimens", title="A    Most counts cluster near nine")
    b.scatter(train.length, train.rings, s=9, color=NAVY, alpha=.17, linewidths=0)
    b.set(xlabel="Shell length (UCI scale)", ylabel="Observed rings",
          title="B    Similar lengths, different counts")
    fig.savefig(OUT / "exploration.png", dpi=220)
    plt.close(fig)


def design():
    # The lab comparator has three component weights and the sex/infant label.
    # The external task never uses any of these four inputs.
    forest_grid = {"max_features": [0.75, 1.0], "min_samples_leaf": [1, 5, 15]}
    def forest():
        return RandomForestRegressor(n_estimators=120, random_state=SEED, n_jobs=1)
    return {
        "Median": (DummyRegressor(strategy="median"), {}, False),
        "Ridge": (Ridge(), {"alpha": [0.01, 0.1, 1, 10, 100]}, False),
        "Tree": (DecisionTreeRegressor(random_state=SEED),
                 {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 10, 30]}, False),
        "Forest": (forest(), forest_grid, False),
        "Lab forest": (forest(), forest_grid, True)
    }


def tune(train):
    """Keep preprocessing inside each fold. All searches share identical splits."""
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    searches = {}
    for name, (model, grid, lab) in design().items():
        numeric = Pipeline([("fill", SimpleImputer(strategy="median")),
                            ("scale", StandardScaler())])
        steps = [("numeric", numeric, LAB if lab else EXTERNAL)]
        if lab:
            steps.append(("category", OneHotEncoder(handle_unknown="ignore"), ["sex"]))
        pipe = Pipeline([("inputs", ColumnTransformer(steps)), ("model", model)])
        params = {"model__" + key: vals for key, vals in grid.items()}
        search = GridSearchCV(pipe, params, cv=cv, scoring="neg_mean_absolute_error",
                              refit=True, error_score="raise")
        search.fit(train.drop(columns="rings"), train.rings)
        scores = pd.DataFrame(search.cv_results_)
        keys = ["params", "rank_test_score", "mean_test_score", "std_test_score"]
        keys += [f"split{i}_test_score" for i in range(5)]
        scores[keys].to_csv(OUT / (name.replace(" ", "_") + "_cv.csv"), index=False)
        searches[name] = search
        print(name, search.best_params_, -search.best_score_, flush=True)
    return searches


def evaluate(searches, train, test):
    # Lock the eligible model before using the test outcomes.
    winner = max(["Ridge", "Tree", "Forest"], key=lambda k: searches[k].best_score_)
    pred = test[["rings"]].copy()
    rows = []
    for name, search in searches.items():
        fitted = search.predict(train.drop(columns="rings"))
        pred[name] = search.predict(test.drop(columns="rings"))
        actual, estimate = test.rings, pred[name]
        rows.append([name, mean_absolute_error(train.rings, fitted), -search.best_score_,
                     search.cv_results_["std_test_score"][search.best_index_],
                     mean_absolute_error(actual, estimate),
                     np.sqrt(mean_squared_error(actual, estimate)), r2_score(actual, estimate),
                     (abs(actual - estimate) <= 2).mean()])
    scores = pd.DataFrame(rows, columns=["model", "train_mae", "cv_mae", "cv_sd",
                                        "test_mae", "rmse", "r2", "within_two"]).set_index("model")
    scores.to_csv(OUT / "scores.csv")
    pred.to_csv(OUT / "predictions.csv", index_label="row")
    print(winner, scores.round(4).to_string(), sep="\n")
    # Pair the errors by specimen. These intervals condition on fitted models.
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(test), size=(5000, len(test)))
    intervals = {}
    for name in ["Median", "Ridge", "Tree", "Forest", "Lab forest"]:
        if name == winner:
            continue
        delta = (abs(pred[winner]-actual) - abs(pred[name]-actual)).to_numpy()
        lo, hi = np.quantile(delta[indices].mean(axis=1), [.025, .975])
        intervals[name] = [delta.mean(), lo, hi]
    stats = {"winner": winner, "winner_minus_comparator": intervals}
    (OUT / "comparison.json").write_text(json.dumps(stats, indent=2))
    print(stats)
    bands = pd.cut(actual, bins=[0, 7, 14, np.inf], labels=["1–7", "8–14", "15+"])
    err = pred[winner] - actual
    diag = pd.DataFrame({"error": err, "abs_error": abs(err), "within_two": abs(err) <= 2})
    by_band = diag.groupby(bands, observed=True).agg(
        n=("error", "size"), bias=("error", "mean"), mae=("abs_error", "mean"),
        within_two=("within_two", "mean"))
    print(by_band)
    by_band.to_csv(OUT / "bands.csv")
    fig, ax = plt.subplots(figsize=(8.3, 3.1), layout="constrained")
    y = np.arange(len(scores))
    for shift, col, label, colour in [(-.17, "cv_mae", "Validation", NAVY),
                                      (.17, "test_mae", "Held-out test", TEAL)]:
        bars = ax.barh(y + shift, scores[col], height=.3, label=label, color=colour)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=10)
    ax.set(yticks=y, yticklabels=scores.index, xlabel="Mean absolute error (rings)",
           xlim=(0, 3.1))
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(OUT / "comparison.png", dpi=220)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.1, 3.65), layout="constrained")
    ax.scatter(actual, pred[winner], s=19, alpha=.27, color=TEAL, lw=0)
    ax.plot([0, 30], [0, 30], "--", color=NAVY, label="Perfect agreement")
    ax.plot(*zip(*pred.groupby("rings")[winner].mean().items()), color=RED,
            marker="o", ms=4, label="Mean prediction at each count")
    ax.set(xlabel="Observed rings", ylabel="Predicted rings", xlim=(0, 30), ylim=(0, 30))
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(OUT / "agreement.png", dpi=220)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 11, "axes.titleweight": "bold", "axes.titlesize": 12,
                         "axes.labelcolor": NAVY, "axes.titlecolor": NAVY})
    data = load()
    train, test = train_test_split(data, test_size=0.2, random_state=SEED)
    assert set(train.index).isdisjoint(test.index)
    train.index.to_series().to_csv(OUT / "training_rows.csv", index=False, header=["row"])
    explore(train)
    searches = tune(train)
    evaluate(searches, train, test)


if __name__ == "__main__":
    main()
