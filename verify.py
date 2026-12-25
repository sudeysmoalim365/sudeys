# OpenAI ChatGPT generated these checks for the demonstration.
"""Independent arithmetic and split checks using the standard library."""
from pathlib import Path
import csv
from statistics import mean, median
from math import sqrt, isclose
import json

base = Path(__file__).resolve().parent
out = base / "results"


def rows(name):
    with (out / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


with (base / "data" / "abalone.csv").open() as stream:
    data = list(csv.reader(stream))
assert len(data) == 4177 and all(len(r) == 9 for r in data)
train = [int(r["row"]) for r in rows("training_rows.csv")]
pred = rows("predictions.csv")
test = [int(r["row"]) for r in pred]
assert len(train) == 3341 and len(test) == 836
assert sorted(train + test) == list(range(1, 4178))
assert all(int(p["rings"]) == int(data[i-1][-1]) for i, p in zip(test, pred))
assert all(float(p["Median"]) == median([int(data[i-1][-1]) for i in train]) for p in pred[:1])
assert len(set(p["Median"] for p in pred)) == 1
actual = [int(p["rings"]) for p in pred]
avg = mean(actual)
for score in rows("scores.csv"):
    m = score["model"]
    errors = [float(p[m])-int(p["rings"]) for p in pred]
    checks = {"test_mae": mean(map(abs, errors)), "rmse": sqrt(mean(x*x for x in errors)),
              "r2": 1-sum(x*x for x in errors)/sum((x-avg)**2 for x in actual),
              "within_two": mean(abs(x) <= 2 for x in errors)}
    cv = rows(m.replace(" ", "_") + "_cv.csv")
    checks["cv_mae"] = min(-mean(float(r[f"split{i}_test_score"]) for i in range(5)) for r in cv)
    for key, val in checks.items():
        assert isclose(val, float(score[key]), abs_tol=1e-10), (key, m)
    print(m, "passed")
winner = json.loads((out / "comparison.json").read_text())["winner"]
for row, (low, high) in zip(rows("bands.csv"), [(1, 7), (8, 14), (15, 100)]):
    errors = [float(p[winner])-x for p, x in zip(pred, actual) if low <= x <= high]
    assert len(errors) == int(row["n"])
    assert isclose(mean(errors), float(row["bias"]), abs_tol=1e-10)
    assert isclose(mean(map(abs, errors)), float(row["mae"]), abs_tol=1e-10)
    print(low, len(errors), sum(abs(x) <= 2 for x in errors), sum(x < 0 for x in errors))
print("All split, outcome, metric and band checks passed.")

# Recreate the descriptive and threshold checks used in the discussion.
from collections import Counter
from hashlib import sha256
assert sha256((base/"data"/"abalone.csv").read_bytes()).hexdigest() == "eb2de13be807e9bb9ec4128b9c89b98ab23d7739121cfd17b7dde69b46ba7bf6"
assert len(set(tuple(r) for r in data)) == 4177
train_counts = Counter(int(data[i-1][-1]) for i in train)
assert sum(train_counts[i] for i in range(8, 12)) == 1905
assert sum(n for k, n in train_counts.items() if k >= 15) == 289
same = [int(data[i-1][-1]) for i in train if float(data[i-1][1]) == 0.55]
assert (len(same), min(same), max(same)) == (72, 6, 27)
assert sum(abs(float(p[winner])-int(p["rings"])) <= 2 for p in pred) == 580
assert max(float(p[winner]) for p in pred) < 15
assert sum(float(p["Lab forest"]) >= 15 and int(p["rings"]) >= 15 for p in pred) == 14
assert sum(float(p["Lab forest"]) >= 15 and int(p["rings"]) < 15 for p in pred) == 11
flags = rows("height_flags.csv") + rows("component_flags.csv")
assert (len(flags), len(set(r["row"] for r in flags))) == (8, 7)
print("Source, descriptive and threshold checks passed.")

# The training-only follow-up ranks each specimen once per method.
screen = rows("screening_rows.csv")
summary = rows("screening.csv")
assert len(summary) == 3 and len(screen) == 3 * len(train)
for item in summary:
    method = item["model"]
    subset = [r for r in screen if r["model"] == method]
    assert sorted(int(r["row"]) for r in subset) == sorted(train)
    found = 0
    for f in range(1, 6):
        batch = sorted((r for r in subset if int(r["fold"]) == f),
                       key=lambda r: (-float(r["score"]), int(r["row"])))
        assert len(batch) in (668, 669)
        for rank, r in enumerate(batch, 1):
            expected = int(data[int(r["row"])-1][-1]) >= 15
            assert expected == int(r["high"])
            assert rank == int(r["rank"])
            assert int(r["review"]) == (rank <= 134)
            assert int(r["found"]) == (rank <= 134 and expected)
            found += int(r["found"])
    assert found == int(item["found"])
    assert int(item["review"]) == 670 and int(item["high"]) == 289
    assert isclose(found/670, float(item["precision"]), abs_tol=1e-10)
    assert isclose(found/289, float(item["recall"]), abs_tol=1e-10)
    print(method, found, "of 289 found in 670 reviews")
