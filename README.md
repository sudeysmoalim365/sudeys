# Which abalone shells should a survey team examine?

This Python project uses 4,177 records from the UCI Abalone dataset. It asks two questions. How closely can four measurements of an intact animal predict shell ring count? If a team can inspect only one shell in five, how many animals with at least 15 rings can it find?

## Results

| Estimator | Test MAE (rings) | Test RMSE (rings) | Within two rings |
| --- | ---: | ---: | ---: |
| Median | 2.378 | 3.408 | 66.6% |
| Ridge | 1.851 | 2.589 | 66.9% |
| Decision tree | 1.870 | 2.646 | 64.8% |
| Random forest, intact specimens | 1.849 | 2.595 | 69.4% |
| Random forest, laboratory inputs | 1.552 | 2.204 | 74.4% |

The external forest underestimated all 75 high-count cases in the 836-row test set. In an exploratory follow-up on the training partition, quadratic logistic regression identified 154 out of 289 high-count specimens with 670 inspections. A prospective sample would be needed to confirm the finding.

## Reproduce the complete experiment

Tested with Python 3.12 and the library versions in requirements.txt. From this directory on macOS or Linux, run the following commands in Terminal.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyse.py
python screening.py
python verify.py
```

On Windows use `py -3.12 -m venv .venv` and `.venv\Scripts\activate` for the first two commands. The analysis runs on the CPU. Installing missing libraries needs internet access. The experiment itself reads the bundled file and needs no external service. The scripts create a local results directory. Rerunning replaces generated results only. Reuse the supplied CSV unchanged, including its line endings, for the file integrity check. Small differences in numerical output are possible across platforms.

## Data and credit

Nash, W., Sellers, T., Talbot, S., Cawthorn, A. and Ford, W. (1994) *Abalone*. UCI Machine Learning Repository. https://doi.org/10.24432/C55C7W

Distributed under Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/. The licence applies to the dataset. UCI variable definitions and preprocessing notes are at https://archive.ics.uci.edu/dataset/1/abalone. The original authors and repository do not endorse this analysis.

The headerless data file was retrieved from https://github.com/jbrownlee/Datasets/blob/master/abalone.csv. Its Git blob SHA-1 is b594c272f2479cceb92e20aee74f874cbdeac5e8. The file is unmodified from that mirror. SHA-256 is eb2de13be807e9bb9ec4128b9c89b98ab23d7739121cfd17b7dde69b46ba7bf6. The analysis labels the columns, applies measurement checks and imputes values in memory. The recorded measurements use UCI's scaled values. The final column contains the ring count.

## Reading the results

- `analyse.py` defines loading, quality checks, training-only exploration, model search, evaluation and plots. Seed 42 fixes the row split, shuffled folds, tree randomness and bootstrap draws.
- `results/training_rows.csv` and `results/predictions.csv` identify the split using one-based row numbers. The prediction file includes every held-out outcome and all five predictions.
- `height_flags.csv` and `component_flags.csv` log checks in sequence. Source row 3997 is in both. Its flagged height is blank in the second log. The raw value remains in the supplied CSV.
- `summary.csv` and `correlations.csv` describe training data after flags and before imputation. Correlations use available pairs.
- Each `*_cv.csv` gives the parameter grid, rankings and five validation scores. Scikit-learn maximises negative MAE, so reverse the sign for actual errors.
- `scores.csv` contains metrics for the five estimators. `bands.csv` shows signed error, absolute error and fractions within two rings for the chosen external model. `comparison.json` gives the chosen model minus each comparator in mean absolute error, followed by lower and upper percentile limits.
- The three PNG files show the training distribution, model comparison and held-out predictions. The original ring count is a continuous prediction target in this analysis. No predictions are rounded before scoring.
- `verify.py` independently checks the partition, source labels, baseline, validation means, test scores and subgroup errors from the CSV files. It does not retrain the models.

These comparisons describe one historical sample. Prospective testing would be needed before using these estimates to guide sampling decisions.

## Screening follow-up

Run the three scripts in the order shown above. The screening analysis uses only the 3,341 rows assigned to training in the first experiment. The 836 held-out specimens do not enter this step. Because the first results motivated this analysis, a future independent collection is needed to test the proposed approach.

- `screening.py` uses five stratified folds with seed 73. Each model ranks the specimens in its validation fold. The 134 highest scores form the review list in each fold. The forest ranks by estimated count. Both logistic models rank by the estimated probability of 15 or more rings. Quadratic logistic regression adds four squares and six pairwise products to the original four measurements. Scaling and imputation use the fitting rows in each fold.
- `results/screening_rows.csv` contains source row, fold, model, high-count label, score, rank, review decision and whether the review found a high-count specimen. `screening_folds.csv` gives each fold's totals. `screening.csv` reports the pooled results. The verifier recalculates the rankings, counts, precision and recall with the standard library.
- A random review of 670 out of 3,341 records would yield 670 × 289 / 3,341 = 57.96 high-count specimens on average. This is an expectation, not a fourth fitted model.

## Project provenance

This is an educational case study. OpenAI ChatGPT generated the Python code and documentation. The analysis was executed on the cited data and the verification script independently recalculates metrics from saved predictions.
