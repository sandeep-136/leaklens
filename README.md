# LeakLens

Is a test score too good to be true? LeakLens checks a train/test split for three problems: exact duplicate rows across the split, a single feature that nearly gives the label away, and test data that does not look like the training data. Use simulated datasets with one problem built in, or paste your own CSV.

Live demo: https://leaklens-uizt.onrender.com (free hosting, the first load after idle can take up to a minute)

![Findings on a phone](docs/mobile-find.png)

## Checks (NumPy only)

- Duplicates: share of test rows that exactly match a training row (flag above 2%).
- Target leak: rank-based AUC of each feature alone (flag at 0.95 or more).
- Shift: two-sample Kolmogorov-Smirnov statistic per feature with an asymptotic p-value (flag at KS 0.20 or more and p below 0.001).
- Impact: test accuracy of a logistic regression with and without the flagged leak column, and of a 1-nearest-neighbour model with and without copied test rows.

## Benchmark (generated data)

100 random datasets of 2,000 rows per setting. Regenerate with `python -m app.evaluate`.

| Setting | Duplicates flagged | Leak flagged | Shift flagged | Logistic acc. | 1-NN acc. |
|---|---|---|---|---|---|
| No leakage | 0% | 0% | 0% | 78.3% | 68.5% |
| Duplicate rows | 100% | 0% | 0% | 78.3% | 77.9% |
| Target leak | 0% | 100% | 0% | 99.9% | 99.5% |
| Time drift | 0% | 0% | 100% | 80.1% | 69.9% |

- With the leak column removed, logistic regression falls from 99.9% to 78.1%.
- A linear model cannot memorise copied rows, so its score does not rise with duplicates. The 1-nearest-neighbour model does: 77.9% with copies, 68.5% without.
- In the time-drift setting the shift is found every time, but accuracy barely changes. A shift flag is a reason to look, not proof of harm.

## Limits

- Simulated numeric data only. Categories, text and missing values are not read.
- Exact duplicates only, not near-duplicates.
- A high single-feature AUC can be a real strong predictor. The check says to look.
- Thresholds are fixed rules of thumb, not tuned on real data.
- Clean random splits were not flagged in 20 seeds in the tests, but that is a simulated setup.

## Run it

```
pip install -r requirements-dev.txt
python -m app.evaluate
uvicorn app.main:app --port 8000
pytest
```

14 tests cover AUC against a brute-force pair count, KS values, duplicate counting, no false flags on clean splits over 20 seeds, each problem found over 10 seeds, CSV validation and the API.

A project by Sandeep Sagar
