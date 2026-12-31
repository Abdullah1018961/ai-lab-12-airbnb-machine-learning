# Lab 12: Machine Learning on NYC Airbnb Data

Eight scikit-learn models that predict the nightly price of 44,331 New York Airbnb listings, label them as affordable or expensive, and group similar ones.

[![CI](https://github.com/Abdullah1018961/ai-lab-12-airbnb-machine-learning/actions/workflows/ci.yml/badge.svg)](https://github.com/Abdullah1018961/ai-lab-12-airbnb-machine-learning/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-4f46e5)
[![License: MIT](https://img.shields.io/badge/license-MIT-0f766e)](LICENSE)

![MAE and R2 of the five regression models, and random forest predictions against actual prices](assets/regression_comparison.png)

## Results

All numbers come from `python src/main.py --save` and are stored in [assets/metrics.json](assets/metrics.json).

**Predicting the price** (8,867 test listings)

| Model | MAE ($) | RMSE ($) | R² |
|---|---:|---:|---:|
| Random Forest (100 trees, depth 12) | **30.20** | **40.43** | **0.538** |
| Decision Tree (depth 8) | 30.99 | 41.24 | 0.519 |
| Polynomial Regression (degree 2) | 31.94 | 42.03 | 0.501 |
| Multiple Linear Regression | 32.10 | 42.18 | 0.497 |
| Simple Linear Regression (`minimum_nights` only) | 49.18 | 59.46 | 0.000 |

**Affordable or expensive** (expensive means above the $100 median)

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.812 | 0.786 | 0.811 | 0.799 | 0.876 |
| KNN, k = 5 (15,000-row sample) | 0.801 | | | | |

Always answering "affordable" would be right 54% of the time, so both models learn something useful.

**5-fold cross-validation** (mean ± sample standard deviation)

| Model | Metric | Score |
|---|---|---:|
| Multiple Linear Regression | R² | 0.483 ± 0.010 |
| Decision Tree | R² | 0.503 ± 0.011 |
| Logistic Regression | Accuracy | 0.816 ± 0.003 |
| KNN, k = 5 | Accuracy | 0.796 ± 0.009 |

The notebook prints 0.009 for the two regression models, because NumPy divides by n and this table by n - 1.

## How it works

```mermaid
flowchart LR
    A[Cleaned CSV<br/>44,331 rows] --> B[7 features<br/>one-hot to 11 columns]
    B --> C[80/20 split] --> D[5 regressors<br/>predict price]
    B --> E[Stratified split<br/>and scaling] --> F[Logistic regression<br/>and KNN]
    B --> G[Scaling with price] --> H[K-Means, k = 4<br/>PCA for plotting]
```

**Features.** Room type, borough, minimum nights, number of reviews, reviews per month, host listing count and availability. The two text columns are one-hot encoded with `drop_first=True`, so "Entire home/apt" and "Bronx" are the baselines.

**Regression.** Linear models fit $\hat{y} = b_0 + b_1x_1 + \dots + b_nx_n$. The polynomial model adds squares and products of the numeric columns. The tree learns if/else rules, and the forest averages 100 such trees. In both tree models room type matters most:

![Random forest feature importance](assets/feature_importance.png)

**Classification.** Logistic regression turns a weighted sum into a probability with the sigmoid function. KNN takes a vote among the k nearest listings, so features are standardised first. The scaler only ever learns from training rows.

```math
F_1 = 2 \cdot \frac{precision \cdot recall}{precision + recall}
```

![Confusion matrix, ROC curve, F1 by threshold and KNN accuracy by k](assets/classification.png)

**Clustering.** K-Means with k = 4 mostly rediscovers the boroughs:

| Cluster | Listings | Mean price | Minimum nights | Reviews | Availability | Main borough |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 18,483 | $136.5 | 8.6 | 22.3 | 103.7 | Manhattan (99%) |
| 1 | 5,503 | $86.4 | 5.1 | 28.0 | 142.6 | Queens (over 99%) |
| 2 | 19,987 | $100.3 | 5.8 | 24.7 | 100.7 | Brooklyn (95%) |
| 3 | 358 | $85.2 | 4.8 | 31.9 | 200.7 | Staten Island (all) |

<details>
<summary>More figures: choosing k and the clusters in two dimensions</summary>

![Inertia and silhouette score for k from 2 to 8](assets/choosing_k.png)

![Clusters on the first two PCA axes](assets/clusters_pca.png)

</details>

## Quick start

You need Python 3.12 or newer.

```bash
git clone https://github.com/Abdullah1018961/ai-lab-12-airbnb-machine-learning.git
cd ai-lab-12-airbnb-machine-learning
pip install -r requirements.txt
python src/main.py
```

| Option | Meaning |
|---|---|
| `--quick` | skip the random forest, clustering and cross-validation |
| `--save` | redraw the figures and rewrite `assets/metrics.json` |
| `--data FILE` | use another cleaned CSV with the same columns |

To open the notebook, also run `pip install notebook` and start it with `jupyter notebook notebooks/`.

## Project structure

```text
src/data.py             load the CSV and build the model table
src/regression.py       models 1 to 5
src/classification.py   models 6 and 7, labels and threshold tuning
src/clustering.py       model 8, choosing k and PCA
src/validation.py       5-fold cross-validation
src/metrics.py          MAE, RMSE, R², accuracy, precision, recall and F1 by hand
src/plots.py            the figures in this README
src/main.py             command line entry point
tests/                  unit tests and a check against the lab numbers
notebooks/              the lab, task by task, with saved outputs
data/                   cleaned listings (gzipped)
report/                 the lab report as submitted
```

The two Airbnb reports have their own numbering, so this cover says "Lab Report 02".

The notebook was rebuilt from the code printed in the lab report and run again. Every random step uses `random_state=42`.

## Tests

```bash
pip install pytest ruff
ruff check .
pytest -q
```

The 28 tests check the hand-written metrics on small examples, edge cases such as a model that never predicts "expensive", and the scores from the lab report. To stay fast they train the forest with 10 trees; the full 100-tree run is behind the command line tool.

## What I learned and limitations

- One weak feature is not enough: `minimum_nights` alone gives an R² of about 0.
- The forest is best, but only by about $1.90 of average error over multiple linear regression. Better features would help more than a bigger model.
- About 46% of the price variation is unexplained. Exact location, amenities and listing text are not used.
- Expensive listings are predicted too low: for the 1,051 test listings at $200 or more, the forest predicts $162 on average and the real average is $228.
- Very small k overfits in KNN: accuracy rises from 0.748 at k = 1 to 0.808 at k = 9.
- The best threshold (0.41, F1 = 0.801) was chosen on the test set, so that F1 is slightly optimistic. A separate validation set would be fairer. The gain over the default 0.50 is only 0.002.
- The silhouette score is highest at k = 6 (0.319), not k = 4 (0.293). Four was kept because the groups are easy to read. The clusters follow the boroughs largely because the borough columns are part of the input.
- Listings above $277 were removed during cleaning, so the models say nothing about luxury prices.

## Data

`data/NYC_Airbnb_Cleaned.csv.gz` is the output of [Lab 11](https://github.com/Abdullah1018961/ai-lab-11-airbnb-data-cleaning), made from New York City Airbnb Open Data (Inside Airbnb, shared on Kaggle as `AB_NYC_2019`). The MIT licence covers the code, not the data.

---

**Abdullah Haider** · 2025(S)-CYS-69 · Section B<br>
CYS-241L Artificial Intelligence · Instructor: Hafiz Muhammad Mubashar Imran<br>
Department of Cyber Security, University of Engineering and Technology (UET), Lahore<br>
Previous lab: [cleaning this data](https://github.com/Abdullah1018961/ai-lab-11-airbnb-data-cleaning) · [All labs](https://github.com/Abdullah1018961/AI_ML_LAB_CYS_69)
