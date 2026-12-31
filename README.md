# Lab 12: Machine Learning on NYC Airbnb Data

Eight scikit-learn models that predict the nightly price of 44,331 New York Airbnb listings, label them as affordable or expensive, and group similar ones. A separate improved version then fixes the weak points of the lab.

[![CI](https://github.com/Abdullah1018961/ai-lab-12-airbnb-machine-learning/actions/workflows/ci.yml/badge.svg)](https://github.com/Abdullah1018961/ai-lab-12-airbnb-machine-learning/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-4f46e5)
[![License: MIT](https://img.shields.io/badge/license-MIT-0f766e)](LICENSE)

![Cross-validated R2 of four models before and after adding location, and maps of the random forest's price errors](assets/improved_location.png)

## Results at a glance

| | Lab as submitted | Improved version |
|---|---:|---:|
| Random forest, test MAE | $30.20 | **$27.64** |
| Random forest, test R² | 0.538 | **0.602** |
| Random forest, 5-fold R² | not measured in the lab; now 0.521 ± 0.010 | **0.596 ± 0.007** |
| Threshold for "expensive" chosen on | test rows | validation rows |
| Clusters matching boroughs (adjusted Rand index) | 0.956 | 0.026 |

All numbers come from `python src/main.py --save` and are stored in [assets/metrics.json](assets/metrics.json).

## Lab results (as submitted)

![MAE and R2 of the five regression models, and random forest predictions against actual prices](assets/regression_comparison.png)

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

## Improved version

The lab models above are unchanged. This part changes one thing at a time and measures it again.

### 1. Location and gradient boosting

Added features: latitude, longitude and neighbourhood. Added model: gradient boosting with scikit-learn's default settings. The forest keeps its lab settings, and the 8,867 test listings are the same.

| Model | Features | MAE ($) | RMSE ($) | R² |
|---|---|---:|---:|---:|
| Random Forest | lab | 30.20 | 40.43 | 0.538 |
| Random Forest | with location | 27.64 | 37.53 | 0.602 |
| Gradient Boosting | lab | 30.29 | 40.41 | 0.538 |
| Gradient Boosting | with location | 27.64 | 37.46 | 0.603 |

**The gain comes from the features, not from the model.** Location cuts the average error by about $2.60 for both models. Swapping the forest for boosting changes it by less than $0.10.

R² in 5-fold cross-validation, on the same folds as the lab (mean ± sample standard deviation):

| Model | Lab features | With location |
|---|---:|---:|
| Multiple Linear Regression | 0.483 ± 0.010 | 0.543 ± 0.006 |
| Decision Tree | 0.503 ± 0.011 | 0.558 ± 0.005 |
| Random Forest | 0.521 ± 0.010 | **0.596 ± 0.007** |
| Gradient Boosting | 0.523 ± 0.010 | 0.595 ± 0.005 |
| Gradient Boosting, unseen hosts only | 0.503 ± 0.022 | 0.575 ± 0.020 |

- Location helps every model in every fold. Forest and boosting are tied.
- The maps at the top show why. With lab features the forest prices much of lower Manhattan too low (red) and upper Manhattan too high (teal), because it only knows the borough.
- The last row is a stricter check. One host can own several listings in one building, so here no host is in both the training and the held-out part. Scores drop by about 0.02, but location helps just as much.

**No leakage.** Each neighbourhood becomes a 0/1 column. Names with fewer than 50 training listings share one column, and so do names never seen in training. This encoder sits inside a pipeline, so it is fitted again on the training part of each fold, and it never looks at prices.

### 2. Threshold chosen on validation data

The lab picked 0.41 by looking at the test set. Here the data is split 60/20/20: fit on training rows, choose the threshold with the best F1 on validation rows, then score the test rows.

| Classifier | Chosen threshold | Test F1 at 0.50 | Test F1 at chosen | Accuracy at 0.50 | Accuracy at chosen |
|---|---:|---:|---:|---:|---:|
| Logistic, lab features | 0.41 | 0.799 | 0.800 | 0.812 | 0.810 |
| Logistic, with location | 0.41 | 0.805 | 0.811 | 0.818 | 0.816 |
| Boosting, with location | 0.36 | 0.820 | **0.824** | **0.834** | 0.825 |

Tuning adds only 0.001 to 0.006 of F1 and lowers accuracy slightly, because it trades precision for recall. The validation curves are flat between about 0.3 and 0.5, so the exact threshold matters little.

![Validation F1 by threshold, and test F1 before and after tuning](assets/improved_threshold.png)

### 3. Clustering without borough

The borough columns were removed from the K-Means input, and k was chosen again from 2 to 10. The rule is the highest silhouette score among values of k where every cluster holds at least 1% of the listings. That gives k = 4 again (silhouette 0.328).

| Adjusted Rand index with | Lab (borough in input) | Improved (no borough) |
|---|---:|---:|
| Borough | 0.956 | 0.026 |
| Room type | 0.014 | 0.745 |

An index of 1 means the clusters copy the groups, and 0 means no more agreement than chance.

| Cluster | Listings | Mean price | Minimum nights | Reviews | Availability | What it is |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 18,755 | $75.4 | 5.5 | 11.3 | 100.6 | Private rooms |
| 1 | 18,861 | $156.8 | 9.6 | 11.6 | 94.0 | Entire homes (99%) |
| 2 | 5,586 | $106.8 | 2.5 | 110.9 | 168.5 | Often reviewed, short stays, both types |
| 3 | 1,129 | $57.9 | 6.5 | 17.0 | 163.2 | Shared rooms |

The clusters no longer copy the boroughs, but they now mostly follow room type. Cluster 2 is the one group that is not just a category.

**Price stays in the input.** Clustering describes listings and does not predict price, so this is not leakage, and it keeps borough as the only change. It does mean that price differences between clusters are partly built in. Without price the clusters are almost the same (adjusted Rand index 0.941 between the two versions).

![Share of each borough and room type per cluster, and silhouette by k](assets/improved_clusters.png)

## How it works

```mermaid
flowchart LR
    A[Cleaned CSV<br/>44,331 rows] --> B[7 features<br/>one-hot to 11 columns]
    B --> C[80/20 split] --> D[5 regressors<br/>predict price]
    B --> E[Stratified split<br/>and scaling] --> F[Logistic regression<br/>and KNN]
    B --> G[Scaling with price] --> H[K-Means, k = 4<br/>PCA for plotting]
    A --> I[Improved version<br/>add location] --> J[Pipelines: 4 price models<br/>and 2 classifiers]
    I --> K[60/20/20 split] --> J
    G --> L[Drop borough<br/>choose k again]
```

**Lab features.** Room type, borough, minimum nights, number of reviews, reviews per month, host listing count and availability. The two text columns are one-hot encoded with `drop_first=True`, so "Entire home/apt" and "Bronx" are the baselines.

**Regression.** Linear models fit $\hat{y} = b_0 + b_1x_1 + \dots + b_nx_n$. The polynomial model adds squares and products of the numeric columns. The tree learns if/else rules, and the forest averages 100 such trees. Gradient boosting builds trees one after another, and each new tree learns the errors that are left. In both lab tree models room type matters most:

![Random forest feature importance](assets/feature_importance.png)

**Classification.** Logistic regression turns a weighted sum into a probability with the sigmoid function. KNN takes a vote among the k nearest listings, so features are standardised first. The scaler only ever learns from training rows.

```math
F_1 = 2 \cdot \frac{precision \cdot recall}{precision + recall}
```

![Confusion matrix, ROC curve, F1 by threshold and KNN accuracy by k](assets/classification.png)

**Clustering.** In the lab version, K-Means with k = 4 mostly rediscovers the boroughs:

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

The full run took between one and two and a half minutes on a two-core machine.

| Option | Meaning |
|---|---|
| `--lab` | run only the lab as submitted (about 10 to 20 seconds) |
| `--quick` | lab models only, without the random forest, clustering and cross-validation |
| `--save` | redraw the figures and rewrite `assets/metrics.json` |
| `--data FILE` | use another cleaned CSV with the same columns |

To open the notebook, also run `pip install notebook` and start it with `jupyter notebook notebooks/`.

## Project structure

```text
src/data.py             load the CSV and build the model table
src/regression.py       models 1 to 5
src/classification.py   models 6 and 7, labels and threshold tuning
src/clustering.py       model 8, choosing k, PCA, and clustering without borough
src/validation.py       5-fold cross-validation
src/metrics.py          MAE, RMSE, R², accuracy, precision, recall and F1 by hand
src/location.py         improved version: location features and the encoding pipeline
src/improved.py         improved version: boosting, comparisons, threshold on validation
src/plots.py            the lab figures
src/plots_improved.py   the figures of the improved version
src/main.py             command line entry point
tests/                  unit tests, lab numbers, and checks of the improved version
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

The 41 tests check the hand-written metrics on small examples, edge cases such as a model that never predicts "expensive", and the scores from the lab report. For the improved version they check that the encoder learns from training rows only, that the three splits do not overlap, that the test labels cannot change the threshold, and that the published numbers can be reproduced. To stay fast they train the forest with 10 trees; the full 100-tree run is behind the command line tool.

## What I learned and limitations

- One weak feature is not enough: `minimum_nights` alone gives an R² of about 0.
- Better features helped more than a better model. In the lab the forest beat linear regression by only $1.90 of average error; adding location saved another $2.56, and boosting then added nothing.
- About 40% of the price variation is still unexplained. Amenities, size, photos and listing text are not used.
- Expensive listings are still predicted too low: for the 1,051 test listings at $200 or more, the real average is $228. The lab forest predicts $162 and the forest with location $168.
- Very small k overfits in KNN: accuracy rises from 0.748 at k = 1 to 0.808 at k = 9.
- A threshold must be chosen on data that is not the test set. Doing it properly gave almost the same threshold and a gain of at most 0.006.
- The choice of k depends on the size rule. Without it, k = 9 has the highest silhouette (0.378), but its smallest cluster has only 106 listings. The borough result does not depend on this rule, because the borough columns are gone for every k.
- K-Means still separates mostly by a 0/1 column. It suits numeric data better than categories.
- Cross-validation uses all rows, as in the lab. It compares models and was not used to tune settings.
- The test rows are the lab's own, so they had been scored before. They were kept to make before and after comparable, and no setting was chosen from them.
- Listings above $277 were removed during cleaning, so the models say nothing about luxury prices.

## Data

`data/NYC_Airbnb_Cleaned.csv.gz` is the output of [Lab 11](https://github.com/Abdullah1018961/ai-lab-11-airbnb-data-cleaning), made from New York City Airbnb Open Data (Inside Airbnb, shared on Kaggle as `AB_NYC_2019`). The MIT licence covers the code, not the data.

---

**Abdullah Haider** · 2025(S)-CYS-69 · Section B<br>
CYS-241L Artificial Intelligence · Instructor: Hafiz Muhammad Mubashar Imran<br>
Department of Cyber Security, University of Engineering and Technology (UET), Lahore<br>
Previous lab: [cleaning this data](https://github.com/Abdullah1018961/ai-lab-11-airbnb-data-cleaning) · [All labs](https://github.com/Abdullah1018961/AI_ML_LAB_CYS_69)
