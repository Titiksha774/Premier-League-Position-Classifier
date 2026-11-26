# Premier League Player Position Classifier

Predicts a Premier League player's position (**Goalkeeper, Defender, Midfielder or Forward**) from their season statistics, and compares four classification models. Made for my Machine Learning and Predictive Analytics module (semester 6).

## Data

Premier League player statistics for the **2025-26 season, up to game day 31** (Kaggle): **517 players** and **96 numerical features** covering attacking (goals, xG, shots on target), defensive (tackles, clearances, saves) and passing stats.

| Position | Players |
|---|---:|
| Midfielder | 213 |
| Defender | 172 |
| Forward | 97 |
| Goalkeeper | 35 |

The CSV is **not included** in this repository. Download `premier_league_complete_stats_until31thGameDayOnSeason2025-26.csv` from Kaggle and put it in a `data/` folder next to `ml_project.py`.

## Method

1. Drop the name and team columns, fill missing values with the median, encode the position labels and standardise the features.
2. Stratified 80/20 train/test split (413 / 104 players).
3. Train **Logistic Regression, Decision Tree (max depth 10), Random Forest (100 trees) and SVM (RBF kernel)**.
4. Evaluate each model with accuracy, weighted precision, recall and F1 on the test set, plus **5-fold stratified cross-validation**.
5. Plot class balance, feature correlations, confusion matrices, a metric comparison, cross-validation spread, training time, and Random Forest feature importances.

## Results

| Model | Accuracy | Precision | Recall | F1 | 5-fold CV accuracy |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 76.0% | 77.1% | 76.0% | 76.1% | 75.8% ± 2.1% |
| Decision Tree | 66.3% | 66.0% | 66.3% | 66.1% | 69.1% ± 2.9% |
| **Random Forest** | **77.9%** | **78.2%** | **77.9%** | **77.8%** | **76.0% ± 1.9%** |
| SVM (RBF) | 76.0% | 78.1% | 76.0% | 75.3% | 74.7% ± 1.2% |

Random Forest did best overall. All four models classify goalkeepers almost perfectly. Most errors come from confusing midfielders with defenders and forwards, whose stats overlap.

![Confusion matrices](figures/confusion_matrices.png)

![Metric comparison](figures/metrics_comparison.png)

![Random Forest feature importances](figures/feature_importance.png)

The other charts (class distribution, correlation heatmap, cross-validation boxplot, training time) are in [`figures/`](figures/). The full write-up is in [`ML_Report_Premier_League.docx`](ML_Report_Premier_League.docx).

## How to run

```bash
pip install -r requirements.txt
python ml_project.py
```

The script prints the metrics for each model and saves the charts and `results_summary.json` to `outputs/`.

**Note:** the imputer and scaler are fitted on the whole dataset before the train/test split. Fitting them on the training set only, for example in a scikit-learn `Pipeline`, would give a slightly stricter estimate.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, seaborn.
