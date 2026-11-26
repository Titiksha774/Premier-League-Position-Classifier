"""
Premier League Player Position Classification
Machine Learning Project - University Level
Dataset: Premier League Player Stats 2025-26 (up to Game Day 31)
Task: Classify player positions (Midfielder, Defender, Forward, Goalkeeper) based on performance stats
"""

# ============================================================
# IMPORTS
# ============================================================
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, classification_report, confusion_matrix)

# Set a consistent colour palette
COLOURS = ['#2196F3', '#4CAF50', '#FF5722', '#9C27B0']
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'DejaVu Sans'

import os
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "data", "premier_league_complete_stats_until31thGameDayOnSeason2025-26.csv")
OUTPUT_DIR = os.path.join(HERE, "outputs") + os.sep
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# TASK 1 & 2: LOAD AND PREPROCESS DATA
# ============================================================
print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

if not os.path.exists(DATA_PATH):
    raise SystemExit(f"Dataset not found: {DATA_PATH}\n"
                     "Download it from Kaggle and put the CSV in the data/ folder (see README).")
df = pd.read_csv(DATA_PATH, encoding='latin1')

print(f"Dataset shape: {df.shape}")
print(f"Number of features: {df.shape[1] - 3} (excluding player_name, team_name, position)")
print(f"\nClass distribution (position):")
print(df['position'].value_counts())

# ---- Data Preprocessing ----
print("\n" + "=" * 60)
print("PREPROCESSING")
print("=" * 60)

# Drop non-feature columns
X = df.drop(columns=['player_name', 'team_name', 'position'])
y = df['position']

print(f"Missing values before imputation: {X.isnull().sum().sum()}")

# Handle missing values – fill with median (robust to outliers)
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)
X = pd.DataFrame(X_imputed, columns=X.columns)

print(f"Missing values after imputation: {X.isnull().sum().sum()}")

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)  # D=0, F=1, G=2, M=3
print(f"Encoded labels: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Standardise features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split (80/20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size:     {X_test.shape[0]}")

# ============================================================
# VISUALISE: Class distribution
# ============================================================
fig, ax = plt.subplots(figsize=(7, 4))
counts = df['position'].value_counts()
pos_labels = {'D': 'Defender', 'F': 'Forward', 'G': 'Goalkeeper', 'M': 'Midfielder'}
bars = ax.bar([pos_labels.get(p, p) for p in counts.index], counts.values,
              color=COLOURS, edgecolor='white', linewidth=1.2)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, str(val),
            ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.set_title('Class Distribution – Player Positions', fontsize=14, fontweight='bold', pad=12)
ax.set_xlabel('Position', fontsize=12)
ax.set_ylabel('Number of Players', fontsize=12)
ax.set_ylim(0, max(counts.values) * 1.15)
plt.tight_layout()
plt.savefig(OUTPUT_DIR + 'class_distribution.png', bbox_inches='tight')
plt.close()
print("Saved: class_distribution.png")

# ============================================================
# VISUALISE: Correlation heatmap (top 15 features by variance)
# ============================================================
top_features = pd.DataFrame(X_scaled, columns=X.columns)
top15 = top_features.var().nlargest(15).index.tolist()
fig, ax = plt.subplots(figsize=(11, 8))
corr = top_features[top15].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, linewidths=0.5, ax=ax, annot_kws={"size": 7})
ax.set_title('Feature Correlation Heatmap (Top 15 Features by Variance)', fontsize=13, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig(OUTPUT_DIR + 'correlation_heatmap.png', bbox_inches='tight')
plt.close()
print("Saved: correlation_heatmap.png")

# ============================================================
# TASK 3 & 4: MODEL IMPLEMENTATION AND TRAINING
# ============================================================
print("\n" + "=" * 60)
print("MODEL TRAINING")
print("=" * 60)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, C=1.0),
    'Decision Tree':       DecisionTreeClassifier(random_state=42, max_depth=10),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'SVM':                 SVC(kernel='rbf', C=1.0, random_state=42, probability=True)
}

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    print(f"\n  Training {name}...")

    # Training time
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    # Predictions
    y_pred = model.predict(X_test)

    # CV score
    cv_scores = cross_val_score(model, X_scaled, y_encoded, cv=cv, scoring='accuracy', n_jobs=-1)

    # Metrics
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    cm   = confusion_matrix(y_test, y_pred)

    results[name] = {
        'model':       model,
        'y_pred':      y_pred,
        'accuracy':    acc,
        'precision':   prec,
        'recall':      rec,
        'f1':          f1,
        'cm':          cm,
        'train_time':  train_time,
        'cv_mean':     cv_scores.mean(),
        'cv_std':      cv_scores.std(),
        'cv_scores':   cv_scores
    }

    print(f"    Accuracy:  {acc:.4f}")
    print(f"    Precision: {prec:.4f}")
    print(f"    Recall:    {rec:.4f}")
    print(f"    F1-Score:  {f1:.4f}")
    print(f"    CV Acc:    {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"    Train Time:{train_time:.4f}s")

# ============================================================
# TASK 5: PERFORMANCE EVALUATION – Confusion Matrices
# ============================================================
class_names = le.classes_  # ['D', 'F', 'G', 'M']
full_names  = [pos_labels[c] for c in class_names]

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
axes = axes.flatten()

for idx, (name, res) in enumerate(results.items()):
    cm = res['cm']
    ax = axes[idx]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=full_names, yticklabels=full_names,
                linewidths=0.5, linecolor='white',
                cbar_kws={'shrink': 0.8})
    ax.set_title(f'{name}\nAccuracy: {res["accuracy"]:.3f}', fontsize=11, fontweight='bold')
    ax.set_ylabel('Actual', fontsize=10)
    ax.set_xlabel('Predicted', fontsize=10)
    ax.tick_params(axis='x', rotation=30, labelsize=9)
    ax.tick_params(axis='y', rotation=0, labelsize=9)

plt.suptitle('Confusion Matrices – All Four Models', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(OUTPUT_DIR + 'confusion_matrices.png', bbox_inches='tight')
plt.close()
print("\nSaved: confusion_matrices.png")

# ============================================================
# TASK 7: COMPARATIVE ANALYSIS – Bar chart of all metrics
# ============================================================
metrics = ['accuracy', 'precision', 'recall', 'f1']
metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
model_names = list(results.keys())
x = np.arange(len(metric_labels))
width = 0.18

fig, ax = plt.subplots(figsize=(12, 6))
for i, (name, colour) in enumerate(zip(model_names, COLOURS)):
    vals = [results[name][m] for m in metrics]
    bars = ax.bar(x + i * width, vals, width, label=name, color=colour,
                  edgecolor='white', linewidth=0.8, alpha=0.9)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=7.5,
                fontweight='bold')

ax.set_xlabel('Metric', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Performance Comparison – All Four Models', fontsize=14, fontweight='bold', pad=12)
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(metric_labels, fontsize=11)
ax.set_ylim(0, 1.12)
ax.legend(fontsize=10, loc='upper right')
ax.yaxis.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig(OUTPUT_DIR + 'metrics_comparison.png', bbox_inches='tight')
plt.close()
print("Saved: metrics_comparison.png")

# ============================================================
# Cross-validation scores box plot
# ============================================================
fig, ax = plt.subplots(figsize=(8, 5))
cv_data = [results[n]['cv_scores'] for n in model_names]
bp = ax.boxplot(cv_data, patch_artist=True, notch=False,
                medianprops=dict(color='black', linewidth=2))
for patch, colour in zip(bp['boxes'], COLOURS):
    patch.set_facecolor(colour)
    patch.set_alpha(0.75)
ax.set_xticklabels(model_names, fontsize=10)
ax.set_ylabel('Cross-Validation Accuracy', fontsize=11)
ax.set_title('5-Fold Cross-Validation Accuracy Distribution', fontsize=13, fontweight='bold', pad=10)
ax.yaxis.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig(OUTPUT_DIR + 'cv_boxplot.png', bbox_inches='tight')
plt.close()
print("Saved: cv_boxplot.png")

# ============================================================
# Training time bar chart
# ============================================================
fig, ax = plt.subplots(figsize=(8, 4))
times = [results[n]['train_time'] for n in model_names]
bars = ax.bar(model_names, times, color=COLOURS, edgecolor='white', linewidth=1.2, alpha=0.9)
for bar, t in zip(bars, times):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
            f'{t:.3f}s', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_ylabel('Training Time (seconds)', fontsize=11)
ax.set_title('Model Training Time Comparison', fontsize=13, fontweight='bold', pad=10)
ax.yaxis.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig(OUTPUT_DIR + 'training_time.png', bbox_inches='tight')
plt.close()
print("Saved: training_time.png")

# ============================================================
# Feature importance (Random Forest)
# ============================================================
rf_model = results['Random Forest']['model']
importances = rf_model.feature_importances_
feat_df = pd.DataFrame({'feature': X.columns, 'importance': importances})
feat_df = feat_df.sort_values('importance', ascending=False).head(20)

fig, ax = plt.subplots(figsize=(9, 7))
bars = ax.barh(feat_df['feature'][::-1], feat_df['importance'][::-1],
               color='#4CAF50', edgecolor='white', linewidth=0.8, alpha=0.85)
ax.set_xlabel('Feature Importance (Gini Impurity Reduction)', fontsize=11)
ax.set_title('Top 20 Feature Importances – Random Forest', fontsize=13, fontweight='bold', pad=10)
ax.xaxis.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig(OUTPUT_DIR + 'feature_importance.png', bbox_inches='tight')
plt.close()
print("Saved: feature_importance.png")

# ============================================================
# PRINT FINAL SUMMARY TABLE
# ============================================================
print("\n" + "=" * 70)
print("FINAL RESULTS SUMMARY")
print("=" * 70)
print(f"{'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'CV Acc':>9} {'Time(s)':>9}")
print("-" * 70)
for name, res in results.items():
    print(f"{name:<22} {res['accuracy']:>9.4f} {res['precision']:>10.4f} "
          f"{res['recall']:>8.4f} {res['f1']:>8.4f} "
          f"{res['cv_mean']:>9.4f} {res['train_time']:>9.4f}")
print("=" * 70)

# Identify best model
best_model = max(results, key=lambda n: results[n]['f1'])
print(f"\nBest performing model: {best_model}")
print(f"  Accuracy:  {results[best_model]['accuracy']:.4f}")
print(f"  F1-Score:  {results[best_model]['f1']:.4f}")
print(f"  CV Accuracy: {results[best_model]['cv_mean']:.4f} ± {results[best_model]['cv_std']:.4f}")

# Save results dict for report generation
import json
summary = {}
for name, res in results.items():
    summary[name] = {
        'accuracy':  round(res['accuracy'], 4),
        'precision': round(res['precision'], 4),
        'recall':    round(res['recall'], 4),
        'f1':        round(res['f1'], 4),
        'cv_mean':   round(res['cv_mean'], 4),
        'cv_std':    round(res['cv_std'], 4),
        'train_time':round(res['train_time'], 4),
    }
with open(OUTPUT_DIR + 'results_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)

print("\nAll plots saved. Results summary saved to results_summary.json")
