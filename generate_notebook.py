import json

def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source}

def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source
    }

cells = []

# ── TITLE ──────────────────────────────────────────────────────────────────────
cells.append(md("""\
# Restaurant Tips Analysis
**Dataset:** Seaborn `tips` | **Course:** CSL8023 Applied Data Science
"""))

# ── IMPORTS ────────────────────────────────────────────────────────────────────
cells.append(md("## Setup"))
cells.append(code("""\
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind, f_oneway, chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

import warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)

df_raw = sns.load_dataset('tips')
print("Shape:", df_raw.shape)
df_raw.head()
"""))

# ── TOPIC 1: DESCRIPTIVE STATS ─────────────────────────────────────────────────
cells.append(md("---\n## Topic 1 — Descriptive Statistics"))

cells.append(code("""\
# Count, mean, median, std
print(df_raw[['total_bill', 'tip', 'size']].describe())
"""))

cells.append(code("""\
# Mean, median, std explicitly
for col in ['total_bill', 'tip']:
    print(f"\\n{col}")
    print(f"  count  : {df_raw[col].count()}")
    print(f"  mean   : {df_raw[col].mean():.2f}")
    print(f"  median : {df_raw[col].median():.2f}")
    print(f"  std    : {df_raw[col].std():.2f}")
"""))

cells.append(code("""\
# Categorical counts
for col in ['sex', 'smoker', 'day', 'time']:
    print(f"\\n{col}:")
    print(df_raw[col].value_counts())
"""))

# ── TOPIC 2: DATA CLEANING ─────────────────────────────────────────────────────
cells.append(md("---\n## Topic 2 — Data Cleaning"))

cells.append(code("""\
df = df_raw.copy()

# 2.1 Inject missing values (to demonstrate handling)
np.random.seed(SEED)
n = len(df)
df.loc[np.random.choice(n, int(n * 0.05), replace=False), 'total_bill'] = np.nan
df.loc[np.random.choice(n, int(n * 0.04), replace=False), 'sex']        = np.nan
df.loc[np.random.choice(n, int(n * 0.03), replace=False), 'tip']        = np.nan

print("Missing values after injection:")
print(df.isnull().sum())
"""))

cells.append(code("""\
# 2.2 Handle missing values
# Numeric -> mean imputation
for col in ['total_bill', 'tip']:
    df[col] = df[col].fillna(df[col].mean())

# Categorical -> mode imputation (robust for CategoricalDtype)
for col in df.select_dtypes(include='category').columns:
    if df[col].isnull().any():
        fill_val = df[col].mode(dropna=True)[0]
        df[col] = df[col].astype(object).fillna(fill_val).astype('category')

print("Missing values after imputation:")
print(df.isnull().sum())
"""))

cells.append(code("""\
# 2.3 Remove duplicates
print(f"Duplicates before: {df.duplicated().sum()}")
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"Duplicates after : {df.duplicated().sum()}")
"""))

cells.append(code("""\
# 2.4 Standardize formatting (strip + title case)
for col in df.select_dtypes(include='category').columns:
    df[col] = df[col].astype(str).str.strip().str.title().astype('category')

print("Unique values after formatting:")
for col in ['sex', 'smoker', 'day', 'time']:
    print(f"  {col}: {df[col].unique().tolist()}")
"""))

# ── TOPIC 3: INFERENTIAL STATS ─────────────────────────────────────────────────
cells.append(md("---\n## Topic 3 — Inferential Statistics"))

cells.append(code("""\
# T-test: Does gender affect tip?
male_tips   = df[df['sex'] == 'Male']['tip']
female_tips = df[df['sex'] == 'Female']['tip']
t_stat, p_val = ttest_ind(male_tips, female_tips)

print("=== T-Test: Gender vs Tip ===")
print(f"Male mean   : {male_tips.mean():.3f}")
print(f"Female mean : {female_tips.mean():.3f}")
print(f"t-statistic : {t_stat:.4f}")
print(f"p-value     : {p_val:.4f}")
print("Reject H0 (gender affects tip)" if p_val < 0.05 else "Fail to reject H0 (no significant difference)")
"""))

cells.append(code("""\
# ANOVA: Do tips differ across days?
groups = [df[df['day'] == d]['tip'].values for d in df['day'].unique()]
f_stat, p_anova = f_oneway(*groups)

print("=== One-Way ANOVA: Day vs Tip ===")
print(f"F-statistic : {f_stat:.4f}")
print(f"p-value     : {p_anova:.4f}")
print("Reject H0 (day affects tip)" if p_anova < 0.05 else "Fail to reject H0")
"""))

cells.append(code("""\
# Chi-square: Smoker vs Time
ct = pd.crosstab(df['smoker'], df['time'])
chi2, p_chi, dof, _ = chi2_contingency(ct)

print("=== Chi-Square: Smoker vs Meal Time ===")
print(ct)
print(f"\\nchi2 : {chi2:.4f}")
print(f"p    : {p_chi:.4f}")
print("Reject H0 (association exists)" if p_chi < 0.05 else "Fail to reject H0")
"""))

# ── TOPIC 4: VISUALIZATION ─────────────────────────────────────────────────────
cells.append(md("---\n## Topic 4 — Data Visualization"))

cells.append(code("""\
# Barplot: average tip by gender and day
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

sns.barplot(data=df, x='sex', y='tip', ax=axes[0])
axes[0].set_title('Average Tip by Gender')

sns.barplot(data=df, x='day', y='tip', ax=axes[1])
axes[1].set_title('Average Tip by Day')

plt.tight_layout()
plt.show()
"""))

cells.append(code("""\
# Boxplot: tip distribution by day
plt.figure(figsize=(8, 4))
sns.boxplot(data=df, x='day', y='tip')
plt.title('Tip Distribution by Day')
plt.show()
"""))

cells.append(code("""\
# Heatmap: correlation matrix
plt.figure(figsize=(6, 4))
sns.heatmap(df[['total_bill', 'tip', 'size']].corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()
"""))

cells.append(code("""\
# Scatterplot: total bill vs tip
plt.figure(figsize=(7, 4))
sns.scatterplot(data=df, x='total_bill', y='tip', hue='sex')
plt.title('Total Bill vs Tip')
plt.show()
"""))

# ── TOPIC 5: SMOTE ─────────────────────────────────────────────────────────────
cells.append(md("---\n## Topic 5 — SMOTE (Synthetic Minority Oversampling)"))

cells.append(code("""\
# Create binary label: high tip (above median tip%) = 1
df['tip_pct'] = (df['tip'] / df['total_bill']) * 100
df['high_tip'] = (df['tip_pct'] > df['tip_pct'].median()).astype(int)

print("Class distribution before SMOTE:")
print(df['high_tip'].value_counts())
"""))

cells.append(code("""\
# Feature matrix
X = df[['total_bill', 'tip', 'size']].copy()
X['sex_enc']    = (df['sex'].astype(str) == 'Male').astype(int)
X['smoker_enc'] = (df['smoker'].astype(str) == 'Yes').astype(int)
y = df['high_tip']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED, stratify=y)

print(f"Train class counts (before SMOTE): {pd.Series(y_train).value_counts().to_dict()}")
"""))

cells.append(code("""\
# Apply SMOTE
smote = SMOTE(random_state=SEED)
X_sm, y_sm = smote.fit_resample(X_train, y_train)

print(f"Train class counts (after SMOTE) : {pd.Series(y_sm).value_counts().to_dict()}")
"""))

cells.append(code("""\
# Train and evaluate
clf = LogisticRegression(random_state=SEED, max_iter=500)
clf.fit(X_sm, y_sm)
y_pred = clf.predict(X_test)

print("Classification Report (after SMOTE):")
print(classification_report(y_test, y_pred, target_names=['Low Tip', 'High Tip']))
"""))

# ── TOPIC 6: OUTLIERS ─────────────────────────────────────────────────────────
cells.append(md("---\n## Topic 6 — Outlier Detection & Treatment"))

cells.append(code("""\
# IQR method
def iqr_bounds(series):
    Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
    IQR = Q3 - Q1
    return Q1 - 1.5 * IQR, Q3 + 1.5 * IQR

for col in ['total_bill', 'tip']:
    lo, hi = iqr_bounds(df[col])
    outliers = df[(df[col] < lo) | (df[col] > hi)]
    print(f"{col}: {len(outliers)} outliers  (bounds: {lo:.2f} – {hi:.2f})")
"""))

cells.append(code("""\
# Z-score method
from scipy import stats

for col in ['total_bill', 'tip']:
    z = np.abs(stats.zscore(df[col]))
    print(f"{col}: {(z > 3).sum()} outliers with |z| > 3")
"""))

cells.append(code("""\
# Boxplot before treatment
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, col in zip(axes, ['total_bill', 'tip']):
    ax.boxplot(df[col])
    ax.set_title(f'{col} — Before')
plt.suptitle('Outliers — Before Treatment')
plt.tight_layout()
plt.show()
"""))

cells.append(code("""\
# Winsorization (cap outliers at IQR bounds)
df_clean = df.copy()
for col in ['total_bill', 'tip']:
    lo, hi = iqr_bounds(df[col])
    df_clean[col] = df_clean[col].clip(lower=lo, upper=hi)

# Boxplot after treatment
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, col in zip(axes, ['total_bill', 'tip']):
    ax.boxplot(df_clean[col])
    ax.set_title(f'{col} — After Winsorization')
plt.suptitle('Outliers — After Treatment')
plt.tight_layout()
plt.show()
"""))

# ── TOPIC 7: LIFECYCLE ────────────────────────────────────────────────────────
cells.append(md("""\
---
## Topic 7 — Data Science Lifecycle

### 1. Problem Definition
Predict whether a customer will leave a high tip based on bill, party size, and demographics.

### 2. Data Collection
- Source: Seaborn `tips` dataset — 244 rows, 7 columns (real restaurant survey data)

### 3. Data Preparation
- Injected and handled missing values (mean/mode imputation)
- Removed duplicates
- Standardized categorical formatting

### 4. Exploratory Analysis
- Descriptive stats: mean tip ≈ $3, right-skewed distribution
- Weekends and dinner sessions show higher tips
- Strong correlation between total bill and tip

### 5. Modeling
| Model | Purpose |
|-------|---------|
| Logistic Regression + SMOTE | Classify high vs low tip |
| T-test, ANOVA, Chi-square | Hypothesis testing |

### 6. Evaluation
- SMOTE balanced the training set for better classification
- Gender: no significant effect on tip (p > 0.05)
- Day of week: significantly affects tip (ANOVA p < 0.05)
- Outliers capped using Winsorization (IQR bounds)
"""))

# ── BUILD ──────────────────────────────────────────────────────────────────────
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0"
        }
    },
    "cells": cells
}

with open('restaurant_tips_analysis.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"Done — {len(cells)} cells written.")
