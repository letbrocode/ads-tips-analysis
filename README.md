# 🍽️ Restaurant Tips Analysis

A comprehensive Applied Data Science miniproject covering all 8 core syllabus topics using the **Seaborn `tips` dataset**.

---

## 📁 Project Structure

```
ads/
├── restaurant_tips_analysis.ipynb   ← Main notebook (all 8 topics)
├── requirements.txt                 ← Python dependencies
└── README.md                        ← This file
```

---

## 📋 Topics Covered

| # | Topic | Techniques Used |
|---|-------|----------------|
| 1 | **Descriptive Statistics** | Mean, median, std, skewness, kurtosis, frequency distributions |
| 2 | **Data Cleaning** | Missing value imputation, duplicate removal, format standardization, z-score scaling |
| 3 | **Inferential Statistics** | T-test, One-way ANOVA, Chi-square test, Pearson correlation |
| 4 | **Data Visualization** | Pairplot, barplot, boxplot, heatmap, violinplot, scatterplot |
| 5 | **SMOTE** | Synthetic oversampling, Logistic Regression, before/after comparison |
| 6 | **Outlier Detection** | IQR method, Z-score method, Winsorization (capping) |
| 7 | **Time Series Forecasting** | Seasonal decomposition, ADF test, ARIMA(2,1,2) |
| 8 | **Data Science Lifecycle** | End-to-end narrative from problem definition to deployment |

---

## 📦 Dataset

The **Seaborn `tips` dataset** is loaded directly via the library — no manual download required.

```python
import seaborn as sns
df = sns.load_dataset('tips')
```

| Column | Type | Description |
|--------|------|-------------|
| `total_bill` | float | Total bill amount ($) |
| `tip` | float | Tip amount ($) |
| `sex` | category | Male / Female |
| `smoker` | category | Yes / No |
| `day` | category | Thur / Fri / Sat / Sun |
| `time` | category | Lunch / Dinner |
| `size` | int | Party size |

> **244 rows × 7 columns** (+ derived features `tip_pct`, `high_tip`)

---

## 🚀 Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the notebook

```bash
jupyter notebook restaurant_tips_analysis.ipynb
```

Or open it directly in **VS Code** with the Jupyter extension.

### 3. Run all cells

`Kernel → Restart & Run All`

---

## 🛠️ Dependencies

```
pandas        ≥ 1.5.0
numpy         ≥ 1.23.0
seaborn       ≥ 0.12.0
matplotlib    ≥ 3.6.0
scipy         ≥ 1.9.0
scikit-learn  ≥ 1.1.0
imbalanced-learn ≥ 0.10.0
statsmodels   ≥ 0.14.0
```

---

## 🔑 Key Findings

- **Total bill and tip** have a strong positive correlation (r ≈ 0.68)
- **Gender does not significantly affect** tip amount (t-test, p > 0.05)
- **Day of the week significantly affects** tips (ANOVA, p < 0.05) — weekends are higher
- **SMOTE** improved minority class recall in the high-tip classifier
- **ARIMA(2,1,2)** successfully captured weekly seasonality in the simulated tip time series

---

## 📝 Notes

- Missing values are **artificially injected** (~5%) with a fixed random seed for reproducibility, then imputed — demonstrating a real-world cleaning workflow.
- The time series in Topic 7 is **synthetically simulated** (the `tips` dataset has no timestamps). Dates are assigned to daily averages with realistic day-of-week patterns.
