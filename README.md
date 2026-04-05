# 🍽️ Restaurant Tips Analysis

A data science miniproject using the **Seaborn `tips` dataset**, covering the core topics of CSL8023 Applied Data Science.

---

## 📁 Project Structure

```
ads/
├── restaurant_tips_analysis.ipynb   ← Main notebook (all topics)
├── generate_notebook.py             ← Script that builds the notebook
├── requirements.txt                 ← Python dependencies
├── report.md                        ← Project report
└── README.md                        ← This file
```

---

## 📋 Topics Covered

| # | Topic | What's Done |
|---|-------|-------------|
| 1 | **Descriptive Statistics** | count, mean, median, std — numeric & categorical |
| 2 | **Data Cleaning** | Missing value imputation, duplicate removal, format standardization |
| 3 | **Inferential Statistics** | T-test (gender vs tip), ANOVA (day vs tip), Chi-square (smoker vs time) |
| 4 | **Data Visualization** | Barplot, boxplot, heatmap, scatterplot |
| 5 | **SMOTE** | Binary classification (high/low tip), class balancing, Logistic Regression |
| 6 | **Outlier Detection** | IQR method, Z-score method, Winsorization |
| 7 | **Data Science Lifecycle** | Problem → Data → EDA → Model → Evaluation narrative |

---

## 📦 Dataset

Loaded directly via Seaborn — no manual download needed.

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

> **244 rows × 7 columns**

---

## 🚀 Getting Started

```bash
# 1. Activate virtual environment
source .venv/scripts/activate    # Windows/Git Bash
# or
.venv\Scripts\activate           # Windows CMD

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch notebook
jupyter notebook restaurant_tips_analysis.ipynb
```

Then: **Kernel → Restart & Run All**

---

## 🛠️ Dependencies

```
pandas, numpy, seaborn, matplotlib
scipy, scikit-learn, imbalanced-learn, jupyter
```

---

## 🔑 Key Results

- Mean tip: **$3.00** | Median: **$2.90**
- Gender has **no significant effect** on tip amount (t-test, p > 0.05)
- Day of week **significantly affects** tips (ANOVA, p < 0.05)
- SMOTE balanced the training set and improved minority class recall
- IQR detected outliers in both `total_bill` and `tip`; treated via Winsorization
