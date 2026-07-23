# Titanic Survival Prediction — ML Engineer Project

A complete, reproducible classification pipeline that predicts passenger
survival on the Titanic, comparing three algorithms and identifying the
best performer with full justification.

**Dataset:** [Titanic — Machine Learning from Disaster](https://www.kaggle.com/c/titanic) (Kaggle)
891 real passenger records, 12 original features.

## Files

| File | Description |
|---|---|
| `titanic_ml_pipeline.py` | Full pipeline: load → preprocess → feature engineer → train 3 models → evaluate → conclude |
| `train.csv` | Raw dataset |
| `outputs/model_comparison.csv` | Final metrics table for all 3 models |
| `outputs/charts/` | All 7 generated charts (heatmap, importance, comparison, ROC, confusion matrices) |

Run with: `python3 titanic_ml_pipeline.py`

---

## Step 1 — Load, Explore & Preprocess

The raw data has 891 rows and these missing values: `Age` (177, ~20%),
`Cabin` (687, ~77%), `Embarked` (2, ~0.2%).

**Preprocessing decisions:**

1. **Dropped `Cabin`**, but first extracted a binary `HasCabin` flag — too
   sparse (77% missing) to impute reliably, but cabin presence itself
   correlates with survival (it's a proxy for ticket class/fare).
2. **Imputed `Age`** using the median *within each `Pclass` + `Sex` group*,
   rather than a single global median — age distributions genuinely differ
   across these groups (e.g. 1st-class passengers skew older), so this is
   more accurate than blanket imputation.
3. **Imputed `Embarked`** with the mode (`S`) — only 2 missing values,
   negligible impact regardless of method.
4. **Dropped `PassengerId`, `Name`, `Ticket`** as raw columns — these are
   identifiers/free text with no generalizable signal on their own. Before
   dropping `Name`, extracted the passenger's **`Title`** (Mr/Mrs/Miss/
   Master/Rare), which is a strong proxy for age, gender, and social status.
5. **Encoded categoricals:** `Sex` is binary → label-encoded (0/1).
   `Embarked` and `Title` are nominal with no inherent order → one-hot
   encoded (`drop_first=True` to avoid the dummy variable trap).
6. **Train/test split:** 80/20, **stratified** on `Survived` so both sets
   keep the same ~38% survival ratio as the full dataset.

## Step 2 — Feature Engineering

Engineered two new features from existing columns:
- `FamilySize` = `SibSp` + `Parch` + 1 (total people traveling together)
- `IsAlone` = 1 if `FamilySize` == 1 (solo travelers had different
  evacuation dynamics than families)

**Feature importance** was assessed two ways — Pearson correlation with
`Survived`, and Random Forest's built-in importance scores. Both agree on
the strongest signals: **`Sex`, `Title`, `Pclass`, `Fare`, and `HasCabin`**
— consistent with the historical "women and children first" + class-based
priority pattern during the evacuation.

**No features were dropped** at this stage. With only ~15 final features
and 891 rows, the dataset is small enough that mild redundancy (e.g.
`SibSp`/`Parch` overlapping with `FamilySize`) isn't a meaningful overfitting
risk — Logistic Regression's L2 regularization and Random Forest's feature
subsampling both handle it gracefully. Pruning matters more on
high-dimensional datasets, which this isn't.

## Step 3 — Three Models Trained

| Model | Notes |
|---|---|
| Logistic Regression | Trained on **scaled** features (`StandardScaler`) — gradient-based, sensitive to feature scale |
| Random Forest (300 trees, max_depth=6) | Trained on unscaled features — tree splits are scale-invariant |
| K-Nearest Neighbors (k=9) | Trained on **scaled** features — distance-based, highly sensitive to scale |

## Step 4 — Model Comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **K-Nearest Neighbors** | **0.838** | 0.794 | **0.783** | **0.788** | 0.851 |
| Logistic Regression | 0.838 | **0.803** | 0.768 | 0.785 | **0.872** |
| Random Forest | 0.821 | 0.794 | 0.725 | 0.758 | 0.847 |

See `outputs/charts/04_model_comparison.png` and `05_roc_curves.png`.

## Step 5 — Best Model & Conclusion

**Best model: K-Nearest Neighbors** (highest F1-score, tied-best accuracy),
with **Logistic Regression as a very close second** (best ROC-AUC, meaning
it ranks survivors vs non-survivors slightly better across all thresholds).

Confusion matrix for KNN (`outputs/charts/06_confusion_matrix_best_model.png`):
96 true negatives, 14 false positives, 15 false negatives, 54 true positives.

**Why KNN performed best here:** after scaling, the Titanic feature space
has well-separated local clusters by survival outcome (e.g. "1st-class
woman" vs "3rd-class man" form distinct neighborhoods), which plays directly
to KNN's strength of using local similarity rather than a global decision
boundary. Random Forest, despite being a more powerful model in general,
likely **overfit slightly less optimally** here given the small dataset
(891 rows) and shallow tree depth constraint (max_depth=6) — with more data
or deeper trees it would typically edge out the simpler models.

**5-line conclusion:**
1. All three models perform respectably (82–84% accuracy), confirming that
   `Sex`, `Pclass`, `Title`, and `Fare` are strong, learnable predictors of
   survival.
2. KNN and Logistic Regression are essentially tied and both outperform
   Random Forest on this particular dataset size and feature set.
3. Logistic Regression's superior ROC-AUC makes it the safer choice if the
   decision threshold needs tuning later (e.g. for a cost-sensitive use case).
4. KNN's strong F1-score reflects a good precision/recall balance — useful
   when both false positives and false negatives carry similar costs.
5. For production, Logistic Regression would be the most interpretable and
   maintainable choice; KNN and Random Forest trade some interpretability
   for marginal performance differences that aren't decisive at this scale.
