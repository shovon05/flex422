# Viva Notes — Software Code Quality Prediction (CSE422)

**Student:** Imtiaz Ahmed Shovon · **ID:** 24101341 · **Section:** 07 · **Lab Group:** 02 · **Fall 2026**

This guide explains every step of `CSE422_Project_Notebook.ipynb` in plain language (with quick Java analogies where helpful), followed by likely viva questions and short answers.

---

## 1. Quick Java-to-Python Cheat Sheet

| Python / ML Concept | Plain Meaning / Java Analogy |
|---|---|
| `DataFrame` (`pandas`) | Like a typed spreadsheet / `List<Map<String, Object>>` with columns and rows. |
| `Series` | One single column of a `DataFrame`. |
| `np.ndarray` (`numpy`) | Fast numeric array (like `double[]` or `double[][]`). |
| `NaN` | Missing/blank numeric value (similar to `null` for numbers). |
| `fit(data)` | **Learn** statistics or model parameters from data (e.g., compute medians or train weights). |
| `transform(data)` | **Apply** what was learned (e.g., fill blanks using the saved medians). |
| `fit_transform(data)` | Do `fit` and then `transform` on the same data — **only ever call this on training data**. |
| `predict(data)` | Output the predicted class number (`0`, `1`, or `2`). |
| `predict_proba(data)` | Output 3 probabilities summing to `1.0`, one per class (`[P(Low), P(Medium), P(High)]`). |
| `Pipeline([...])` | A chain of steps executed in order (like chaining data-processing stages), so cross-validation automatically refits every step inside each fold. |
| `random_state=42` | Seed for the random number generator (like `new Random(42)` in Java) so results stay reproducible every run. |

---

## 2. Step-by-Step Walkthrough of the Notebook

### Step 1 — Setup & Dataset Loading
- Loads `cse422_sec07_labGroup_02.csv` (tries local disk first, then GitHub raw URL, then Colab file upload).
- Computes SHA-256 hash so we can verify the original CSV was never modified.
- **Facts verified in code:** `1,600` rows, `9` columns (`8` features + `1` target `Quality_Label`).
  - Target counts: `Low` = `533` (`33.3%`), `Medium` = `501` (`31.3%`), `High` = `566` (`35.4%`).
  - `Has_Unit_Tests`: `No` = `820`, `Yes` = `780`.

### Step 2 — Exploratory Data Analysis (EDA)
Five charts explain the dataset before touching any model:
1. **Class count chart:** Classes are nearly balanced (~31%–35% each), so we do **not** need oversampling/SMOTE.
2. **Missing value chart:** `Lines_of_Code`, `Code_Churn`, and `Comment_Density` each have `80` blank cells (`240` cells across `229` rows). `Code_Churn` also has `31` negative values.
3. **Histograms:** Most features spread almost flat across their range; `Code_Churn` is bell-shaped with a negative tail; `Num_Bugs` leans toward smaller counts.
4. **Correlation heatmap:** Strongest feature-to-feature `|r|` is only `0.077` (no duplicate/redundant features). Strongest feature-to-target `|r|` is only `0.035` (`Has_Unit_Tests`) — very weak linear relationship.
5. **Features across classes:** Boxplots for `Low`, `Medium`, and `High` overlap heavily across all 7 numeric features, and unit-test percentage is similar across classes.

### Step 3 — Null and Duplicate Values
- **Duplicate check:** `0` exact duplicate rows found, so nothing is dropped.
- **Negative `Code_Churn`:** `31` values are below `0` (lowest `-64.28`). Because code churn is usually a non-negative amount of change, we **assume** negative values are invalid and replace them with `NaN`.
- After this step, `Code_Churn` has `111` missing values (`80 + 31`), giving `271` missing cells across `258` rows.
- We do **not** edit the CSV on disk — only a copy (`cleaned_data`) in memory.

### Step 4 — Train / Test Split
- `train_test_split(..., test_size=0.30, random_state=42, stratify=all_labels_raw)`
- Splits into **`1,120` training rows (70%)** and **`480` test rows (30%)**.
- **`stratify=all_labels_raw`** keeps the exact same Low/Medium/High percentages in both training and test sets.
- Done **before** fitting any imputer, feature selector, or scaler so test data cannot leak into training decisions.

### Step 5 — Null Filling (Median Imputation)
- `SimpleImputer(strategy="median")` is **fitted on training numeric columns only**, then applied to fill missing values in both training and test sets.
- **Why median instead of mean?** The median is less affected by very large or extreme values.
- **Why fit on training only?** Otherwise test-set values would slightly influence the imputed numbers (data leakage).

### Step 6 — Encoding Categorical Values
- `Has_Unit_Tests`: `"No" → 0`, `"Yes" → 1`.
- `Quality_Label`: `"Low" → 0`, `"Medium" → 1`, `"High" → 2`.
- Models need numbers, not strings.

### Step 7 — Feature Selection (Training Data Only)
- Checked on `training_features` only:
  - **ANOVA F-test (`f_classif`)** for the 7 numeric features: every p-value is between `0.32` and `0.90` (none are statistically strong).
  - **Chi-square test** for `Has_Unit_Tests`: `score = 4.74`, `p = 0.094`, `|r| = 0.051`.
  - **Highest pairwise feature correlation:** `0.071` (no redundant features).
- **Decision:** Keep all `8` features so we do not throw away information or rely on too few columns.

### Step 8 — Feature Scaling (`StandardScaler`)
- Formula: `z = (x - training_mean) / training_std`.
- Fitted on **training data only**, then applied to transform test data.
- **Used by:** Logistic Regression, KNN, Neural Network, and K-means (because distance and gradient-based models get distorted when `Lines_of_Code` reaches `10,000` while `Comment_Density` stays below `1.0`).
- **Not needed by:** Decision Tree (only compares order `< / >` within one column) and Gaussian Naive Bayes (estimates a separate mean and variance for each column).

### Step 9 — Models & Tuning (All Using CV / Val on Training Data Only)
Inside `GridSearchCV` (5-fold stratified CV, scoring=`f1_macro`), we wrap `SimpleImputer` and `StandardScaler` inside a **`Pipeline`** so every fold learns its own medians and scaling strictly from its own training fold.

1. **Majority Baseline (`DummyClassifier(strategy="most_frequent")`):** Always guesses `High`. Gets `0.354` Accuracy, `0.174` Macro F1, `0.500` AUC.
2. **Logistic Regression:** Linear model. Tuned regularization strength (`alpha = 10.0`, 5-fold CV Macro F1 = `0.323`). Test: Acc `0.352`, Prec `0.347`, Rec `0.345`, F1 `0.334`, AUC `0.512`.
3. **KNN:** Looks at the `K` closest scaled modules and takes a majority vote. Tuned `K` over `[3, 5, 7, 11, 15, 21]` → picked `K = 5` (CV F1 = `0.339`). Test: Acc `0.335`, Prec `0.334`, Rec `0.339`, F1 `0.330`, AUC `0.490`.
4. **Decision Tree:** Learns if-else split rules (no scaling). Tuned `max_depth` and `min_samples_leaf` → picked `max_depth=None, min_samples_leaf=5` (CV F1 = `0.326`). Test: Acc `0.317`, Prec `0.315`, Rec `0.316`, F1 `0.315`, AUC `0.483`.
5. **Gaussian Naive Bayes:** Uses Bayes' rule assuming bell-shaped, conditionally independent features (no scaling, default settings). Test: Acc `0.358`, Prec `0.352`, Rec `0.352`, F1 `0.343`, AUC `0.520`.
6. **Neural Network (Keras `Sequential`):**
   - `Dense` layers with `ReLU` activation → `Dense(3, activation="softmax")` output (3 probabilities summing to 1).
   - `Adam(learning_rate=0.001)` optimizer, `SparseCategoricalCrossentropy` loss (used when targets are integers `0, 1, 2`).
   - Carved out an 80/20 inner split from **training data only** (`896` inner-train / `224` inner-val), fitted imputer + scaler **only on the 896 inner-train rows**, and used `EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)`.
   - Tried 3 sizes: `(8,)` → val F1 `0.307`, **`(16,)` → val F1 `0.332` (best epoch `28`)**, `(16, 8)` → val F1 `0.327`.
   - Test: Acc `0.379` (`182/480`), Prec `0.378`, Rec `0.376`, F1 `0.375`, AUC `0.521`.
   - Loss curve stays close to random guessing (`ln(3) ≈ 1.099`).

### Step 10 — Unsupervised Learning: K-means
- **Removed `Quality_Label` completely.** Imputed and scaled all `1,600` feature rows without touching any label.
- Swept `k = 2..10`: inertia decreased smoothly (no sharp elbow), silhouette peaked at `k = 2` (`0.131`), indicating very weak cluster separation.
- Ran `k = 3`: silhouette = `0.109`, **Adjusted Rand Index (ARI) = `-0.0005`** (`0` means random agreement, `1` means perfect agreement).
- Contingency table showed every cluster holds a roughly even mix of Low, Medium, and High.
- 2D PCA (`27.4%` cumulative variance explained) showed all three true classes overlapping completely.
- **Key rule:** Cluster numbers `0, 1, 2` are arbitrary IDs — NOT `Low`, `Medium`, `High`.

### Step 11 — Evaluation & Honest Conclusion
- **Confusion Matrix:** rows = actual class, columns = predicted class; diagonal = correct predictions. All models spread guesses across off-diagonal cells.
- **ROC Curve & AUC:** One-vs-rest macro average across the 3 classes. `0.50` = random guessing; `1.00` = perfect. Every model hugs the diagonal (`0.483` to `0.521`).
- **Conclusion:** Neural Network had the highest test Macro F1 (`0.375`), **but no model beats random guessing in a strong or reliable way**: inner validation F1 was only `0.332`, test AUC is only `0.521`, and `182` vs. `170` correct rows out of `480` is tiny enough to be sampling fluctuation. The signal in these 8 metrics is **very weak** (we do *not* claim the labels are proven random).

---

## 3. Likely Viva Questions & Crisp Answers

**Q1. What is the problem and target variable?**  
Predicting software module quality (`Quality_Label`: `Low`, `Medium`, or `High`) from 8 source-code metrics. Because the target has 3 discrete categories, this is a **multi-class classification** problem.

**Q2. Why did you split the data BEFORE imputation and scaling?**  
To prevent **data leakage**. If we computed medians or means using the whole dataset, information from the test set would sneak into the training process and make evaluation look cleaner than it really is.

**Q3. Why did you put `SimpleImputer` and `StandardScaler` inside a `Pipeline` during `GridSearchCV`?**  
In 5-fold cross-validation, each fold holds out a validation slice. Putting them inside `Pipeline` ensures each fold fits its own median and scaling on only that fold's training rows.

**Q4. Why did you treat negative `Code_Churn` as missing?**  
There are 31 negative values in `Code_Churn` (min `-64.28`). Because churn normally counts changes (lines added/edited), negative values are suspicious. We clearly state this is an **assumption**, recode them to `NaN`, and fill them with the training median — without modifying the raw CSV file.

**Q5. Why didn't you drop weak features during feature selection?**  
Every feature had weak correlations (`|r| <= 0.051` on training data) and none were redundant duplicates (max pairwise `|r| = 0.071`). Dropping features arbitrarily would leave very few columns and wouldn't help, so we kept all 8 features.

**Q6. Why did you scale features for KNN, Logistic Regression, Neural Network, and K-means, but NOT Decision Tree?**  
KNN and K-means compute Euclidean distances, and Logistic Regression / Neural Networks optimize weights using gradients — large columns like `Lines_of_Code` (up to `9,998`) would overpower small columns like `Comment_Density` (`0.1–1.0`). Decision Trees split one column at a time using thresholds (`<=`), so multiplying a column by 1,000 doesn't change the tree. Gaussian Naive Bayes models each feature's own mean and variance independently.

**Q7. Why did the Majority Baseline get `0.354` Accuracy but only `0.174` Macro F1?**  
It always predicts `High`, which happens to be `35.4%` of the test set (170/480). For `Low` and `Medium`, recall and F1 are `0.000`. Macro F1 averages `(0.000 + 0.000 + 0.523) / 3 = 0.174`, exposing that a dumb majority guesser fails completely on two classes.

**Q8. Why is Macro F1 better than Accuracy here?**  
Accuracy can reward guessing the biggest class (`High`). Macro F1 gives `Low`, `Medium`, and `High` equal weight, so a model only scores well if it predicts all three classes decently.

**Q9. What is `SparseCategoricalCrossentropy` and `softmax` in your Neural Network?**  
`softmax` turns the 3 output numbers into probabilities that add up to `1.0`. `SparseCategoricalCrossentropy` measures how wrong those probabilities are when the true labels are stored as integers (`0, 1, 2`) instead of one-hot vectors (`[1,0,0]`, `[0,1,0]`, `[0,0,1]`).

**Q10. What does `EarlyStopping` do in your Neural Network?**  
It watches the validation loss after each epoch. If `val_loss` does not improve for `10` epochs in a row (`patience=10`), training stops and `restore_best_weights=True` restores the weights from the best epoch (`epoch 28` for our chosen `(16,)` network). This prevents overfitting.

**Q11. Your Neural Network got the highest score (`0.379` Accuracy, `0.375` Macro F1). Does that mean it works well?**  
No. On its own inner validation split it scored only `0.332` Macro F1 (basically random `1/3`), its test ROC AUC is only `0.521` (barely above `0.500`), and `182/480` is only `12` more correct rows than always guessing `High` (`170/480`). With weak correlations and overlapping classes, that small gap is not convincing evidence of real predictive power.

**Q12. Does your result prove that the labels are random?**  
No. It only shows that the **predictive signal inside these eight supplied metrics is very weak** under the models we tested. There could be real quality differences driven by features we do not have (like test coverage %, code reviews, coupling, or team history).

**Q13. In K-means, why can't you call Cluster `0` = `Low`, Cluster `1` = `Medium`, Cluster `2` = `High`?**  
K-means never saw `Quality_Label`. Cluster IDs `0, 1, 2` are just arbitrary group numbers (like "Group A, B, C"). We compare them to the true labels *after* clustering using a contingency table and ARI (`-0.0005`, meaning basically zero match).

**Q14. What does the silhouette score measure?**  
It measures how close each point is to its own cluster compared to the nearest other cluster, ranging from `-1` to `+1`. Our best score was only `0.131` (at `k = 2`), meaning the points do not form tight, separated clusters.

**Q15. What does PCA do in the K-means plot?**  
We cannot plot 8 dimensions on a flat screen. PCA projects the 8 scaled features onto 2 new axes (`PC1` and `PC2`) that keep as much variance as possible (`27.4%` combined here) just so we can visualize how the clusters and true labels overlap.

**Q16. How would you improve this project if you had better data?**  
First verify how `Quality_Label` was labeled and what units `Code_Churn` and `Num_Bugs` use. Then collect stronger software-engineering features (unit-test coverage %, code review comments, module coupling/cohesion, commit frequency, author count) and evaluate on a fresh, newly collected test set.
