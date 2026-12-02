# Baseline Predictive Pipeline -- ETAI

- Student 20260680 - Conrad Kadel


Class 11 - end of November (outliers and anomaly scores)

- New `AnomalyScore` step (Isolation Forest or LOF, fitted on each fold's training rows) that appends how unusual each person is as one extra feature. It sits after the preprocessor and before feature selection, and is switched on in `config.yaml` (`anomaly.method`: `none`, `isolation_forest` or `lof`). Outliers are not deleted: they are real people, and a deployed model can't delete a person.
- My guess before running: the anomaly score will not help much. The unusual people are not necessarily the ones who reoffend, and the model already has age and priors.
- Scores: the three runs (`none`, `isolation_forest`, `lof`) and the check of how often the top 5% most unusual people reoffend will be submitted later.

Class 10 - mid-November (missing values and predicting new data)

- The numeric imputer is now a setting in `config.yaml` (`preprocessing.imputation.numeric_strategy`): `median`, `mean`, `knn`, `iterative` (MICE, one completed dataset) or `random_forest` (missForest idea). Numeric columns are scaled first, then imputed.
- Rows with a gap are not deleted (a deployed model can't delete a person). Gaps that carry information (`priors_count`, `c_charge_degree`) also get a `<col>_was_missing` flag. Every imputer learns from the features only, never from the label, so it also runs on new people.
- Scores: the four imputers could not be run in time; the scores and the corrected paired test will be submitted later. The pipeline keeps the `median` for now (the simplest and fastest).
- Predicting new data: `main.py` now saves the final model and `predict.py` predicts a new CSV with it. The output has one row per input row (20 in, 20 out): `id`, `probability` and `prediction` (1 if the probability is at least 0.5).

Class 9 - mid-November (Beyond COMPAS, option B: three classes)

This week there was no new technique. I made the pipeline work for a different kind of target: same COMPAS data, but predicting COMPAS's own risk category `score_text` (Low / Medium / High) instead of `two_year_recid`. It has its own config, `config_multiclass.yaml`, and the COMPAS yes/no run is unchanged.

```bash
python main.py                          # COMPAS, yes/no  (config.yaml, results in results/)
python main.py config_multiclass.yaml   # three classes   (results in results_multiclass/)
```

Results (5-fold nested CV on the 5771 development rows, tuned with 15 Optuna trials; selection metric ROC-AUC one-vs-rest; locked test set untouched):

| Run | Model | Feature selection | ROC-AUC (ovr) | Accuracy | Macro F1 |
|---|---|---|---|---|---|
| Target (course notebook) | -- | -- | >= 0.75 | >= 0.63 | >= 0.53 |
| No model (always "Low"; from the notebook) | dummy | -- | 0.50 | 0.54 | 0.23 |
| `20261114_232953` | gradient boosting | on (kept 3 of 18 features) | 0.758 ± 0.009 | 0.629 | 0.525 |
| `20261114_233358` | gradient boosting | off (all 18 features) | **0.764 ± 0.008** | **0.630** | 0.522 |


Findings:
- ROC-AUC (0.758 / 0.764) is above the 0.75 target in both runs, and accuracy is at the 0.63 target. Macro F1 (0.522 - 0.525) is just below the 0.53 target and I did not reach it: I only tried gradient boosting this time and did not compare more models or add class weights, which the notebook says raises F1 but lowers accuracy.
- Feature selection on keeps only age, priors_count and priors_per_adult_year (3 of 18) and is 0.006 ROC-AUC worse than keeping everything. That is smaller than the fold-to-fold std (0.008 - 0.009) and I did not run the corrected paired test, so I would not call either one a winner.
- The hardest class is Medium: recall 0.25 and F1 0.31, against 0.89 / 0.77 for Low and 0.42 / 0.49 for High (selection on run). Most Medium people are predicted Low (883 of 1531). Medium sits between the other two classes and has no feature of its own that separates it, so the model mostly picks Low or High.
- Fairness (share of people not truly High but predicted High): African-American 0.10 vs Caucasian 0.06 with selection on, 0.08 vs 0.04 with it off. The ratio is again about 2x, as in the yes/no task.

First Test Class 1 - 16th of September

Precision Decision Tree :
- Train accuracy: 0.829
- Test accuracy:  0.627
Precision Logisic Regression : 
- Train accuracy: 0.678
- Test accuracy:  0.679

-  Decision Tree is overfitting so Logisic Regression is better

Class 2 - 23rd of September (EDA + Preprocessing)

After adding the diagnosis-driven cleaning + leak-safe preprocessing (target encoding + standard scaling):

Decision Tree :
- Train accuracy: 0.792
- Test accuracy:  0.609
Logistic Regression :
- Train accuracy: 0.676
- Test accuracy:  0.657

- Decision Tree still overfits (gap +0.18). Logistic Regression generalises well (gap +0.02) and is still the best model.

Class 3 - 30th of September (Cross-validation + locked test set)

Changes I made this week (pulled in the course update for week 4 and went through it file by file):
- The final 20% test set is now split off first (`split_dev_test`) and left untouched; all model comparison happens on the development set with stratified 5-fold cross-validation of the whole pipeline.
- Target encoding now uses scikit-learn's cross-fitting `TargetEncoder`, so a row's own label no longer leaks into its own encoding. This needs `scikit-learn>=1.9` -- run `pip install -U -r requirements.txt` in the venv first, otherwise the pipeline fails inside `TargetEncoder`.
- `src/data_diagnostics.py` is gone; `flag_invalid_values` lives in `src/preprocessing.py` and de-duplication (`drop_duplicate_rows`) only runs on training data.
- Added a dummy (majority-class) model as the floor to beat, and a random forest option in `config.yaml`.

Results with stratified 5-fold cross-validation on the development set (5771 rows; same pipeline, only `model.type` in `config.yaml` changed between runs; scikit-learn 1.9.1):

Dummy (majority class) :
- Train accuracy: 0.549
- Validation accuracy: 0.549 (std 0.000)
Logistic Regression :
- Train accuracy: 0.675
- Validation accuracy: 0.672 (std 0.013)
Decision Tree :
- Train accuracy: 0.694
- Validation accuracy: 0.610 (std 0.016)
Random Forest (untuned, 300 trees) :
- Train accuracy: 0.733
- Validation accuracy: 0.650 (std 0.018)

Before vs after cross-validation (accuracy):

| Model | Class 2: single split (train / test, gap) | Class 3: 5-fold CV (train / validation, gap) |
|---|---|---|
| Decision Tree | 0.792 / 0.609, +0.18 | 0.694 / 0.610, +0.084 |
| Logistic Regression | 0.676 / 0.657, +0.02 | 0.675 / 0.672, +0.003 |

Findings:
- Logistic Regression is still the best model. Its validation accuracy (0.672) is 0.12 above the dummy floor (0.549), and the train-validation gap is about zero, so it is not overfitting.
- The Decision Tree's validation accuracy barely moved (0.609 -> 0.610), but its train accuracy dropped from 0.792 to 0.694, so the overfitting gap roughly halved (+0.18 -> +0.084). A tree that is judged on its own training rows with an in-sample target encoding looks better than it is; the cross-fitting `TargetEncoder` removes that, which is the most likely reason (I did not isolate it with a separate run). It still overfits more than the logistic regression.
- The Random Forest (0.650) beats the tree (+0.04) but not the logistic regression, and its gap is about as large as the tree's (+0.083). Untuned, it is not worth the extra complexity yet.
- One split gives one number; cross-validation shows how much that number can move. Logistic Regression's validation accuracy ranges from 0.654 to 0.688 across the five folds, so the single-split 0.657 from class 2 was a plausible but slightly low draw, not a different model quality.
- Fairness (out-of-fold false positive rate, African-American vs Caucasian): Logistic Regression 0.26 vs 0.13, Decision Tree 0.35 vs 0.25, Random Forest 0.36 vs 0.23, COMPAS 0.45 vs 0.23. Our logistic regression is lower in absolute terms, but it also flags fewer people overall (recall 0.51), and the African-American rate is still about twice the Caucasian rate. The Asian (n=21) and Native American (n=6) groups are too small to read anything into.
- The locked test set (1443 rows) has not been evaluated and stays that way until the final model is chosen.


Class 7 - end of October (gradient boosting, probabilities and the scoreboard)

What happened: I added two boosting models, `gradient_boosting` and `hist_gradient_boosting` (`naive_bayes` is registered too but I did not use it). Evaluation changed more: instead of one number I now keep every row's out-of-fold probability and report 8 metrics (accuracy, balanced accuracy, precision, recall, F1, F-beta 2, ROC-AUC, average precision). One of them, ROC-AUC, is the selection metric that tuning maximises. Every run adds a row to `results/runs.csv` (the scoreboard), together with the no-model floor and the untuned score on the same folds. I ran every model once, tuned with Optuna (30 trials, nested 5-fold CV, same folds for all, seed 42), with the two engineered features on. The metric changed from macro-F1 to ROC-AUC, so these numbers are not comparable to the week 5 and 6 results below.

Scoreboard (ROC-AUC, 5 folds on the 5771 development rows; tuned = nested CV, the honest estimate; locked test set untouched):

| Model | Untuned | Tuned (nested) | Gain |
|---|---|---|---|
| Dummy (floor) | 0.500 | - | - |
| Decision tree | 0.593 | 0.719 ± 0.012 | +0.126 |
| Logistic regression | 0.722 | 0.722 ± 0.012 | 0.000 |
| AdaBoost | 0.722 | 0.726 ± 0.012 | +0.005 |
| HistGradientBoosting | 0.715 | 0.726 ± 0.015 | +0.011 |
| Oblique random forest | 0.682 | 0.727 ± 0.013 | +0.045 |
| Random forest | 0.686 | 0.727 ± 0.015 | +0.041 |
| Gradient boosting | 0.726 | 0.727 ± 0.013 | +0.001 |

Findings:
- The models that overfit when untuned gain the most from tuning (tree +0.126, forests about +0.04). The ones that already generalise (logistic regression, AdaBoost, gradient boosting) gain almost nothing.
- Six models end up at the same level, 0.722 to 0.727. The corrected paired test finds no difference between gradient boosting and HistGradientBoosting, AdaBoost, random forest or oblique random forest (p = 0.45 to 0.92). The only clear difference is gradient boosting over logistic regression: +0.005 in all 5 folds (p = 0.004). Against the tuned decision tree it is borderline (p = 0.10). The gap is small, but it is consistent.
- Tuning is honest here: optimism (best-trial score minus nested score) is at most 0.001 for every model.
- The extra metrics tell a different story from ROC-AUC for logistic regression: its recall is only 0.43 (the boosters and forests are at 0.53 to 0.55), so it misses more people who reoffend, and its balanced accuracy is lowest (0.647 vs 0.662 to 0.668).
- Fairness did not change with the model. The false positive rate for African-American vs Caucasian defendants is about 0.28 vs 0.16 for the boosters and forests (0.19 vs 0.09 for logistic regression, which flags fewer people overall), against COMPAS's own 0.45 vs 0.23. The ratio stays close to 2x.
- With only 5 folds and a gap of about 0.001 between the top models, I would not call a winner among the six. Gradient boosting is the model `main.py` runs.

Selection metric: I chose ROC-AUC. COMPAS is a risk score used to rank people, and ROC-AUC scores that ranking over every threshold, so it does not depend on the 0.5 cutoff, which is a separate decision. It also separates models better than accuracy (the same difference between two models can be significant in ROC-AUC and invisible in accuracy). The other seven metrics are reported for every run, and I picked ROC-AUC before looking at the results.

Class 5 & 6 - October (hyperparameter tuning, ensembles, feature engineering)

What happened: week 5 added Optuna tuning with nested cross-validation (`src/tuning.py`); week 6 added two models, an oblique random forest and AdaBoost, plus a corrected paired test (`corrected_paired_test()`) to compare models fairly. I also switched the metric to macro-F1 and added two hand-made features, `priors_per_adult_year` and `young_with_priors`. All three models were tuned with 30 trials on the same folds.

Results (5-fold CV on the 5771 development rows, macro-F1, locked test set untouched):

| Model | Default CV (gap) | Tuned, nested CV (gap) | Optimism | Chosen hyperparameters |
|---|---|---|---|---|
| Random forest | 0.639 (+0.102) | 0.663 ± 0.010 (+0.017) | +0.004 | depth 10, leaf 11, `sqrt` |
| Oblique random forest | 0.639 (+0.131) | 0.662 ± 0.010 (+0.026) | +0.006 | depth 6, leaf 11, 9 components |
| AdaBoost | 0.654 (+0.007) | 0.662 ± 0.009 (+0.015) | +0.004 | depth 4, 189 rounds, lr 0.059 |

Findings:
- Tuning mostly fixes overfitting: the two forests go from a gap of +0.10 / +0.13 to about +0.02 and gain ~0.02 macro-F1. AdaBoost barely overfit to begin with.
- No model wins. The three differ by ~0.001, ten times less than the fold-to-fold std, and the corrected paired test gives p = 0.86 to 0.91 for every pair.
- Optimism is small (+0.004 to +0.006), so the nested number (~0.662) is the one to report, not the best-trial 0.668.
- The chosen hyperparameters change a lot from fold to fold and the top-5 trials are within 0.003, so the score is on a flat plateau; the exact "best" values don't matter much.
- Fairness does not depend on the model: false positive rate for African-American vs Caucasian is 0.27-0.30 vs 0.16-0.17 (about 1.8x), lower than COMPAS (0.45 vs 0.23) but with the same ratio. The features are the more likely cause, which I have not tested.
- Recall for people who reoffend is only 0.53-0.55 for all three.
- Engineered features: all results above include the two hand-made features `priors_per_adult_year` and `young_with_priors` (set in `config.yaml`). I did not run a with/without comparison under macro-F1, so I cannot say how much they add on their own.

## Project structure

```
.
├── main.py                  # entry point: train, evaluate and save the model
├── predict.py               # entry point: predict a new CSV with the saved model (week 10)
├── config.yaml               # all tunable settings live here (COMPAS, yes/no)
├── config_multiclass.yaml    # week 9: the same, for the three-class target score_text
├── requirements.txt
├── src/
│   ├── data.py               # loading
│   ├── preprocessing.py      # row-preserving cleaning (incl. domain-rule checks), training-only de-duplication, deployable preprocessing pipeline, and the split that locks the final test set away (week 4)
│   ├── model.py               # model construction (incl. the oblique random forest and AdaBoost builders, week 6), the VoteSelector for feature selection (week 8) + build_pipeline(): preprocessing + selection + model as one estimator (week 5, 8)
│   ├── evaluate.py           # stratified k-fold cross-validation, out-of-fold report + fairness check (week 4), corrected paired test to compare two models (week 6)
│   ├── tuning.py             # hyperparameter tuning with Optuna + nested cross-validation (week 5)
│   └── results.py            # saves each run's report to disk, and its scores to the scoreboard results/runs.csv (week 7)
├── results/                  # created automatically -- one file per run (not tracked in git)
├── results_multiclass/       # week 9: the same for config_multiclass.yaml
├── models/                   # created automatically -- model.joblib, the final fitted pipeline (not tracked in git)
└── data/
    ├── compas_two_year_recidivism.csv
    ├── compas_new_people.csv  # 20 people without the target, to try predict.py
    └── README.md              # problem description + full data dictionary
```

## Pipeline progress

This table is updated after each practical class, so you can always see what changed in the pipeline and why -- it's a running log, not a fixed syllabus.

| Week | Practical class focus | Added to the pipeline |
|------|------------------------|------------------------|
| 2 | Introduction & baseline pipeline | Initial version: project structure, a single naive train/test split (no cross-validation), minimal preprocessing (drop rows with missing values, one-hot encode categoricals), logistic regression baseline, a first (deliberately simple) fairness check comparing our model's and COMPAS's own false-positive rate by race, train-vs-test accuracy reporting (to start spotting overfitting), and each run's full report saved automatically to `results/` |
| 3 | EDA + preprocessing -- diagnose the data, then fix it | `src/data_diagnostics.py` (missingness-mechanism test via chi-square + Cramér's V, domain-rule invalid-value detection, two-way duplicate check) and `src/preprocessing.py` (leak-safe category cleanup, mechanism-matched imputation with `_was_missing` indicators for MNAR columns, a deployable `ColumnTransformer`, **and** the train/test split itself, all in the one file rather than split across two) replace the old naive `dropna()`/`pd.get_dummies()` preprocessing; encoder/scaler pair (target encoding + standard scaling) chosen by an empirical grid over 15 repeated splits, checked against the runner-up with a paired comparison so the win isn't just noise; three redundant columns (found via correlation + VIF) dropped; `config.yaml` gains `diagnostics` and `preprocessing` sections -- see "Preprocessing decisions" below. Threshold-independent metrics (ROC-AUC/PR-AUC) and a calibration check are deliberately **not** added yet -- not yet |
| 4 | Preprocessing inside the pipeline + cross-validation -- evaluating a model honestly | A **locked final test set** (20%, stratified, seed 42) is set aside by `split_dev_test()` (replaces `split_train_test()`) and never scored; models are now judged by **stratified 5-fold cross-validation** of the whole pipeline (preprocessing + model) on the development set, reported per fold with mean ± std and the train-validation gap; the classification report and fairness check now use out-of-fold predictions; target encoding switched to scikit-learn's cross-fitting `TargetEncoder` (a row's own label never leaks into its own encoding), encoder/scaler set by hand in `config.yaml` (target encoding + robust scaling, reasons in the comments); **two fixes** in `clean_dataset()`: genuine `NaN`s in categorical columns were being turned into the string `"nan"` (a fake category), so 229 `c_charge_degree` gaps were never imputed or flagged -- fixed in `config.yaml` alone: `"nan"` added to `diagnostics.placeholder_tokens` (the category cleanup's last step turns listed tokens into `NaN`, after its text conversion); and it no longer drops rows -- de-duplication moved to a separate, training-only `drop_duplicate_rows()` (run before the dev/test split), so the same cleaning can run on new data where every row needs a prediction; `src/data_diagnostics.py` removed -- its one cleaning function (`flag_invalid_values`) moved into `preprocessing.py`, and the EDA-only checks (missingness test, duplicate counts) live in the EDA notebooks, not in every pipeline run; `dummy` (majority-class) model added as the floor to beat, and `random_forest` registered (sensible defaults, untuned); the final model is refit on the whole development set after CV; `config.yaml` gains `test_set` and `cv` sections -- see "Model evaluation" below |
| 5 | Hyperparameter tuning without leakage | New `src/tuning.py`: hyperparameters are tuned with **Optuna** (seeded TPE sampler) on the development set only -- every candidate is scored by stratified 5-fold CV of the **whole** pipeline (preprocessing re-fit in every fold of every trial), on the same folds for every candidate; the tuning procedure is estimated honestly by **nested cross-validation** (the tuning repeated inside each outer CV fold, scored on the outer fold it never saw), whose out-of-fold predictions now feed the classification report and fairness check; the reported "best trial" score is shown next to the nested one as an optimism check; the final model is the tuned pipeline refit on all development rows; `build_pipeline()` in `src/model.py` now builds the preprocessing + model `Pipeline` (one place to add a learned step later); `config.yaml` gains a `tuning` section (on/off, trials, inner folds, seed, one search space per model type); `optuna` added to `requirements.txt`. The locked test set is still untouched -- see "Class 5 & 6" at the top |
| 6 | Ensembles in depth: random forest, oblique random forest, AdaBoost (+ feature engineering) | Two new model types in `src/model.py`: `oblique_random_forest` (a forest of oblique trees built from scikit-learn parts -- every tree splits on its own random sparse linear combinations of the features, via `SparseRandomProjection` inside `BaggingClassifier`) and `adaboost` (AdaBoost over decision trees of a chosen depth; stumps by default), both registered in `_MODELS`; `config.yaml` gains search spaces for the three ensembles -- the forests tune tree size (`max_depth`, `min_samples_leaf`) and decorrelation (`max_features` / number of combinations) but not the number of trees, AdaBoost tunes its base trees' depth, its number of rounds and its learning rate, and logistic regression gets a search space for `C`; `corrected_paired_test()` in `src/evaluate.py` compares two models scored on the same folds (Nadeau & Bengio's corrected paired t-test), so a "winner" is only called when the difference is bigger than fold-to-fold noise; **hand-made features** (`priors_per_adult_year`, `young_with_priors`; fixed formulas in `src/preprocessing.py`, switched on in `config.yaml` under `preprocessing.engineered_features`); CV/tuning metric switched from accuracy to **macro-F1** (`cv.scoring: f1_macro`), so both classes count equally; `scipy` listed in `requirements.txt` (it already came with scikit-learn, so nothing new to install) -- see "Class 5 & 6" at the top |
| 7 | Gradient boosting + evaluating with probabilities | Two new model types in `src/model.py`: `gradient_boosting` (`GradientBoostingClassifier`: each shallow tree fits the gradient of the log-loss left by the trees before it) and `hist_gradient_boosting` (the same idea on binned features: much faster on large data, and it handles missing values itself), plus `naive_bayes` (`GaussianNB`) registered in `_MODELS`; gradient boosting is now the model `main.py` runs, with a search space for each booster in `config.yaml`; evaluation now reports **several metrics** (accuracy, balanced accuracy, precision, recall, F1, F-beta, ROC-AUC, average precision) and one **selection metric** (`cv.selection_metric`, ROC-AUC) that tuning maximises and runs are ranked by; out-of-fold **probabilities** (not just labels) feed the reports, with a confusion matrix; new `build_scorers()` in `src/evaluate.py`; new `save_scores()` in `src/results.py`: every run adds a row to `results/runs.csv` (the model and its settings, the score on each fold, the no-model floor and the untuned score on the same folds), so any two runs on the same data and folds can be compared with `corrected_paired_test()` -- see "Class 7" at the top |
| 8 | XGBoost + feature selection | `src/model.py` gains `xgboost` (`XGBClassifier`: gradient boosting with extra brakes inside every split -- `gamma`, `reg_alpha`, `reg_lambda`, `min_child_weight`) and a `VoteSelector` (a random forest, gradient boosting and an L1 logistic regression vote; features with at least `min_votes` votes are kept); `build_pipeline()` takes `selection_config` and `memory` and adds a `"select"` step between `"prep"` and `"model"`, so selection is re-fitted on the training rows of every fold and never sees the validation fold; `config.yaml` gains a `feature_selection` section (`enabled`, `min_votes`, and `select__min_votes` tuned together with the model) and an `xgboost` search space (including `gamma` and `reg_alpha`); `main.py` gives each run a temporary cache folder (so tuning the model does not refit the preprocessing and selection in every trial, deleted at the end), prints the features kept and adds a `feature_selection` column to the scoreboard; the report header records the selection setting; `xgboost` added to `requirements.txt` (macOS: `brew install libomp`) |
| 9 | Beyond COMPAS -- option B, three classes | The pipeline now also runs on a three-class target: `python main.py config_multiclass.yaml` predicts COMPAS's `score_text` (Low / Medium / High) with its own config and results folder, evaluated with macro metrics and one-vs-rest ROC-AUC; `python main.py` (COMPAS yes/no) is unchanged -- see "Class 9" at the top |
| 10 | Missing values + a deployable pipeline | The numeric imputer is a config choice (`preprocessing.imputation.numeric_strategy`): `median`, `mean`, `knn` (`KNNImputer`), `iterative` (MICE with one completed dataset, `IterativeImputer`) or `random_forest` (the missForest idea: `IterativeImputer` with a random forest per column); the numeric columns are now scaled **before** they are imputed (scalers ignore gaps when fitting, and KNN needs one scale); none of the imputers looks at the target, so they also run on new data; the runs table and report record the imputer; `main.py` **saves the final fitted pipeline** to `models/model.joblib`; new **`predict.py`**: `python predict.py new.csv predictions.csv` cleans the file with the same rules (no rows dropped) and writes one row per input row (id, probability, prediction); `data/compas_new_people.csv` to try it; `joblib` added to `requirements.txt` -- see "Class 10" at the top |
| 11 | Outliers and anomaly detection | New `AnomalyScore` class in `src/preprocessing.py`: an Isolation Forest or a Local Outlier Factor (`novelty=True`, so it can score new rows) fitted on the training rows of each fold, which appends an `anomaly_score` column (higher = more unusual) to the preprocessed features; `build_pipeline()` places it right after `"prep"` (before feature selection, which can keep or drop it) when the new `anomaly` section of `config.yaml` sets `method` to `isolation_forest` or `lof` (`none` by default); the runs table, the printed header and the report record the anomaly method; the kept-features line passes the names through the anomaly step; nothing changes in `predict.py`: the saved Pipeline already contains the fitted detector -- see "Anomaly scores" below |

## Missing values

Gaps in categorical columns are filled with the most frequent value. For numeric columns, `preprocessing.imputation.numeric_strategy` chooses how:

| `numeric_strategy` | Fills a gap with | Notes |
|---|---|---|
| `median` / `mean` | the column's median / mean on the training rows | fast baselines |
| `knn` | the mean of the `n_neighbors` most similar rows | needs scaled columns (the pipeline scales first) |
| `iterative` | a prediction from the other numeric columns, refined over `max_iter` rounds (MICE, one completed dataset) | |
| `random_forest` | the same, with a random forest per column (missForest) | the slowest |

All of them are fitted on the training rows of each fold, inside the Pipeline, and none uses the target, so the same imputer runs on new data in `predict.py`. They only see the numeric columns. The `<col>_was_missing` flags (`mnar_indicator_sources`) keep the fact that a value was missing, for the columns where that is informative.

## Anomaly scores

Values that break a domain rule are **invalid** and become gaps (`diagnostics.validity_rules`). An **anomaly** is different: a row whose *combination* of values is unusual (e.g. very young with many priors), even when each value is valid. Anomalies are real people, so they are not deleted. Instead, the pipeline can add how unusual each row is as an extra feature:

| `anomaly.method` | Score | Notes |
|---|---|---|
| `none` | -- | default |
| `isolation_forest` | the theory's s(x): about 0.5 for ordinary rows, close to 1 for anomalies | no scaling needed, fast |
| `lof` | the Local Outlier Factor: about 1 for ordinary rows, well above 1 for anomalies | distance-based, so it runs after scaling; `n_neighbors` must be larger than the largest group of identical rows |

The detector is fitted on the training rows of each fold, inside the Pipeline, and doesn't use the target, so it runs unchanged on new data. The scoreboard ranks every run on the same data, whatever its preprocessing: to measure what one setting adds, compare two runs that differ only in that setting.

## Predicting new data

At the end of every run, `main.py` saves the final model (the whole fitted Pipeline: imputers, encoders, the anomaly detector if any, selected features and model, refit on all development rows) to `models/model.joblib` (`output.model_path` in `config.yaml`; each run overwrites it). To predict a CSV with the same columns as the training data (the target isn't needed):
```bash
python predict.py data/compas_new_people.csv predictions.csv
```
The output has one row per input row: the id, the probability and the prediction (at 0.5). The new file is cleaned with the rules in `config.yaml` and never de-duplicated: every row gets a prediction. `predict.py` always uses `config.yaml` (the COMPAS yes/no model); the three-class model of week 9 saves to `models/model_multiclass.joblib`.

## Preprocessing decisions

*(Written straight from the diagnosis in `Practical/W3/notebooks/01_eda_introduction.ipynb`; the preprocessing walkthrough is in `Practical/W4/notebooks/02_preprocessing.ipynb`. This is the summary.)*

| Column(s) | Issue found | Mechanism | What was done |
|---|---|---|---|
| `age` | 2.0% missing | MCAR | median impute, no indicator needed |
| `juv_fel_count` | 3.0% missing | MCAR | median impute, no indicator needed |
| `priors_count` | ~7% missing (incl. placeholder tokens) | MNAR -- tied to `age_cat` | median impute + `priors_count_was_missing` flag |
| `c_charge_degree` | 3.2% missing | MNAR -- tied to `age_cat` | mode impute + `c_charge_degree_was_missing` flag |
| `race` | ~1% missing (placeholder tokens) | MCAR | mode impute, no indicator (excluded from model features anyway) |
| `sex` | ~1.5% missing (incl. placeholder tokens) | MCAR | mode impute, no indicator needed |
| `age`, `decile_score`, `juv_fel_count`, `priors_count` | invalid values (out-of-range or negative) | domain rule | converted to `NaN` before imputation |
| `sex` / `race` / `c_charge_degree` / `score_text` | inconsistent category spelling (casing, whitespace, abbreviations) | data entry | canonicalized to one spelling per category |
| whole rows | 72 exact-duplicate rows, all sharing a repeated `id` | data entry | dropped, kept first occurrence |
| `prior_offenses`, `age_in_months`, `juvenile_total` | redundant with other columns (correlation r=1.00, or -- for `juvenile_total` -- an exact sum caught only by VIF) | multicollinearity | dropped |

**Encoder/scaler pair:** chosen by hand in `config.yaml` -- **target encoding** (compact, informative and **robust scaling** (median/IQR, so the few extreme counts don't set the scale). The alternatives (`onehot`/`ordinal`/`count`, `none`/`standard`/`minmax`) are one config change away.


## Environment setup

You only need to do this once per machine.

### macOS / Linux
```bash
python3 -m venv venv                 # creates an isolated Python environment in a folder called "venv"
source venv/bin/activate             # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```

### Windows -- PowerShell
```powershell
python -m venv venv                  # creates an isolated Python environment in a folder called "venv"
venv\Scripts\activate                # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```
If PowerShell blocks the activation script, run this once first:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Windows -- cmd.exe
Same three steps as above, just with cmd's own activation command:
```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

Once the environment is active you'll see `(venv)` at the start of your prompt. To leave it later, run `deactivate` (same command on every OS).

### Every time after the first

Creating the environment and installing packages only needs to happen once, ever. Every other time you sit down to work -- a new terminal window, the next practical class, tomorrow -- you don't repeat any of the steps above. From the project's root folder, you just need to:

**macOS / Linux**
```bash
source venv/bin/activate
python main.py
```

**Windows**
```powershell
venv\Scripts\activate
python main.py
```

That's it -- activate, then run. If you don't see `(venv)` at the start of your prompt, the environment isn't active and `python main.py` may use the wrong Python (or fail to find a package) entirely.

## Environment Troubleshooting

Two Windows issues come up often enough to note here -- if you hit either, this saves you re-diagnosing it from scratch.

**PowerShell blocks the venv activation script, every new terminal.** The `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` line above only fixes it for that one terminal window -- close it and it's back. For a fix that actually sticks across sessions, run this **once**, instead:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```
If it still doesn't stick (common on locked-down school/lab machines with a Group Policy that resets it on every logon), skip PowerShell entirely: use **Git Bash** (`source venv/Scripts/activate`) or **cmd.exe** (`venv\Scripts\activate.bat`) instead -- neither is affected by PowerShell's execution policy.

**Windows blocks the terminal/Python from reading or writing files in Documents (or Desktop/Pictures).** Shows up as an "Access is denied" error, or a silent failure to create/update a file, only when the project sits inside one of those folders. Two independent settings can cause this -- check both:
- **Windows Security -> Virus & threat protection -> Manage ransomware protection** -- turn off **Controlled folder access**, or add your terminal/Python/editor to its allowed-apps list.
- **Settings -> Privacy & security -> File system** -- make sure the terminal/Python has access.

## Running the pipeline

With the environment active (see above), from the project's root
folder, on any OS:
```bash
python main.py                          # COMPAS yes/no (config.yaml)
python main.py config_multiclass.yaml   # week 9: three classes (config_multiclass.yaml)
```

This loads `config.yaml` (or the config file you pass), diagnoses and cleans the data (week 3), locks the final test set away, cross-validates preprocessing + model on the development set (week 4), and prints:
- **a per-fold cross-validation table** -- train and validation score (the selection metric `cv.selection_metric`, now ROC-AUC; the other metrics are listed too) for each of the 5 folds, the gap between them, and their mean ± std. Comparing train and validation is how you catch overfitting: if the model looks much better on the data it was trained on than on data it's never seen, it has memorised rather than learned something that generalises.
- a classification report on the out-of-fold predictions
- a false-positive-rate-by-race comparison between our model and COMPAS's own score (same rows)
- the final model -- the same pipeline refit on all development rows (CV estimated how good it is; this is the model itself), saved to `models/model.joblib` for `predict.py` (week 10)
- a reminder of how many rows are in the locked test set -- which is **not** evaluated

All of this is also saved to a timestamped file in `results/` (e.g.`results/run_20260916_143012.txt`), so it doesn't just scroll past in your terminal -- open it later, or change something in `config.yaml` (like the model type) and compare the new file to the last one.
`results/` is created automatically the first time you run the
pipeline, and isn't tracked in git (see `.gitignore`) since it's
generated output, not source.

You're free to improve on this structure or restructure it entirely -- what matters is that your project stays runnable end-to-end with a single command, and that each piece (data, preprocessing, model, evaluation) stays easy to find and change independently.

## Push to GitHub via Terminal

Standard workflow, from the project's root folder, with the venv active:
```bash
git add .
git commit -m "short description of what changed"
git push
```

**If `git push` asks for a password and rejects your normal GitHub password:** GitHub no longer accepts account passwords for git over HTTPS -- you need a **Personal Access Token (PAT)** instead.
1. On GitHub: **Settings -> Developer settings -> Personal access tokens -> Tokens (classic)** -> **Generate new token**, with at least `repo` scope.
2. When `git push` prompts for a password, paste the token instead (username stays your GitHub username).
3. So you're not asked every time: `git config --global credential.helper manager` (Windows, usually already set up by Git for Windows) or `git config --global credential.helper store` (caches it in plaintext -- fine on a personal machine, not a shared one).

Alternative: set up an SSH key once (`ssh-keygen -t ed25519`, then add the public key under **GitHub -> Settings -> SSH and GPG keys**) and use the repo's SSH remote URL (`git@github.com:...`) instead of HTTPS -- no token to manage or renew.

## Dataset

See `data/README.md`.
