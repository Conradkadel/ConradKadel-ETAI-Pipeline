"""
Evaluation -- stratified k-fold cross-validation on the development set (week 4).

Up to week 3 the pipeline judged a model on ONE train/test split. That number depends
heavily on which rows happened to land in the test part: change the seed and it moves.
From week 4, models are judged by k-fold cross-validation instead:
  - the development set is split into k folds (stratified: each fold keeps the same
    share of reoffenders as the whole set);
  - the whole Pipeline (preprocessing + model) is fit k times, each time on k-1 folds,
    and scored on the fold it did not see;
  - we report every fold's score, their mean AND their standard deviation. The std is
    the honest "how much would this number move with different data" -- a mean alone
    hides it.

The final test set is not used anywhere in this file -- it stays locked.
See Practical/W4/notebooks/03_cross_validation.ipynb for the full walkthrough.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import classification_report, confusion_matrix, fbeta_score, get_scorer, make_scorer
from sklearn.model_selection import cross_validate


def collapse_proba(proba: np.ndarray) -> np.ndarray:
    """
    Week 9: two classes -> the positive class's probability, one number per row (what the whole
    pipeline did until now); three or more -> the full matrix, one column per class (each row sums to 1).
    """
    return proba[:, 1] if proba.shape[1] == 2 else proba


def cross_validate_pipeline(pipeline, X, y, cv, scorers: dict, selection_metric: str, n_jobs: int = 1):
    """
    Fits a fresh copy of `pipeline` (preprocessing included) on each fold's training part and
    scores it on that fold's validation part, on every metric in `scorers`.

    Returns (fold_scores, oof_proba):
      - fold_scores: one row per fold with the validation score of every metric, plus the
        train score and train-validation gap of `selection_metric`;
      - oof_proba: out-of-fold probability for every row, from the fold model that did not
        train on it: the positive class's probability (1-D) for two classes, one column per
        class (2-D) for three or more. `cv` must be a partition (each row validated exactly once).
    """
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scorers, return_train_score=True,
                            return_estimator=True, return_indices=True, n_jobs=n_jobs)
    fold_scores = pd.DataFrame({"fold": range(1, cv.get_n_splits() + 1)})
    fold_scores["train"] = scores[f"train_{selection_metric}"]
    fold_scores["validation"] = scores[f"test_{selection_metric}"]
    fold_scores["gap"] = fold_scores["train"] - fold_scores["validation"]
    for name in scorers:
        fold_scores[name] = scores[f"test_{name}"]

    oof_proba = np.empty((len(X), y.nunique()))
    for model, val_idx in zip(scores["estimator"], scores["indices"]["test"]):
        oof_proba[val_idx] = model.predict_proba(X.iloc[val_idx])
    return fold_scores, collapse_proba(oof_proba)


def cv_report(fold_scores: pd.DataFrame, metrics: list, selection_metric: str, title: str) -> str:
    """Per-fold table and the mean and std of every metric, as text."""
    lines = [
        f"{title} ({len(fold_scores)} stratified folds, selection metric: {selection_metric})",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.3f}",
    ]
    return "\n".join(lines)


def predict_classes(oof_proba, threshold: float = 0.5) -> np.ndarray:
    """Week 9: 1-D probabilities -> class 1 if P(1) >= threshold; a 2-D matrix -> the most likely class (argmax)."""
    oof_proba = np.asarray(oof_proba)
    return oof_proba.argmax(axis=1) if oof_proba.ndim == 2 else (oof_proba >= threshold).astype(int)


def oof_classification_report(y_true, oof_proba, threshold: float = 0.5, class_names: list = None) -> str:
    """
    Confusion matrix and classification report of the out-of-fold predictions, as text.
    Two classes: threshold on P(1) (2 x 2 matrix). Three or more: the most likely class (k x k matrix,
    no threshold); `class_names` labels them in integer order.
    """
    y_pred = predict_classes(oof_proba, threshold)
    k = int(np.asarray(oof_proba).shape[1]) if np.ndim(oof_proba) == 2 else 2
    names = class_names or [str(i) for i in range(k)]
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=range(k)), index=[f"true {n}" for n in names],
                      columns=[f"predicted {n}" for n in names])
    how = f"threshold {threshold}" if k == 2 else "most likely class"
    return (f"Out-of-fold predictions, development set ({how}):\n\n"
            f"{cm.to_string()}\n\n"
            f"{classification_report(y_true, y_pred, labels=range(k), target_names=names, zero_division=0)}")


def fairness_report(y_true, oof_proba, extras: pd.DataFrame, sensitive_attr: str = "race",
                    threshold: float = 0.5, class_names: list = None) -> str:
    """
    False positive rate (share of people who did not reoffend but were predicted to) per
    group of `sensitive_attr`, for the model's out-of-fold predictions and for COMPAS's own
    score (`score_text` other than "Low" counts as predicted to reoffend), on the same rows.
    Rows with an unknown group are reported as "unknown". A simple check, not a full audit.

    Week 9, three or more classes: there is no single "false positive", so it is defined for the
    highest class (the last in `class_names`, e.g. "High"): the share of people who are NOT truly
    that class but were predicted to be. COMPAS's own score is the target there, so it is not compared.
    """
    if np.ndim(oof_proba) == 2:
        return _fairness_report_multiclass(y_true, oof_proba, extras, sensitive_attr, class_names)
    df = extras.copy()
    df[sensitive_attr] = df[sensitive_attr].astype(object).fillna("unknown")
    df["y_true"] = pd.Series(y_true).values
    df["y_pred_model"] = (oof_proba >= threshold).astype(int)
    df["y_pred_compas"] = (df["score_text"] != "Low").astype(int)

    lines = [
        f"False positive rate by {sensitive_attr} (development set, out-of-fold)",
        "(share of people who did NOT reoffend, but were predicted to)",
        "",
    ]
    for label, col in [("Our model", "y_pred_model"), ("COMPAS's own score", "y_pred_compas")]:
        lines.append(f"  {label}:")
        for group, g in df.groupby(sensitive_attr):
            negatives = g[g["y_true"] == 0]
            if len(negatives) == 0:
                continue
            fpr = (negatives[col] == 1).mean()
            lines.append(f"    {group:<20s} FPR = {fpr:.2f}  (n={len(negatives)})")
        lines.append("")
    return "\n".join(lines)


def _fairness_report_multiclass(y_true, oof_proba, extras, sensitive_attr, class_names) -> str:
    top = oof_proba.shape[1] - 1
    top_name = class_names[top] if class_names else str(top)
    df = extras[[sensitive_attr]].copy()
    df[sensitive_attr] = df[sensitive_attr].astype(object).fillna("unknown")
    df["y_true"] = pd.Series(y_true).values
    df["y_pred"] = predict_classes(oof_proba)
    lines = [
        f"False positive rate for '{top_name}' by {sensitive_attr} (development set, out-of-fold)",
        f"(share of people who are NOT truly {top_name}, but were predicted {top_name})",
        "",
        "  Our model:",
    ]
    for group, g in df.groupby(sensitive_attr):
        negatives = g[g["y_true"] != top]
        if len(negatives) == 0:
            continue
        lines.append(f"    {group:<20s} FPR = {(negatives['y_pred'] == top).mean():.2f}  (n={len(negatives)})")
    lines.append("")
    return "\n".join(lines)


def corrected_paired_test(scores_a, scores_b, test_train_ratio: float) -> dict:
    """
    Week 6: is model A really better than model B, or is the gap just fold-to-fold noise?

    Corrected paired t-test (Nadeau & Bengio, 2003) for two models scored on the SAME CV folds.
    The folds share most of their training rows, so their scores are correlated and a plain
    paired t-test is overconfident. The variance of the per-fold differences is therefore
    inflated: 1/k becomes 1/k + test_train_ratio, where test_train_ratio is
    (validation rows / training rows) per fold = 1 / (n_splits - 1) for k-fold CV.

    Use it on the per-fold `validation` columns of two nested-CV runs (same folds), e.g.
        corrected_paired_test(nested_rf["validation"], nested_ada["validation"], 1 / (n_splits - 1))

    Returns {"mean_diff": mean(a - b), "wins": folds where a > b, "t": t statistic,
             "p_value": two-sided p-value with k - 1 degrees of freedom}.
    A "winner" is only worth calling when p_value is small (conventionally < 0.05).
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = len(diff)
    se = np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    t = float(diff.mean() / se) if se > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": float(diff.mean()), "wins": f"{int((diff > 0).sum())}/{k}", "t": t, "p_value": p_value}


def build_scorers(metrics: list) -> dict:
    """
    {name: scorer} for scikit-learn metric names (`accuracy`, `roc_auc`, ...), plus `fbeta_<beta>`
    (e.g. `fbeta_2`: recall weighted twice as much as precision).
    """
    scorers = {}
    for name in metrics:
        if name.startswith("fbeta_"):
            scorers[name] = make_scorer(fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0)
        else:
            scorers[name] = get_scorer(name)
    return scorers
