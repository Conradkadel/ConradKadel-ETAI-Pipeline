"""
Entry point for the predictive pipeline.

Run with:
    python main.py                          # COMPAS, yes/no (config.yaml)
    python main.py config_multiclass.yaml   # week 9: COMPAS, three classes (Low / Medium / High)

This orchestrates the full pipeline:
    load config -> load data -> diagnose/clean (week 3) -> drop duplicate rows (training only, week 4)
    -> split features/target
    -> set the final test set aside, locked (week 4)
    -> stratified k-fold cross-validation of preprocessing + feature selection (if enabled) + model (week 4, 8)
    -> week 5: hyperparameter tuning (Optuna) + nested CV, if tuning.enabled
    -> out-of-fold classification report + fairness check
    -> refit the final model on the whole development set -> save results
    -> week 10: the refit pipeline is saved to disk, for `predict.py`
"""
import os
import shutil
import sys
import tempfile
from datetime import datetime

import joblib
import optuna
import yaml
from sklearn.model_selection import StratifiedKFold

from src.data import load_data
from src.preprocessing import (add_engineered_features, clean_dataset, drop_duplicate_rows, encode_target,
                               split_features_target, split_dev_test,)
from src.model import build_pipeline  # week 5: preprocessing + model as ONE estimator
from src.evaluate import (build_scorers, cross_validate_pipeline, cv_report, oof_classification_report,
                          fairness_report)
from src.results import save_run, save_scores
from src.tuning import tune_pipeline, nested_cross_validate, tuning_report  # week 5



def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    # week 9: the config file is chosen on the command line (default: the COMPAS yes/no one)
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    config = load_config(config_path)
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]

    df_raw = load_data(config["data"]["path"])
    df_clean = clean_dataset(df_raw, config["diagnostics"])
    df_clean = drop_duplicate_rows(df_clean, config["diagnostics"].get("id_column"))
    # week 6: hand-made features chosen in config (preprocessing.engineered_features; [] = none)
    df_clean = add_engineered_features(df_clean, config["preprocessing"].get("engineered_features", []))

    mnar_sources = config["preprocessing"].get("mnar_indicator_sources", [])
    # week 9: a text target ("Low"/"Medium"/"High") becomes 0..k-1; rows without a valid label cannot be trained on
    df_clean[config["data"]["target"]], class_names = encode_target(df_clean[config["data"]["target"]],
                                                                    config["data"].get("class_order"))
    df_clean = df_clean.dropna(subset=[config["data"]["target"]])
    X, y, extras = split_features_target(df_clean, config["data"], mnar_sources)
    y = y.astype(int)

    # From here on, every decision uses the development set only; the test set stays locked.
    X_dev, X_test, y_dev, y_test, extras_dev, extras_test = split_dev_test(
        X, y, extras,
        test_size=config["test_set"]["size"],
        random_state=config["test_set"]["random_state"],
    )
    cv_config = config["cv"]
    shuffle = cv_config.get("shuffle", True)
    cv = StratifiedKFold(n_splits=cv_config["n_splits"], shuffle=shuffle,
                         random_state=cv_config.get("random_state") if shuffle else None)
    metrics = cv_config["metrics"]
    selection_metric = cv_config["selection_metric"]
    scorers = build_scorers(metrics)
    n_jobs = cv_config.get("n_jobs", 1)
    selection_config = config.get("feature_selection") or {}
    anomaly_config = config.get("anomaly") or {}                  # week 11
    anomaly_method = anomaly_config.get("method", "none")
    selection_enabled = selection_config.get("enabled", False)
    print(f"Config: {config_path}   |   target: {config['data']['target']}   |   "
          f"classes: {class_names or sorted(y.unique().tolist())}")
    print(f"Model: {model_type}   |   selection metric: {selection_metric}   |   "
          f"{cv_config['n_splits']}-fold CV   |   feature selection: "
          f"{'min_votes ' + str(selection_config.get('min_votes', 2)) if selection_enabled else 'off'}   |   "
          f"numeric imputer: {config['preprocessing'].get('imputation', {}).get('numeric_strategy', 'median')}   |   "
          f"anomaly score: {anomaly_method}")
    print(f"Data:  {len(X_dev)} development rows   |   {len(X_test)} test rows locked away (not used)")

    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")       # deleted at the end of the run
    pipeline = build_pipeline(config["preprocessing"], config["model"], selection_config, memory=cache_dir,
                              anomaly_config=anomaly_config)
    floor_pipeline = build_pipeline(config["preprocessing"], {"type": "dummy"})
    floor_scores, _ = cross_validate_pipeline(floor_pipeline, X_dev, y_dev, cv,
                                              {selection_metric: scorers[selection_metric]}, selection_metric, n_jobs)
    fold_scores, oof_proba = cross_validate_pipeline(pipeline, X_dev, y_dev, cv, scorers, selection_metric, n_jobs)
    floor, untuned = floor_scores["validation"].mean(), fold_scores["validation"].mean()

    print(f"\nDefault hyperparameters ({config_path})")
    print(f"  {selection_metric}: {untuned:.3f} ± {fold_scores['validation'].std(ddof=1):.3f}   "
          f"train-validation gap: {fold_scores['gap'].mean():+.3f}   no-model floor: {floor:.3f}")
    report = (f"Hyperparameters from {config_path}: {config['model'].get('params')}\n\n"
              + cv_report(fold_scores, metrics, selection_metric, "Cross-validation")
              + f"\n\nNo-model floor (dummy, same folds): {selection_metric} = {floor:.3f}")
    final_scores = fold_scores

    tuning_config = config.get("tuning", {})
    tuning_enabled = tuning_config.get("enabled", False)
    if tuning_enabled:
        search_spaces = tuning_config.get("search_spaces") or {}
        if model_type not in search_spaces:
            raise ValueError(f"tuning is enabled but {config_path} has no tuning.search_spaces for "
                             f"'{model_type}'. Add one, or set tuning.enabled: false.")
        search_space = dict(search_spaces[model_type])
        if selection_enabled:
            search_space.update(selection_config.get("search_space") or {})
        n_trials = tuning_config["n_trials"]
        tuning_seed = tuning_config["random_state"]
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        inner_cv = StratifiedKFold(n_splits=tuning_config["n_splits"], shuffle=True, random_state=tuning_seed)

        # Honest estimate on the same outer folds; its out-of-fold probabilities feed the reports.
        print(f"\nTuning ({n_trials} trials, nested CV) ... this takes a while", flush=True)
        final_scores, oof_proba = nested_cross_validate(
            pipeline, X_dev, y_dev, cv, inner_cv, scorers, selection_metric,
            search_space, n_trials, tuning_seed, n_jobs=n_jobs,
        )
        print(f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
              f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)")
        report += "\n\n" + cv_report(final_scores, metrics, selection_metric,
                                     "Nested cross-validation (the tuning procedure, estimated honestly)")

        # The hyperparameters that are kept: the same procedure, once, on all development rows.
        pipeline, study = tune_pipeline(pipeline, X_dev, y_dev, inner_cv, scorers[selection_metric],
                                        search_space, n_trials, tuning_seed, n_jobs=n_jobs)
        print("  Chosen hyperparameters:")
        for name, value in study.best_params.items():
            print(f"    {name.replace('model__', ''):<20s} {value:.4g}" if isinstance(value, float)
                  else f"    {name.replace('model__', ''):<20s} {value}")
        report += "\n\n" + tuning_report(study, final_scores, selection_metric)

    print(f"\nAll metrics ({'tuned model' if tuning_enabled else 'default hyperparameters'}, mean ± std)")
    for name in metrics:
        print(f"  {name:<18s} {final_scores[name].mean():.3f} ± {final_scores[name].std(ddof=1):.3f}")
    report += "\n\n" + oof_classification_report(y_dev, oof_proba, class_names=class_names)
    report += "\n" + fairness_report(y_dev, oof_proba, extras_dev, sensitive_attr=config["data"]["sensitive_attr"],
                                     class_names=class_names)

    pipeline.fit(X_dev, y_dev)
    refit = f"Final model: {model_type} refit on all {len(X_dev)} development rows."
    report += "\n" + refit + "\n"

    # week 8: which features the final model actually uses
    feature_names = pipeline.named_steps["prep"].get_feature_names_out()
    if "anomaly" in pipeline.named_steps:                         # week 11: the anomaly step appends one column
        feature_names = pipeline.named_steps["anomaly"].get_feature_names_out(feature_names)
    if selection_enabled:
        kept = list(feature_names[pipeline.named_steps["select"].get_support()])
        kept_line = f"Features kept: {len(kept)} of {len(feature_names)}: {', '.join(kept)}"
    else:
        kept_line = f"Features kept: all {len(feature_names)} (selection off)"
    report += kept_line + "\n"

    row = {"run": run, "data": config["data"]["path"], "model": model_type, "tuned": tuning_enabled,
           "feature_selection": (f"min_votes {pipeline.named_steps['select'].min_votes}" if selection_enabled else "off"),
           "encoder": config["preprocessing"]["encoder"], "scaler": config["preprocessing"]["scaler"],
           "imputer": config["preprocessing"].get("imputation", {}).get("numeric_strategy", "median"),
           "anomaly": anomaly_method,
           "params": str(config["model"].get("params")), "tuned_params": str(study.best_params) if tuning_enabled else "",
           "metric": selection_metric, "mean": final_scores["validation"].mean(),
           "std": final_scores["validation"].std(ddof=1), "untuned": untuned, "floor": floor,
           **{f"fold_{i}": score for i, score in enumerate(final_scores["validation"], start=1)}}
    runs = save_scores(config.get("output", {}).get("scoreboard", "results/runs.csv"), row)
    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == selection_metric)]
    board = (same.fillna({"feature_selection": "off", "imputer": "median", "anomaly": "none"})   # runs before week 8 had no selection; before week 10 the imputer was the median; before week 11 there was no anomaly score
             .sort_values("mean", ascending=False)
             [["run", "model", "tuned", "encoder", "scaler", "imputer", "anomaly", "feature_selection", "mean", "std", "untuned", "floor"]]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nScoreboard (runs on the same data and metric; best first)\n{board}")
    report += f"\nScoreboard:\n{board}\n"

    path = save_run(config.get("output", {}).get("results_dir", "results"), run, config, report)
    shutil.rmtree(cache_dir, ignore_errors=True)       # week 8: delete this run's cache folder

    # week 10: the final fitted pipeline, which predict.py loads to predict new data.
    model_path = config.get("output", {}).get("model_path", "models/model.joblib")
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    pipeline.set_params(memory=None)                # the cache folder was deleted; the saved model doesn't need it
    joblib.dump(pipeline, model_path)
    print(f"\n{refit}\n{kept_line}\nFull report (per-fold tables, tuning, confusion matrix, fairness): {path}"
          f"\nModel saved for predict.py: {model_path}")


if __name__ == "__main__":
    main()
