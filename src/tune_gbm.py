from datetime import datetime
from pathlib import Path
import time
import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_curve
from xgboost import XGBClassifier

from src.features import FraudFeatureEngineer, time_based_split

optuna.logging.set_verbosity(optuna.logging.WARNING)

def recall_at_fpr(y_true: pd.Series, y_probs: np.ndarray, max_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    valid_idx = np.where(fpr <= max_fpr)[0]
    return float(tpr[valid_idx[-1]]) if len(valid_idx) > 0 else 0.0

def measure_single_row_latency_ms(model, X_sample: pd.DataFrame, n_runs: int = 200) -> float:
    """Measures average single-transaction inference latency in milliseconds."""
    single_row = X_sample.iloc[[0]]
    # Warm-up
    for _ in range(10):
        model.predict_proba(single_row)

    start = time.perf_counter()
    for _ in range(n_runs):
        model.predict_proba(single_row)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms / n_runs

def run_tuning(n_trials: int = 20):
    print("Loading dataset and engineering features...")
    df = pd.read_csv("data/raw/creditcard.csv")
    X_train_raw, X_val_raw, y_train, y_val = time_based_split(df, train_ratio=0.8)

    fe = FraudFeatureEngineer().fit(X_train_raw)
    X_train = fe.transform(X_train_raw)
    X_val = fe.transform(X_val_raw)

    # Imbalance ratio for XGBoost scale_pos_weight
    neg_pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())

    # 1. Optuna Tuning for LightGBM
    print(f"Tuning LightGBM ({n_trials} trials)...")
    def lgbm_objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        clf = LGBMClassifier(**params)
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, probs)

    lgbm_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    lgbm_study.optimize(lgbm_objective, n_trials=n_trials)

    best_lgbm = LGBMClassifier(
        **lgbm_study.best_params, class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1
    )
    best_lgbm.fit(X_train, y_train)
    lgbm_probs = best_lgbm.predict_proba(X_val)[:, 1]
    lgbm_pr_auc = average_precision_score(y_val, lgbm_probs)
    lgbm_rec = recall_at_fpr(y_val, lgbm_probs, max_fpr=0.01)
    lgbm_latency = measure_single_row_latency_ms(best_lgbm, X_val)
    print(f"  -> Best LightGBM | PR-AUC: {lgbm_pr_auc:.4f} | Recall@1%FPR: {lgbm_rec:.4f} | Latency: {lgbm_latency:.3f} ms/tx")

    # 2. Optuna Tuning for XGBoost
    print(f"Tuning XGBoost ({n_trials} trials)...")
    def xgb_objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "scale_pos_weight": neg_pos_ratio,
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": -1,
        }
        clf = XGBClassifier(**params)
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, probs)

    xgb_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    xgb_study.optimize(xgb_objective, n_trials=n_trials)

    best_xgb = XGBClassifier(
        **xgb_study.best_params,
        scale_pos_weight=neg_pos_ratio,
        eval_metric="aucpr",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    best_xgb.fit(X_train, y_train)
    xgb_probs = best_xgb.predict_proba(X_val)[:, 1]
    xgb_pr_auc = average_precision_score(y_val, xgb_probs)
    xgb_rec = recall_at_fpr(y_val, xgb_probs, max_fpr=0.01)
    xgb_latency = measure_single_row_latency_ms(best_xgb, X_val)
    print(f"  -> Best XGBoost  | PR-AUC: {xgb_pr_auc:.4f} | Recall@1%FPR: {xgb_rec:.4f} | Latency: {xgb_latency:.3f} ms/tx")

    # 3. Also measure Random Forest baseline latency for fair comparison
    baseline_pipe = joblib.load("models/baseline_pipeline.joblib")
    rf_clf = baseline_pipe.named_steps["clf"]
    rf_latency = measure_single_row_latency_ms(rf_clf, X_val)

    # 4. Save winning end-to-end pipeline (FeatureEngineer + Best GBM)
    from sklearn.pipeline import Pipeline

    if xgb_pr_auc >= lgbm_pr_auc:
        winner_name = "XGBoost (Optuna-tuned)"
        winner_clf = best_xgb
        winner_pr_auc = xgb_pr_auc
    else:
        winner_name = "LightGBM (Optuna-tuned)"
        winner_clf = best_lgbm
        winner_pr_auc = lgbm_pr_auc

    final_pipeline = Pipeline([
        ("features", FraudFeatureEngineer()),
        ("clf", winner_clf),
    ])
    final_pipeline.fit(X_train_raw, y_train)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(final_pipeline, "models/gbm_pipeline.joblib")
    print(f"\nSaved {winner_name} to models/gbm_pipeline.joblib")

    # 5. Append Run 2 results to EXPERIMENT_LOG.md
    log_path = Path("EXPERIMENT_LOG.md")
    today = datetime.now().strftime("%Y-%m-%d")

    run2_lines = [
        f"\n---\n\n## Run 2: Optuna-Tuned Gradient Boosting ({today})",
        f"- **Tuning:** Optuna TPE Sampler (`{n_trials}` trials per model, maximizing validation PR-AUC)",
        "- **Latency Benchmark:** Average single-transaction `predict_proba` time over 200 runs\n",
        "| Model | PR-AUC (Val) | Recall @ 1% FPR (Val) | Single-Tx Latency (ms) |",
        "| :--- | :---: | :---: | :---: |",
        f"| Random Forest (Baseline) | 0.8216 | 0.8933 | {rf_latency:.3f} ms |",
        f"| LightGBM (Optuna) | **{lgbm_pr_auc:.4f}** | **{lgbm_rec:.4f}** | **{lgbm_latency:.3f} ms** |",
        f"| XGBoost (Optuna) | **{xgb_pr_auc:.4f}** | **{xgb_rec:.4f}** | **{xgb_latency:.3f} ms** |",
        f"\n**Best Model Overall:** `{winner_name}` (PR-AUC = `{winner_pr_auc:.4f}`)\n",
    ]

    existing = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    log_path.write_text(existing + "\n".join(run2_lines), encoding="utf-8")
    print("Appended Run 2 comparison to EXPERIMENT_LOG.md")

if __name__ == "__main__":
    run_tuning(n_trials=20)
