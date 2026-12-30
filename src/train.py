from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FraudFeatureEngineer, time_based_split


def recall_at_fpr(y_true: pd.Series, y_probs: np.ndarray, max_fpr: float = 0.01) -> float:
    """Computes maximum Recall achievable while keeping False Positive Rate <= max_fpr."""
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    valid_idx = np.where(fpr <= max_fpr)[0]
    return float(tpr[valid_idx[-1]]) if len(valid_idx) > 0 else 0.0


def run_baselines():
    # 1. Load dataset and apply chronological 80/20 split
    df = pd.read_csv("data/raw/creditcard.csv")
    X_train, X_val, y_train, y_val = time_based_split(df, train_ratio=0.8)

    # 2. Define baseline models with balanced class weights
    models = {
        "Logistic Regression (balanced)": Pipeline([
            ("features", FraudFeatureEngineer()),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]),
        "Random Forest (balanced)": Pipeline([
            ("features", FraudFeatureEngineer()),
            ("clf", RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42,
            )),
        ]),
    }

    results = []
    best_model_name = None
    best_pr_auc = -1.0
    best_pipeline = None

    # 3. Train and evaluate each baseline
    for name, pipeline in models.items():
        print(f"Training {name}...")
        pipeline.fit(X_train, y_train)
        val_probs = pipeline.predict_proba(X_val)[:, 1]

        pr_auc = average_precision_score(y_val, val_probs)
        rec_1pct_fpr = recall_at_fpr(y_val, val_probs, max_fpr=0.01)

        print(f"  -> PR-AUC: {pr_auc:.4f} | Recall@1%FPR: {rec_1pct_fpr:.4f}")
        results.append((name, pr_auc, rec_1pct_fpr))

        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_model_name = name
            best_pipeline = pipeline

    # 4. Save the winning baseline artifact
    Path("models").mkdir(exist_ok=True)
    joblib.dump(best_pipeline, "models/baseline_pipeline.joblib")
    print(f"\nSaved best baseline ({best_model_name}) to models/baseline_pipeline.joblib")

    # 5. Write results to EXPERIMENT_LOG.md
    log_path = Path("EXPERIMENT_LOG.md")
    today = datetime.now().strftime("%Y-%m-%d")

    lines = [
        "# Experiment Log — Fraud Scoring API\n",
        f"## Run 1: Baseline Models ({today})",
        "- **Split:** Chronological 80/20 (`time_based_split`, no future leakage)",
        f"- **Train Rows:** {len(X_train):,} (Frauds: {int(y_train.sum())})",
        f"- **Val Rows:** {len(X_val):,} (Frauds: {int(y_val.sum())})",
        "- **Features:** 28 PCA + 7 engineered (`hour_sin`, `hour_cos`, `amount_log`, `is_micro_tx`, `tx_velocity_1h`, `seconds_since_prev_tx`, `amount_to_rolling_mean_ratio`)\n",
        "| Model | Class Weight | PR-AUC (Val) | Recall @ 1% FPR (Val) |",
        "| :--- | :--- | :---: | :---: |",
    ]
    for name, pr_auc, rec in results:
        lines.append(f"| {name} | `balanced` | **{pr_auc:.4f}** | **{rec:.4f}** |")

    lines.append(f"\n**Best Baseline:** `{best_model_name}` (PR-AUC = `{best_pr_auc:.4f}`)\n")

    log_path.write_text("\n".join(lines), encoding="utf-8")
    print("Logged baseline metrics to EXPERIMENT_LOG.md")


if __name__ == "__main__":
    run_baselines()
