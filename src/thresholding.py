from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.features import time_based_split

def compute_total_cost(
    y_true: np.ndarray,
    amounts: np.ndarray,
    probs: np.ndarray,
    review_thresh: float,
    block_thresh: float,
    review_cost: float = 10.0,
    block_fp_cost: float = 25.0,
    review_catch_rate: float = 0.85,
) -> dict:
    """
    Calculates total dollar loss under a 3-tier decision policy:
      - prob < review_thresh                -> APPROVE
      - review_thresh <= prob < block_thresh -> REVIEW (manual/OTP check)
      - prob >= block_thresh                 -> BLOCK
    """
    is_fraud = y_true == 1
    is_legit = ~is_fraud

    approved = probs < review_thresh
    reviewed = (probs >= review_thresh) & (probs < block_thresh)
    blocked = probs >= block_thresh

    # 1. Fraud losses:
    #    - Approved fraud = 100% of transaction amount lost
    #    - Reviewed fraud = (1 - review_catch_rate) slips through
    #    - Blocked fraud  = $0 lost
    missed_fraud_approved = amounts[is_fraud & approved].sum()
    missed_fraud_reviewed = amounts[is_fraud & reviewed].sum() * (1.0 - review_catch_rate)
    fraud_loss = float(missed_fraud_approved + missed_fraud_reviewed)

    # 2. Operational / Friction costs on legitimate transactions:
    fp_review_count = int((is_legit & reviewed).sum())
    fp_block_count = int((is_legit & blocked).sum())
    ops_cost = float(fp_review_count * review_cost + fp_block_count * block_fp_cost)

    total_cost = fraud_loss + ops_cost
    return {
        "review_thresh": review_thresh,
        "block_thresh": block_thresh,
        "total_cost": total_cost,
        "fraud_loss": fraud_loss,
        "ops_cost": ops_cost,
        "fp_reviews": fp_review_count,
        "fp_blocks": fp_block_count,
        "frauds_blocked": int((is_fraud & blocked).sum()),
        "frauds_reviewed": int((is_fraud & reviewed).sum()),
        "frauds_missed": int((is_fraud & approved).sum()),
    }

def optimize_thresholds():
    print("Loading validation data and best trained model...")
    df = pd.read_csv("data/raw/creditcard.csv")
    _, X_val, _, y_val = time_based_split(df, train_ratio=0.8)

    # Pick whichever saved model achieved the highest PR-AUC (baseline RF vs tuned GBM)
    from sklearn.metrics import average_precision_score

    candidates = {}
    for model_name, path in [
        ("Random Forest (Baseline)", "models/baseline_pipeline.joblib"),
        ("Gradient Boosting (Optuna)", "models/gbm_pipeline.joblib"),
    ]:
        if Path(path).exists():
            pipe = joblib.load(path)
            probs = pipe.predict_proba(X_val)[:, 1]
            pr_auc = average_precision_score(y_val, probs)
            candidates[model_name] = (pipe, probs, pr_auc)

    best_name = max(candidates, key=lambda k: candidates[k][2])
    best_pipe, val_probs, best_pr_auc = candidates[best_name]
    print(f"Selected Model: {best_name} (Val PR-AUC: {best_pr_auc:.4f})")

    y_arr = y_val.to_numpy()
    amounts = X_val["Amount"].to_numpy()

    # 1. Compare against naive default threshold (0.50 hard block, no review tier)
    naive_res = compute_total_cost(y_arr, amounts, val_probs, review_thresh=0.50, block_thresh=0.50)

    # 2. Grid search optimal (review_thresh, block_thresh) pair to minimize total dollar loss
    best_res = None
    grid = np.linspace(0.05, 0.95, 37)  # step = 0.025
    for r_th in grid:
        for b_th in grid:
            if b_th <= r_th + 0.05:
                continue
            res = compute_total_cost(y_arr, amounts, val_probs, review_thresh=float(r_th), block_thresh=float(b_th))
            if best_res is None or res["total_cost"] < best_res["total_cost"]:
                best_res = res

    savings = naive_res["total_cost"] - best_res["total_cost"]
    print("\n--- Cost-Based Threshold Optimization (Validation Set) ---")
    print(f"Naive 0.50 Cutoff Total Cost : ${naive_res['total_cost']:,.2f} "
          f"(Fraud Loss: ${naive_res['fraud_loss']:,.2f} | Ops/FP Cost: ${naive_res['ops_cost']:,.2f})")
    print(f"Optimal 3-Tier Policy Cost   : ${best_res['total_cost']:,.2f} "
          f"(Fraud Loss: ${best_res['fraud_loss']:,.2f} | Ops/FP Cost: ${best_res['ops_cost']:,.2f})")
    print(f"Net Dollar Savings           : ${savings:,.2f}")
    print(f"Optimal Thresholds           : APPROVE < {best_res['review_thresh']:.3f} <= REVIEW < {best_res['block_thresh']:.3f} <= BLOCK")

    # 3. Save complete production artifact (pipeline + thresholds + metadata) for FastAPI
    artifact = {
        "model_name": best_name,
        "pipeline": best_pipe,
        "review_threshold": round(best_res["review_thresh"], 4),
        "block_threshold": round(best_res["block_thresh"], 4),
        "val_pr_auc": round(float(best_pr_auc), 4),
    }
    joblib.dump(artifact, "models/production_artifact.joblib")
    print("\nSaved production artifact to models/production_artifact.joblib")

    # 4. Append Run 3 results to EXPERIMENT_LOG.md
    log_path = Path("EXPERIMENT_LOG.md")
    today = datetime.now().strftime("%Y-%m-%d")

    run3_lines = [
        f"\n---\n\n## Run 3: Cost-Based Threshold Optimization ({today})",
        f"- **Selected Model:** `{best_name}` (Val PR-AUC = `{best_pr_auc:.4f}`)",
        "- **Cost Assumptions:** Missed Fraud = `100% of Tx Amount` | Manual/OTP Review FP = `$10.00` | Hard Block FP = `$25.00` | Review Catch Rate = `85%`",
        f"- **Optimal Decision Policy:** `APPROVE` (`< {best_res['review_thresh']:.3f}`) | `REVIEW` (`{best_res['review_thresh']:.3f} – {best_res['block_thresh']:.3f}`) | `BLOCK` (`>= {best_res['block_thresh']:.3f}`)\n",
        "| Policy | Fraud Loss ($) | FP Ops/Friction Cost ($) | Total Dollar Cost ($) | Frauds Blocked / Reviewed / Missed |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Naive Cutoff (`0.50` single threshold) | ${naive_res['fraud_loss']:,.2f} | ${naive_res['ops_cost']:,.2f} | **${naive_res['total_cost']:,.2f}** | {naive_res['frauds_blocked']} / {naive_res['frauds_reviewed']} / {naive_res['frauds_missed']} |",
        f"| **Optimized 3-Tier Policy** | **${best_res['fraud_loss']:,.2f}** | **${best_res['ops_cost']:,.2f}** | **${best_res['total_cost']:,.2f}** | **{best_res['frauds_blocked']} / {best_res['frauds_reviewed']} / {best_res['frauds_missed']}** |",
        f"\n**Estimated Validation Savings vs. Naive 0.50 Cutoff:** **${savings:,.2f}**\n",
    ]

    existing = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    log_path.write_text(existing + "\n".join(run3_lines), encoding="utf-8")
    print("Appended Run 3 cost optimization results to EXPERIMENT_LOG.md")

if __name__ == "__main__":
    optimize_thresholds()
