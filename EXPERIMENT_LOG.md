# Experiment Log — Fraud Scoring API

## Run 1: Baseline Models (2026-12-30)
- **Split:** Chronological 80/20 (`time_based_split`, no future leakage)
- **Train Rows:** 227,845 (Frauds: 417)
- **Val Rows:** 56,962 (Frauds: 75)
- **Features:** 28 PCA + 7 engineered (`hour_sin`, `hour_cos`, `amount_log`, `is_micro_tx`, `tx_velocity_1h`, `seconds_since_prev_tx`, `amount_to_rolling_mean_ratio`)

| Model | Class Weight | PR-AUC (Val) | Recall @ 1% FPR (Val) |
| :--- | :--- | :---: | :---: |
| Logistic Regression (balanced) | `balanced` | **0.7467** | **0.8667** |
| Random Forest (balanced) | `balanced` | **0.8216** | **0.8933** |

**Best Baseline:** `Random Forest (balanced)` (PR-AUC = `0.8216`)

---

## Run 2: Optuna-Tuned Gradient Boosting (2026-12-30)
- **Tuning:** Optuna TPE Sampler (`20` trials per model, maximizing validation PR-AUC)
- **Latency Benchmark:** Average single-transaction `predict_proba` time over 200 runs

| Model | PR-AUC (Val) | Recall @ 1% FPR (Val) | Single-Tx Latency (ms) |
| :--- | :---: | :---: | :---: |
| Random Forest (Baseline) | 0.8216 | 0.8933 | 51.142 ms |
| LightGBM (Optuna) | **0.8045** | **0.8800** | **2.773 ms** |
| XGBoost (Optuna) | **0.8068** | **0.8933** | **6.711 ms** |

**Best Model Overall:** `XGBoost (Optuna-tuned)` (PR-AUC = `0.8068`)

---

## Run 3: Cost-Based Threshold Optimization (2026-12-30)
- **Selected Model:** `Random Forest (Baseline)` (Val PR-AUC = `0.8216`)
- **Cost Assumptions:** Missed Fraud = `100% of Tx Amount` | Manual/OTP Review FP = `$10.00` | Hard Block FP = `$25.00` | Review Catch Rate = `85%`
- **Optimal Decision Policy:** `APPROVE` (`< 0.475`) | `REVIEW` (`0.475 – 0.575`) | `BLOCK` (`>= 0.575`)

| Policy | Fraud Loss ($) | FP Ops/Friction Cost ($) | Total Dollar Cost ($) | Frauds Blocked / Reviewed / Missed |
| :--- | :---: | :---: | :---: | :---: |
| Naive Cutoff (`0.50` single threshold) | $2,638.27 | $125.00 | **$2,763.27** | 57 / 0 / 18 |
| **Optimized 3-Tier Policy** | **$2,639.93** | **$65.00** | **$2,704.93** | **54 / 3 / 18** |

**Estimated Validation Savings vs. Naive 0.50 Cutoff:** **$58.34**
