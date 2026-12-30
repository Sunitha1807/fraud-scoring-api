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
