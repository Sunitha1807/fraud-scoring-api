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
