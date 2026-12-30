import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def time_based_split(
    df: pd.DataFrame,
    target_col: str = "Class",
    time_col: str = "Time",
    train_ratio: float = 0.8,
):
    """
    Chronologically splits data into train and validation sets to prevent future leakage.
    """
    df_sorted = df.sort_values(time_col).reset_index(drop=True)
    split_idx = int(len(df_sorted) * train_ratio)

    train_df = df_sorted.iloc[:split_idx].copy()
    val_df = df_sorted.iloc[split_idx:].copy()

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_val = val_df.drop(columns=[target_col])
    y_val = val_df[target_col]

    return X_train, X_val, y_train, y_val


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Leak-free feature engineering pipeline for credit card fraud scoring:
    - Cyclic hour-of-day encoding (captures 2 AM - 5 AM fraud spikes)
    - Log amount & micro-transaction flag (captures <= $1 card-testing probes)
    - Causal velocity & amount-ratio features (uses strictly past transactions)
    """

    def __init__(self, window_seconds: int = 3600):
        self.window_seconds = window_seconds

    def fit(self, X: pd.DataFrame, y=None):
        # Store training median amount as a safe fallback for single-row API inference
        self.train_median_amount_ = float(X["Amount"].median()) if len(X) > 0 else 22.0
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # 1. Time-of-Day Cyclic Features (0-23 hours)
        hour = (df["Time"] // 3600) % 24
        df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

        # 2. Amount Distribution & Card-Testing Probe Features
        df["amount_log"] = np.log1p(df["Amount"])
        df["is_micro_tx"] = (df["Amount"] <= 1.0).astype(int)

        # 3. Causal Velocity & Amount-Ratio Features (strictly past-looking)
        if len(df) > 1:
            # Convert elapsed seconds to a pseudo-datetime index for time-based rolling
            dt_index = pd.to_datetime(df["Time"], unit="s")
            temp = pd.Series(df["Amount"].values, index=dt_index)

            # Rolling window over past `window_seconds` excluding current row (closed="left")
            window_str = f"{self.window_seconds}s"
            rolling_count = temp.rolling(window_str, closed="left").count().fillna(0.0)
            rolling_mean = temp.rolling(window_str, closed="left").mean().fillna(self.train_median_amount_)

            # Time elapsed since immediately preceding transaction
            time_diff = df["Time"].diff().fillna(0.0).clip(lower=0.0)

            df["tx_velocity_1h"] = rolling_count.values
            df["seconds_since_prev_tx"] = time_diff.values
            df["amount_to_rolling_mean_ratio"] = df["Amount"].values / (rolling_mean.values + 1e-5)
        else:
            # Safe defaults when scoring a single live transaction in FastAPI
            df["tx_velocity_1h"] = 0.0
            df["seconds_since_prev_tx"] = 0.0
            df["amount_to_rolling_mean_ratio"] = df["Amount"].values / (self.train_median_amount_ + 1e-5)

        # Drop raw unscaled Time and Amount
        return df.drop(columns=["Time", "Amount"])
