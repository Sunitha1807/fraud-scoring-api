from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap

# Plain-English descriptions for engineered & key features
FEATURE_LABELS = {
    "hour_sin": "Unusual time of day (cyclic hour sine)",
    "hour_cos": "Unusual time of day (cyclic hour cosine)",
    "amount_log": "Transaction dollar amount scale",
    "is_micro_tx": "Low-value card-testing probe (<= $1.00)",
    "tx_velocity_1h": "High recent transaction volume (1h window)",
    "seconds_since_prev_tx": "Rapid back-to-back transaction timing",
    "amount_to_rolling_mean_ratio": "Transaction amount spike vs. recent average",
}

def extract_positive_shap_values(shap_output, n_features: int) -> np.ndarray:
    """Normalizes SHAP output across binary classifiers (RF list/3D vs GBM 2D) into 1D array."""
    if isinstance(shap_output, list):
        # Older SHAP versions return [class_0_array, class_1_array]
        arr = np.asarray(shap_output[1])
    else:
        arr = np.asarray(shap_output)

    if arr.ndim == 3:
        # Shape: (1, n_features, 2) -> take row 0, all features, class 1
        return arr[0, :, 1]
    if arr.ndim == 2:
        # Shape: (1, n_features) -> take row 0
        return arr[0, :]
    return arr.reshape(-1)[:n_features]

def get_top_risk_reasons(
    tx_df: pd.DataFrame,
    pipeline,
    explainer: shap.TreeExplainer,
    top_k: int = 3,
) -> list[dict]:
    """
    Transforms a single-row transaction DataFrame, computes SHAP values,
    and returns the top K risk factors driving the fraud score upward.
    """
    fe = pipeline.named_steps["features"]
    X_transformed = fe.transform(tx_df)
    feature_names = list(X_transformed.columns)

    raw_shap = explainer.shap_values(X_transformed)
    shap_1d = extract_positive_shap_values(raw_shap, len(feature_names))

    # Rank features by positive risk contribution first (fallback to absolute impact)
    ranked_indices = np.argsort(shap_1d)[::-1]

    reasons = []
    for idx in ranked_indices[:top_k]:
        feat = feature_names[idx]
        impact = float(shap_1d[idx])
        val = float(X_transformed.iloc[0, idx])
        reasons.append({
            "feature": feat,
            "description": FEATURE_LABELS.get(feat, f"Anomalous pattern in PCA component {feat}"),
            "feature_value": round(val, 4),
            "shap_impact": round(impact, 4),
            "direction": "increases_risk" if impact > 0 else "decreases_risk",
        })
    return reasons

def build_and_export_bundle():
    print("Loading production artifact from models/production_artifact.joblib...")
    artifact = joblib.load("models/production_artifact.joblib")
    pipeline = artifact["pipeline"]
    clf = pipeline.named_steps["clf"]

    print(f"Building SHAP TreeExplainer for {artifact['model_name']}...")
    explainer = shap.TreeExplainer(clf)

    # Verify on a real fraud transaction from validation data
    df = pd.read_csv("data/raw/creditcard.csv")
    sample_fraud = df[df["Class"] == 1].drop(columns=["Class"]).iloc[[-1]]

    prob = float(pipeline.predict_proba(sample_fraud)[0, 1])
    reasons = get_top_risk_reasons(sample_fraud, pipeline, explainer, top_k=3)

    print(f"\nSample Fraud Transaction Score: {prob:.4f}")
    print("Top 3 Risk Reasons:")
    for rank, r in enumerate(reasons, start=1):
        print(f"  {rank}. {r['feature']} ({r['description']}) | value={r['feature_value']} | shap={r['shap_impact']:+.4f}")

    # Serialize full bundle (pipeline + explainer + thresholds + metadata)
    bundle = {
        "model_name": artifact["model_name"],
        "pipeline": pipeline,
        "explainer": explainer,
        "review_threshold": artifact["review_threshold"],
        "block_threshold": artifact["block_threshold"],
        "val_pr_auc": artifact["val_pr_auc"],
    }
    out_path = Path("models/fraud_explainer_bundle.joblib")
    joblib.dump(bundle, out_path)
    print(f"\nSerialized model + SHAP explainer bundle to {out_path}")

if __name__ == "__main__":
    build_and_export_bundle()
