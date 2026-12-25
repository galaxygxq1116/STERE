from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]


def normalized_data(target, exog, artifact, train_end):
    normalized = []
    for data, key in ((target, "target_scaler"), (exog, "exog_scaler")):
        scaler = StandardScaler().fit(data.iloc[:train_end].to_numpy())
        saved = artifact[key]
        if (
            saved["n_samples_seen"] != train_end
            or not np.allclose(saved["mean"], scaler.mean_)
            or not np.allclose(saved["scale"], scaler.scale_)
        ):
            raise ValueError(f"Saved {key} does not match the original training split.")
        normalized.append((data.to_numpy() - saved["mean"]) / saved["scale"])
    return np.concatenate(normalized, axis=1)


def metrics(errors, target_scale):
    squared = np.square(errors)
    mae_norm = np.abs(errors).mean()
    return {
        "mae_norm": float(mae_norm),
        "mse_norm": float(squared.mean()),
        "rmse_norm": float(np.sqrt(squared.mean(axis=1)).mean()),
        "mae": float(mae_norm * target_scale),
    }
