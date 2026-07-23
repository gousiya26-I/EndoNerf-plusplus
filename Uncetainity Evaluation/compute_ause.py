import os
import numpy as np
import pandas as pd

# ==========================================================
# Paths
# ==========================================================

ERROR_DIR = "/scratch/project_2017044/logs2/Uncertainity/error_maps"
UNC_DIR = "/scratch/project_2017044/logs2/Uncertainity/renderonly_path_fixidentity_050000/uncertainty"

OUTPUT_CURVE = "ause_curve.csv"

# ==========================================================

fractions = np.linspace(0.0, 1.0, 101)

all_predicted = []
all_oracle = []

error_files = sorted(
    [f for f in os.listdir(ERROR_DIR) if f.endswith(".npy")]
)

print(f"\nFound {len(error_files)} frames\n")

for i, err_file in enumerate(error_files):

    idx = os.path.splitext(err_file)[0]

    # ------------------------------------------------------
    # Convert error filename (000061.npy) -> uncertainty (061.unc.npy)
    # ------------------------------------------------------

    frame_id = int(idx)

    unc_file = f"{frame_id:03d}.unc.npy"

    err_path = os.path.join(ERROR_DIR, err_file)
    unc_path = os.path.join(UNC_DIR, unc_file)

    if not os.path.exists(unc_path):
        print(f"Missing uncertainty map: {unc_file}")
        continue

    # ------------------------------------------------------
    # Load data
    # ------------------------------------------------------

    error = np.load(err_path).astype(np.float32)

    # Stored uncertainty is LOG VARIANCE
    log_var = np.load(unc_path).astype(np.float32)

    # Convert to variance
    uncertainty = np.exp(log_var)

    error = np.squeeze(error)
    uncertainty = np.squeeze(uncertainty)

    if error.shape != uncertainty.shape:
        print(f"Shape mismatch: {idx}")
        continue

    error = error.flatten()
    uncertainty = uncertainty.flatten()

    mask = np.isfinite(error) & np.isfinite(uncertainty)

    error = error[mask]
    uncertainty = uncertainty[mask]

    if len(error) < 10:
        print(f"Skipping frame {frame_id}: insufficient valid pixels")
        continue

    N = len(error)

    # ------------------------------------------------------
    # Highest uncertainty first
    # ------------------------------------------------------

    pred_order = np.argsort(uncertainty)[::-1]

    # ------------------------------------------------------
    # Oracle = highest true error first
    # ------------------------------------------------------

    oracle_order = np.argsort(error)[::-1]

    pred_curve = []
    oracle_curve = []

    for frac in fractions:

        keep = max(1, int((1.0 - frac) * N))

        pred_pixels = pred_order[-keep:]
        oracle_pixels = oracle_order[-keep:]

        pred_curve.append(np.mean(error[pred_pixels]))
        oracle_curve.append(np.mean(error[oracle_pixels]))

    pred_curve = np.asarray(pred_curve)
    oracle_curve = np.asarray(oracle_curve)

    # ------------------------------------------------------
    # Normalize curves
    # ------------------------------------------------------

    if pred_curve[0] > 0:
        pred_curve /= pred_curve[0]

    if oracle_curve[0] > 0:
        oracle_curve /= oracle_curve[0]

    all_predicted.append(pred_curve)
    all_oracle.append(oracle_curve)

    print(f"[{i+1}/{len(error_files)}] Frame {frame_id}")

# ==========================================================
# Check
# ==========================================================

if len(all_predicted) == 0:
    raise RuntimeError("No valid frames found.")

# ==========================================================
# Average curves
# ==========================================================

all_predicted = np.asarray(all_predicted)
all_oracle = np.asarray(all_oracle)

mean_predicted = np.mean(all_predicted, axis=0)
mean_oracle = np.mean(all_oracle, axis=0)

# ==========================================================
# Compute AUSE
# ==========================================================

ause = np.trapezoid(
    np.abs(mean_predicted - mean_oracle),
    fractions
)

print("\n===================================")
print(f"AUSE : {ause:.6f}")
print("===================================")

# ==========================================================
# Save curves
# ==========================================================

df = pd.DataFrame({
    "FractionRemoved": fractions,
    "PredictedCurve": mean_predicted,
    "OracleCurve": mean_oracle,
})

df.to_csv(OUTPUT_CURVE, index=False)

print("\nSaved:")
print(OUTPUT_CURVE)