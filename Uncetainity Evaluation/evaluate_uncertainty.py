import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

# -------------------------------------------------
# Paths
# -------------------------------------------------

ERROR_DIR = "/scratch/project_2017044/logs2/Uncertainity/error_maps"
UNC_DIR = "/scratch/project_2017044/logs2/Uncertainity/renderonly_path_fixidentity_050000/uncertainty"

results = []

error_files = sorted(
    [f for f in os.listdir(ERROR_DIR) if f.endswith(".npy")]
)

print(f"Found {len(error_files)} error maps")

all_error = []
all_unc = []

for err_file in error_files:

    # Example:
    # err_file = "000061.npy"
    # idx = "000061"

    idx = os.path.splitext(err_file)[0]

    # Convert 000061 -> 61 -> 061
    frame_id = int(idx)

    unc_file = f"{frame_id:03d}.unc.npy"

    err_path = os.path.join(ERROR_DIR, err_file)
    unc_path = os.path.join(UNC_DIR, unc_file)

    if not os.path.exists(unc_path):
        print("Missing uncertainty:", unc_file)
        continue

    error = np.load(err_path)

    # Load log variance
    log_var = np.load(unc_path)

    # Convert log variance -> variance
    uncertainty = np.exp(log_var)

    error = np.squeeze(error)
    uncertainty = np.squeeze(uncertainty)

    if error.shape != uncertainty.shape:
        print(
            f"Shape mismatch: {idx} "
            f"{error.shape} vs {uncertainty.shape}"
        )
        continue

    error = error.flatten()
    uncertainty = uncertainty.flatten()

    mask = np.isfinite(error) & np.isfinite(uncertainty)

    error = error[mask]
    uncertainty = uncertainty[mask]

    if len(error) < 10:
        print(f"Skipping {idx}: too few valid pixels")
        continue

    all_error.append(error)
    all_unc.append(uncertainty)

    try:
        pearson = pearsonr(error, uncertainty)[0]
    except Exception:
        pearson = np.nan

    try:
        spearman = spearmanr(error, uncertainty)[0]
    except Exception:
        spearman = np.nan

    results.append({
        "Frame": frame_id,
        "Pearson": pearson,
        "Spearman": spearman,
        "MeanError": np.mean(error),
        "MeanVariance": np.mean(uncertainty)
    })

# -------------------------------------------------
# Save results
# -------------------------------------------------

df = pd.DataFrame(results)

if len(df) == 0:
    print("\nNo matching frames were evaluated.")
    print("Please check the filenames in:")
    print(ERROR_DIR)
    print(UNC_DIR)
    exit()

df = df.sort_values("Frame")

df.to_csv("uncertainty_evaluation.csv", index=False)

print(df.head())

print("\n==============================")
print("PER-FRAME RESULTS")
print("==============================")

print("Average Pearson :", df["Pearson"].mean())
print("Average Spearman:", df["Spearman"].mean())

# -------------------------------------------------
# Global correlation
# -------------------------------------------------

all_error = np.concatenate(all_error)
all_unc = np.concatenate(all_unc)

print("\n==============================")
print("GLOBAL RESULTS")
print("==============================")

print("Pearson :", pearsonr(all_error, all_unc)[0])
print("Spearman:", spearmanr(all_error, all_unc)[0])

print("\nSaved uncertainty_evaluation.csv")