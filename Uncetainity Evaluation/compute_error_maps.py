import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# -------------------------------------------------
# Paths
# -------------------------------------------------

GT_DIR = "/projappl/project_2017044/EndoNerf/Data/data2/images"

PRED_DIR = "/scratch/project_2017044/logs2/Uncertainity/renderonly_path_fixidentity_050000/estim"

OUT_ERROR = "/scratch/project_2017044/logs2/Uncertainity/error_maps"

OUT_HEAT = "/scratch/project_2017044/logs2/Uncertainity/error_heatmaps"

os.makedirs(OUT_ERROR, exist_ok=True)
os.makedirs(OUT_HEAT, exist_ok=True)

# -------------------------------------------------
# Build ground-truth lookup table
# -------------------------------------------------

gt_lookup = {}

for f in os.listdir(GT_DIR):
    if f.endswith(".png"):
        # Extract the numeric frame index
        digits = ''.join(filter(str.isdigit, os.path.splitext(f)[0]))
        if digits:
            gt_lookup[int(digits)] = f

print("Ground-truth images:", len(gt_lookup))

# -------------------------------------------------

pred_files = sorted([f for f in os.listdir(PRED_DIR) if f.endswith(".rgb.png")])

print("Predicted images:", len(pred_files))

for pred_file in pred_files:

    idx = int(pred_file.split(".")[0])

    if idx not in gt_lookup:
        print(f"Ground truth missing for frame {idx:06d}")
        continue

    gt_file = gt_lookup[idx]

    gt_path = os.path.join(GT_DIR, gt_file)
    pred_path = os.path.join(PRED_DIR, pred_file)

    gt = np.array(Image.open(gt_path)).astype(np.float32) / 255.0
    pred = np.array(Image.open(pred_path)).astype(np.float32) / 255.0

    if gt.shape != pred.shape:
        print(f"Shape mismatch: {gt_file}")
        continue

    # ---------------------------------------------
    # Absolute Error
    # ---------------------------------------------

    error = np.abs(gt - pred)
    error = error.mean(axis=2)

    np.save(
        os.path.join(OUT_ERROR, f"{idx:06d}.npy"),
        error
    )

    plt.figure(figsize=(6,5))
    plt.imshow(error, cmap="inferno")
    plt.axis("off")
    plt.colorbar()
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUT_HEAT, f"{idx:06d}.png"),
        dpi=200
    )

    plt.close()

    print(f"{idx:06d} done")

print("Finished!")