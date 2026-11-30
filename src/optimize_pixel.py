
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from anomalib.models import Patchcore
from anomalib.engine import Engine
from anomalib.data import PredictDataset

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "Dataset" / "MVTECH" / "screw"

OUTPUT = ROOT / "results" / "pixel_optimization"

OUTPUT.mkdir(parents=True, exist_ok=True)

CHECKPOINT = (
    ROOT / "results" / "screw" / "Patchcore"
    / "MVTec_screw" / "latest"
    / "weights" / "lightning" / "model.ckpt"
)

THRESHOLDS = np.arange(0.20, 0.81, 0.05)

MAX_IMAGES_PER_TYPE = 5

rng = np.random.default_rng(42)

print("=" * 60)
print("PIXEL THRESHOLD OPTIMIZATION")
print("=" * 60)

model = Patchcore.load_from_checkpoint(
    str(CHECKPOINT),
    map_location="cpu",
    weights_only=False
)

model.eval()

engine = Engine(
    accelerator="cpu",
    devices=1,
    default_root_dir=OUTPUT
)

records = []

for folder in sorted(
    (DATASET / "test").iterdir()
):

    if not folder.is_dir():
        continue

    defect_type = folder.name

    images = sorted(folder.glob("*.png"))

    rng.shuffle(images)

    images = images[:MAX_IMAGES_PER_TYPE]

    for image_path in images:

        print(
            "Analyzing:",
            defect_type,
            image_path.name
        )

        predictions = engine.predict(
            model=model,
            dataset=PredictDataset(
                path=image_path
            ),
            return_predictions=True
        )

        anomaly_map = (
            predictions[0]
            .anomaly_map
            .detach()
            .cpu()
            .numpy()
            .squeeze()
        )

        is_good = defect_type == "good"

        if is_good:

            original = cv2.imread(
                str(image_path)
            )

            gt = np.zeros(
                original.shape[:2],
                dtype=bool
            )

        else:

            gt_path = (
                DATASET
                / "ground_truth"
                / defect_type
                / f"{image_path.stem}_mask.png"
            )

            gt_image = cv2.imread(
                str(gt_path),
                cv2.IMREAD_GRAYSCALE
            )

            if gt_image is None:

                print("Missing mask:", gt_path)
                continue

            gt = gt_image > 0

        for threshold in THRESHOLDS:

            mask = (
                anomaly_map > threshold
            ).astype(np.uint8)

            predicted = cv2.resize(
                mask,
                (gt.shape[1], gt.shape[0]),
                interpolation=cv2.INTER_NEAREST
            ) > 0

            intersection = np.logical_and(
                predicted, gt
            ).sum()

            union = np.logical_or(
                predicted, gt
            ).sum()

            denominator = (
                predicted.sum() + gt.sum()
            )

            iou = (
                intersection / union
                if union > 0 else 1.0
            )

            dice = (
                2 * intersection / denominator
                if denominator > 0 else 1.0
            )

            false_positive_pixels = (
                np.logical_and(
                    predicted, ~gt
                ).sum()
            )

            background_pixels = (~gt).sum()

            false_positive_rate = (
                false_positive_pixels
                / background_pixels
                if background_pixels > 0
                else 0
            )

            records.append({
                "Image": image_path.name,
                "Defect Type": defect_type,
                "Is Good": is_good,
                "Threshold": round(
                    float(threshold), 2
                ),
                "IoU": iou * 100,
                "Dice": dice * 100,
                "False Positive Pixels":
                    false_positive_rate * 100
            })

df = pd.DataFrame(records)

defective = df[~df["Is Good"]]

good = df[df["Is Good"]]

summary = defective.groupby(
    "Threshold"
)[["IoU", "Dice"]].mean()

summary["Good Image False Positive Pixels"] = (
    good.groupby("Threshold")[
        "False Positive Pixels"
    ].mean()
)

summary = summary.reset_index()

best = summary.sort_values(
    by=[
        "IoU",
        "Good Image False Positive Pixels"
    ],
    ascending=[False, True]
).iloc[0]

print("\nPIXEL THRESHOLD COMPARISON")

print(summary.to_string(index=False))

print("\nBEST CANDIDATE PIXEL THRESHOLD")

print(best.to_string())

df.to_csv(
    OUTPUT / "pixel_predictions.csv",
    index=False
)

summary.to_csv(
    OUTPUT / "pixel_threshold_comparison.csv",
    index=False
)

pd.DataFrame([best]).to_csv(
    OUTPUT / "best_pixel_threshold.csv",
    index=False
)

plt.figure(figsize=(10, 6))

plt.plot(
    summary["Threshold"],
    summary["IoU"],
    marker="o",
    label="Mean IoU"
)

plt.plot(
    summary["Threshold"],
    summary["Dice"],
    marker="o",
    label="Mean Dice"
)

plt.plot(
    summary["Threshold"],
    summary["Good Image False Positive Pixels"],
    label="False Positive Pixels"
)

plt.axvline(
    best["Threshold"],
    linestyle="--",
    label="Candidate Threshold"
)

plt.xlabel("Pixel Threshold")
plt.ylabel("Performance (%)")
plt.title("Defect Localization Optimization")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT / "pixel_optimization_graph.png",
    dpi=200
)

plt.close()

print("\nPIXEL OPTIMIZATION COMPLETED")

print("Results saved in:", OUTPUT)

print(
    "Candidate threshold requires "
    "independent validation."
)
