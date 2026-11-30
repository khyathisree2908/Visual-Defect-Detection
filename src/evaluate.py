
from pathlib import Path
import time
import gc

import cv2
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    ConfusionMatrixDisplay
)

from anomalib.models import Patchcore
from anomalib.engine import Engine
from anomalib.data import PredictDataset


ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "Dataset" / "MVTECH"

RESULTS = ROOT / "results"

OUTPUT = RESULTS / "evaluation"

OUTPUT.mkdir(parents=True, exist_ok=True)

# Start with screw to save time.
CATEGORIES = ["screw"]

# Use None to evaluate all test images.
MAX_IMAGES_PER_CLASS = 10

PIXEL_THRESHOLDS = {
    "screw": 0.40
}

rng = np.random.default_rng(42)


def to_numpy(value):

    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()

    return np.asarray(value)


def find_checkpoint(category):

    checkpoints = list(
        (RESULTS / category).rglob("model.ckpt")
    )

    if not checkpoints:
        return None

    latest = [
        p for p in checkpoints
        if "latest" in p.parts
    ]

    return max(
        latest or checkpoints,
        key=lambda p: p.stat().st_mtime
    )


summary = []
all_records = []

for category in CATEGORIES:

    print("\n" + "=" * 60)
    print("EVALUATING:", category.upper())
    print("=" * 60)

    checkpoint = find_checkpoint(category)

    if checkpoint is None:
        print("Checkpoint not available")
        continue

    model = Patchcore.load_from_checkpoint(
        str(checkpoint),
        map_location="cpu",
        weights_only=False
    )

    model.eval()

    engine = Engine(
        accelerator="cpu",
        devices=1,
        default_root_dir=OUTPUT / category
    )

    test_folder = DATASET / category / "test"

    y_true = []
    y_pred = []
    scores = []
    times = []

    iou_values = []
    dice_values = []
    pixel_auc_values = []

    for defect_folder in sorted(
        test_folder.iterdir()
    ):

        if not defect_folder.is_dir():
            continue

        defect_type = defect_folder.name

        actual = 0 if defect_type == "good" else 1

        images = sorted(
            defect_folder.glob("*.png")
        )

        rng.shuffle(images)

        if MAX_IMAGES_PER_CLASS is not None:

            images = images[:MAX_IMAGES_PER_CLASS]

        for image_path in images:

            try:

                dataset = PredictDataset(
                    path=image_path
                )

                start = time.perf_counter()

                predictions = engine.predict(
                    model=model,
                    dataset=dataset,
                    return_predictions=True
                )

                elapsed = (
                    time.perf_counter() - start
                )

                prediction = predictions[0]

                predicted = int(
                    to_numpy(
                        prediction.pred_label
                    ).reshape(-1)[0]
                )

                score = float(
                    to_numpy(
                        prediction.pred_score
                    ).reshape(-1)[0]
                )

                anomaly_map = to_numpy(
                    prediction.anomaly_map
                ).squeeze()

                if category in PIXEL_THRESHOLDS:

                    mask = (
                        anomaly_map >
                        PIXEL_THRESHOLDS[category]
                    ).astype(np.uint8)

                else:

                    mask = (
                        to_numpy(
                            prediction.pred_mask
                        ).squeeze() > 0
                    ).astype(np.uint8)

                y_true.append(actual)
                y_pred.append(predicted)
                scores.append(score)
                times.append(elapsed)

                iou = None
                dice = None
                pixel_auc = None

                # Ground truth is used only
                # AFTER model inference.

                if actual == 1:

                    gt_path = (
                        DATASET
                        / category
                        / "ground_truth"
                        / defect_type
                        / f"{image_path.stem}_mask.png"
                    )

                    gt = cv2.imread(
                        str(gt_path),
                        cv2.IMREAD_GRAYSCALE
                    )

                    if gt is not None:

                        gt = gt > 0

                        resized_mask = cv2.resize(
                            mask,
                            (gt.shape[1], gt.shape[0]),
                            interpolation=cv2.INTER_NEAREST
                        ) > 0

                        resized_map = cv2.resize(
                            anomaly_map,
                            (gt.shape[1], gt.shape[0])
                        )

                        intersection = np.logical_and(
                            gt, resized_mask
                        ).sum()

                        union = np.logical_or(
                            gt, resized_mask
                        ).sum()

                        iou = (
                            intersection / union
                            if union > 0 else 0
                        )

                        denominator = (
                            gt.sum() + resized_mask.sum()
                        )

                        dice = (
                            2 * intersection / denominator
                            if denominator > 0 else 0
                        )

                        iou_values.append(iou)
                        dice_values.append(dice)

                        if np.unique(gt).size == 2:

                            pixel_auc = roc_auc_score(
                                gt.flatten(),
                                resized_map.flatten()
                            )

                            pixel_auc_values.append(
                                pixel_auc
                            )

                all_records.append({
                    "Category": category,
                    "Image": image_path.name,
                    "Defect Type": defect_type,
                    "Actual": actual,
                    "Predicted": predicted,
                    "Anomaly Score": score,
                    "Time Seconds": elapsed,
                    "IoU": iou,
                    "Dice": dice,
                    "Pixel AUROC": pixel_auc
                })

                print(
                    f"{category} | {defect_type} | "
                    f"{image_path.name} | "
                    f"Actual={actual} | "
                    f"Predicted={predicted} | "
                    f"Score={score:.4f}"
                )

            except Exception as error:

                print("FAILED:", image_path, error)

                all_records.append({
                    "Category": category,
                    "Image": image_path.name,
                    "Defect Type": defect_type,
                    "Error": str(error)
                })

    if not y_true:
        continue

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    auc = (
        roc_auc_score(y_true, scores)
        if len(set(y_true)) == 2 else np.nan
    )

    cm = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    false_rejection = (
        fp / (fp + tn)
        if fp + tn > 0 else np.nan
    )

    false_acceptance = (
        fn / (fn + tp)
        if fn + tp > 0 else np.nan
    )

    metrics = {
        "Category": category,
        "Test Images": len(y_true),
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1 Score": f1 * 100,
        "Image AUROC": auc * 100,
        "Mean IoU": (
            np.mean(iou_values) * 100
            if iou_values else np.nan
        ),
        "Mean Dice": (
            np.mean(dice_values) * 100
            if dice_values else np.nan
        ),
        "Mean Defective Image Pixel AUROC": (
            np.mean(pixel_auc_values) * 100
            if pixel_auc_values else np.nan
        ),
        "False Rejection Rate": (
            false_rejection * 100
        ),
        "False Acceptance Rate": (
            false_acceptance * 100
        ),
        "Average Prediction Time": np.mean(times)
    }

    summary.append(metrics)

    print("\nFINAL PERFORMANCE METRICS")
    print("-" * 60)

    for key, value in metrics.items():

        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["GOOD", "DEFECTIVE"]
    )

    display.plot(cmap="Blues")

    plt.title(
        f"{category.upper()} - Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{category}_confusion_matrix.png",
        dpi=200
    )

    plt.close()

    del model, engine

    gc.collect()


pd.DataFrame(summary).to_csv(
    OUTPUT / "performance_metrics.csv",
    index=False
)

pd.DataFrame(all_records).to_csv(
    OUTPUT / "individual_predictions.csv",
    index=False
)

print("\nEVALUATION COMPLETED")
print("Results saved in:", OUTPUT)
