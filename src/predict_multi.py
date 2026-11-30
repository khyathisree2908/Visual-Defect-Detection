
from pathlib import Path
from functools import lru_cache
import time
import csv

import cv2
import numpy as np

from anomalib.models import Patchcore
from anomalib.engine import Engine
from anomalib.data import PredictDataset

from identify_category import identify_category


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "Input_images"
RESULTS = ROOT / "results"

OUTPUT = RESULTS / "multi_output"

GOOD = OUTPUT / "good"
DEFECTIVE = OUTPUT / "defective"
REVIEW = OUTPUT / "review"

HEATMAPS = OUTPUT / "heatmaps"
MASKS = OUTPUT / "masks"
OVERLAYS = OUTPUT / "overlays"

for folder in [
    GOOD, DEFECTIVE, REVIEW,
    HEATMAPS, MASKS, OVERLAYS
]:
    folder.mkdir(parents=True, exist_ok=True)


# ==========================================
# CONFIGURATION
# ==========================================

CATEGORIES = [
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
    "custom_bottle"
]

CONFIDENCE_THRESHOLD = 0.50

PIXEL_THRESHOLDS = {
    "screw": 0.40,
    "custom_bottle": 0.49
}

SCREW_ACCEPT_THRESHOLD = 0.50
SCREW_REJECT_THRESHOLD = 0.52

CUSTOM_BOTTLE_THRESHOLD = 0.55


# ==========================================
# FIND CATEGORY CHECKPOINT
# ==========================================

def find_checkpoint(category):

    if category not in CATEGORIES:
        return None

    if category == "custom_bottle":

        checkpoint = (
            ROOT
            / "results"
            / "custom_bottle"
            / "Patchcore"
            / "custom_bottle"
            / "v0"
            / "weights"
            / "lightning"
            / "model.ckpt"
        )

        if checkpoint.exists():
            return checkpoint

        return None

    checkpoints = list(
        (RESULTS / category).rglob("model.ckpt")
    )

    if not checkpoints:
        return None

    latest = [
        path for path in checkpoints
        if "latest" in path.parts
    ]

    return max(
        latest or checkpoints,
        key=lambda path: path.stat().st_mtime
    )


# ==========================================
# LOAD PATCHCORE MODEL
# ==========================================

@lru_cache(maxsize=1)
def load_patchcore(category):

    checkpoint = find_checkpoint(category)

    if checkpoint is None:
        raise FileNotFoundError(
            f"No trained model for {category}"
        )

    print(
        "\nLoading PatchCore model:",
        category.upper()
    )

    model = Patchcore.load_from_checkpoint(
        str(checkpoint),
        map_location="cpu",
        weights_only=False
    )

    model.eval()

    engine = Engine(
        accelerator="cpu",
        devices=1,
        default_root_dir=(
            OUTPUT / "runtime" / category
        )
    )

    return model, engine


# ==========================================
# CONVERT TENSOR TO NUMPY
# ==========================================

def to_numpy(value):

    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()

    return np.asarray(value)


# ==========================================
# SAVE IMAGE SAFELY
# ==========================================

def save_image(path, image):

    if not cv2.imwrite(str(path), image):
        raise RuntimeError(
            f"Unable to save image: {path}"
        )


# ==========================================
# REMOVE OLD CLASSIFICATIONS
# ==========================================

def clear_old_results(image_path):

    for folder in [GOOD, DEFECTIVE, REVIEW]:

        old_file = folder / image_path.name

        old_file.unlink(missing_ok=True)


# ==========================================
# HOLD PRODUCT FOR REVIEW
# ==========================================

def hold_product(
    image_path,
    image,
    category,
    confidence,
    reason,
    start,
    category_mode="Automatic"
):

    clear_old_results(image_path)

    save_image(
        REVIEW / image_path.name,
        image
    )

    result = {
        "image": image_path.name,
        "category": category,
        "category_mode": category_mode,
        "confidence": confidence,
        "result": "REVIEW REQUIRED",
        "score": None,
        "defect_area": None,
        "location": None,
        "time": time.perf_counter() - start,
        "inference_time": None,
        "decision": "HOLD",
        "reason": reason
    }

    print("\nResult: REVIEW REQUIRED")
    print("Reason:", reason)
    print("Decision: HOLD")

    return result


# ==========================================
# MAIN INSPECTION FUNCTION
# ==========================================

def inspect_product(
    image_path,
    show_window=False,
    forced_category=None
):

    image_path = Path(image_path)

    start = time.perf_counter()

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"Cannot read {image_path}"
        )

    height, width = image.shape[:2]

    print("\n" + "=" * 65)
    print("Analyzing:", image_path.name)

    # ======================================
    # CATEGORY IDENTIFICATION
    # ======================================

    if forced_category is not None:

        category = str(
            forced_category
        ).strip().lower()

        if category not in CATEGORIES:
            raise ValueError(
                f"Invalid category: {category}"
            )

        confidence = None
        category_mode = "Manual"

        print("Category Mode: MANUAL")
        print("Category:", category.upper())
        print("Category Confidence: N/A")

    else:

        category, confidence = identify_category(
            image_path
        )

        category = str(category).lower()
        confidence = float(confidence)

        category_mode = "Automatic"

        print("Category Mode: AUTOMATIC")
        print("Category:", category.upper())

        print(
            f"Category Confidence: "
            f"{confidence * 100:.2f}%"
        )

    # ======================================
    # LOW CONFIDENCE HANDLING
    # ======================================

    if confidence is not None and (
        not np.isfinite(confidence)
        or confidence < CONFIDENCE_THRESHOLD
    ):

        return hold_product(
            image_path,
            image,
            category,
            confidence,
            "Low category confidence",
            start,
            category_mode
        )

    # ======================================
    # CHECK MODEL AVAILABILITY
    # ======================================

    if find_checkpoint(category) is None:

        return hold_product(
            image_path,
            image,
            category,
            confidence,
            "Category model not trained",
            start,
            category_mode
        )

    # ======================================
    # PATCHCORE INFERENCE
    # ======================================

    model, engine = load_patchcore(category)

    dataset = PredictDataset(
        path=image_path
    )

    inference_start = time.perf_counter()

    predictions = engine.predict(
        model=model,
        dataset=dataset,
        return_predictions=True
    )

    inference_time = (
        time.perf_counter() - inference_start
    )

    if not predictions:
        raise RuntimeError(
            "No prediction returned"
        )

    prediction = predictions[0]

    score = float(
        to_numpy(
            prediction.pred_score
        ).reshape(-1)[0]
    )

    label = int(
        to_numpy(
            prediction.pred_label
        ).reshape(-1)[0]
    )

    anomaly_map = to_numpy(
        prediction.anomaly_map
    ).squeeze().astype(np.float32)

    if not np.isfinite(score):
        raise ValueError(
            "Invalid anomaly score"
        )

    if (
        anomaly_map.ndim != 2
        or not np.isfinite(anomaly_map).all()
    ):
        raise ValueError(
            "Invalid anomaly map"
        )

    # ======================================
    # DEFECT LOCALIZATION
    # ======================================

    if category in PIXEL_THRESHOLDS:

        pixel_threshold = PIXEL_THRESHOLDS[
            category
        ]

        small_mask = (
            anomaly_map > pixel_threshold
        ).astype(np.uint8)

        localization_method = (
            f"Experimental threshold "
            f"{pixel_threshold}"
        )

    else:

        small_mask = (
            to_numpy(
                prediction.pred_mask
            ).squeeze() > 0
        ).astype(np.uint8)

        localization_method = (
            "Checkpoint pixel threshold"
        )

    if small_mask.ndim != 2:
        raise ValueError(
            "Invalid predicted mask"
        )

    mask = cv2.resize(
        small_mask,
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    mask = mask * 255

    defect_area = (
        np.count_nonzero(mask)
        / mask.size
    ) * 100

    # ======================================
    # HEATMAP GENERATION
    # ======================================

    resized_map = cv2.resize(
        anomaly_map,
        (width, height)
    )

    heatmap = cv2.applyColorMap(
        (
            np.clip(resized_map, 0, 1)
            * 255
        ).astype(np.uint8),
        cv2.COLORMAP_JET
    )

    # ======================================
    # DEFECT OVERLAY
    # ======================================

    red_layer = image.copy()

    red_layer[mask > 0] = (0, 0, 255)

    overlay = cv2.addWeighted(
        image, 0.55,
        red_layer, 0.45,
        0
    )

    contours, _ = cv2.findContours(
        mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    locations = []

    for contour in contours:

        x, y, w, h = cv2.boundingRect(
            contour
        )

        locations.append(
            (x, y, x + w - 1, y + h - 1)
        )

        cv2.rectangle(
            overlay,
            (x, y),
            (x + w - 1, y + h - 1),
            (0, 0, 255),
            2
        )

    # ======================================
    # CLASSIFICATION AND DECISION SYSTEM
    # ======================================

    reason = ""

    # CUSTOM WEBCAM BOTTLE MODEL

    if category == "custom_bottle":

        if score >= CUSTOM_BOTTLE_THRESHOLD:

            result = "DEFECTIVE"
            decision = "REJECT"
            destination = DEFECTIVE

        else:

            result = "GOOD"
            decision = "ACCEPT"
            destination = GOOD

    # SCREW MODEL

    elif category == "screw":

        if score >= SCREW_REJECT_THRESHOLD:

            result = "DEFECTIVE"
            decision = "REJECT"
            destination = DEFECTIVE

        elif score >= SCREW_ACCEPT_THRESHOLD:

            result = "REVIEW REQUIRED"
            decision = "HOLD"
            destination = REVIEW

            reason = "Borderline anomaly score"

        else:

            result = "GOOD"
            decision = "ACCEPT"
            destination = GOOD

    # OTHER MVTEC MODELS

    else:

        if label == 1:

            result = "DEFECTIVE"
            decision = "REJECT"
            destination = DEFECTIVE

        else:

            result = "GOOD"
            decision = "ACCEPT"
            destination = GOOD

    # ======================================
    # CHECK LOCALIZATION CONSISTENCY
    # ======================================

    warnings = []

    if decision == "REJECT" and defect_area == 0:

        warnings.append(
            "Defect detected but localization empty"
        )

    if decision == "ACCEPT" and defect_area > 0:

        warnings.append(
            "Classification and localization disagree"
        )

    if warnings:

        reason = "; ".join(
            ([reason] if reason else [])
            + warnings
        )

    # ======================================
    # SAVE OUTPUTS
    # ======================================

    stem = f"{category}_{image_path.stem}"

    clear_old_results(image_path)

    heatmap_path = (
        HEATMAPS / f"{stem}_heatmap.png"
    )

    mask_path = (
        MASKS / f"{stem}_mask.png"
    )

    overlay_path = (
        OVERLAYS / f"{stem}_overlay.png"
    )

    save_image(
        destination / image_path.name,
        image
    )

    save_image(heatmap_path, heatmap)

    save_image(mask_path, mask)

    save_image(overlay_path, overlay)

    total_time = time.perf_counter() - start

    # ======================================
    # PRINT RESULTS
    # ======================================

    print("\nINSPECTION RESULTS")
    print("-" * 65)

    print("Image           :", image_path.name)

    print("Category        :", category.upper())

    print("Category Mode   :", category_mode)

    if confidence is None:

        print(
            "Confidence      : "
            "N/A (Manually selected)"
        )

    else:

        print(
            f"Confidence      : "
            f"{confidence * 100:.2f}%"
        )

    print("Result          :", result)

    print(f"Anomaly Score   : {score:.4f}")

    if category == "custom_bottle":

        print(
            f"Image Threshold : "
            f"{CUSTOM_BOTTLE_THRESHOLD:.2f}"
        )

    print(f"Defect Area     : {defect_area:.2f}%")

    print(
        "Defect Location :",
        locations if locations else None
    )

    print(
        f"Inference Time  : "
        f"{inference_time:.3f} seconds"
    )

    print(
        f"Total Time      : "
        f"{total_time:.3f} seconds"
    )

    print("Decision        :", decision)

    print("Localization    :", localization_method)

    if reason:
        print("Reason          :", reason)

    # ======================================
    # DISPLAY OUTPUT
    # ======================================

    if show_window:

        panels = [
            image,
            heatmap,
            cv2.cvtColor(
                mask,
                cv2.COLOR_GRAY2BGR
            ),
            overlay
        ]

        titles = [
            "Original",
            "Heatmap",
            "Defect Mask",
            "Localization"
        ]

        resized = []

        for panel, title in zip(
            panels, titles
        ):

            panel = cv2.resize(
                panel,
                (350, 350)
            )

            panel = cv2.copyMakeBorder(
                panel,
                35, 0, 0, 0,
                cv2.BORDER_CONSTANT,
                value=(25, 25, 25)
            )

            cv2.putText(
                panel,
                title,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            resized.append(panel)

        display = np.vstack([
            np.hstack(resized[:2]),
            np.hstack(resized[2:])
        ])

        cv2.imshow(
            f"{category.upper()} - {result}",
            display
        )

        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # ======================================
    # RETURN RESULTS
    # ======================================

    return {
        "image": image_path.name,
        "category": category,
        "category_mode": category_mode,
        "confidence": confidence,
        "result": result,
        "score": score,
        "defect_area": defect_area,
        "location": locations,
        "time": total_time,
        "inference_time": inference_time,
        "decision": decision,
        "reason": reason,
        "heatmap": str(heatmap_path),
        "mask": str(mask_path),
        "overlay": str(overlay_path),
        "localization_method": localization_method
    }


# ==========================================
# SAVE CSV REPORT
# ==========================================

def save_report(records):

    if not records:
        return

    fields = [
        "image",
        "category",
        "category_mode",
        "confidence",
        "result",
        "score",
        "defect_area",
        "location",
        "time",
        "inference_time",
        "decision",
        "reason",
        "localization_method"
    ]

    report = OUTPUT / "inspection_report.csv"

    with open(
        report,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(records)

    print("\nReport saved:", report)


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print("=" * 65)

    print(
        "MULTI-CATEGORY AI VISUAL DEFECT DETECTION"
    )

    print("=" * 65)

    if not INPUT.exists():

        print("Input_images folder not found.")
        return

    images = sorted([
        p for p in INPUT.iterdir()
        if p.is_file()
        and p.suffix.lower() in [
            ".png", ".jpg", ".jpeg", ".bmp"
        ]
    ])

    if not images:

        print("No input images found.")
        return

    print("\nAvailable images:")

    for image in images:
        print("-", image.name)

    print("\n1. Inspect single image")
    print("2. Inspect all images")

    choice = input(
        "\nEnter choice: "
    ).strip()

    if choice == "1":

        name = input(
            "Enter image name: "
        ).strip()

        images = [
            p for p in images
            if p.name == name
        ]

        if not images:

            print("Image not found.")
            return

    elif choice != "2":

        print("Invalid choice.")
        return

    # ======================================
    # CATEGORY SELECTION
    # ======================================

    print("\nCATEGORY SELECTION")

    print("1. Automatic category recognition")
    print("2. Manual category selection")

    category_choice = input(
        "Enter category mode: "
    ).strip()

    forced_category = None

    if category_choice == "2":

        print("\nAvailable trained models:")

        for category in CATEGORIES:

            if find_checkpoint(category):
                print("-", category)

        forced_category = input(
            "Enter product category: "
        ).strip().lower()

        if find_checkpoint(forced_category) is None:

            print("Invalid or untrained category.")
            return

    elif category_choice != "1":

        print("Invalid category mode.")
        return

    # ======================================
    # PROCESS IMAGES
    # ======================================

    records = []

    for image_path in images:

        try:

            record = inspect_product(
                image_path,
                show_window=(choice == "1"),
                forced_category=forced_category
            )

            records.append(record)

        except Exception as error:

            print("Inspection failed:", error)

            records.append({
                "image": image_path.name,
                "result": "FAILED",
                "decision": "HOLD",
                "reason": str(error)
            })

    save_report(records)

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 65)
    print("FINAL INSPECTION SUMMARY")
    print("=" * 65)

    print("Total:", len(records))

    for status in [
        "GOOD",
        "DEFECTIVE",
        "REVIEW REQUIRED",
        "FAILED"
    ]:

        count = sum(
            r["result"] == status
            for r in records
        )

        print(f"{status}: {count}")

    print("\nResults saved in:", OUTPUT)

    print("INSPECTION COMPLETED")


if __name__ == "__main__":

    main()
