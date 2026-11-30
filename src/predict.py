
from pathlib import Path
import time
import shutil

import cv2
import numpy as np
import torch

from anomalib.models import Patchcore
from anomalib.engine import Engine
from anomalib.data import PredictDataset


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "Input_images"

CHECKPOINT = (
    ROOT
    / "results"
    / "screw"
    / "Patchcore"
    / "MVTec_screw"
    / "latest"
    / "weights"
    / "lightning"
    / "model.ckpt"
)

RESULTS = ROOT / "results" / "ai_output_v2"

GOOD_OUTPUT = RESULTS / "good"
BAD_OUTPUT = RESULTS / "defective"
HEATMAP_OUTPUT = RESULTS / "heatmaps"
MASK_OUTPUT = RESULTS / "masks"
OVERLAY_OUTPUT = RESULTS / "overlays"

EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp"
}

# Experimental localization threshold
PIXEL_THRESHOLD = 0.40

for folder in [
    GOOD_OUTPUT,
    BAD_OUTPUT,
    HEATMAP_OUTPUT,
    MASK_OUTPUT,
    OVERLAY_OUTPUT
]:
    folder.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. TENSOR CONVERSION
# ==========================================

def to_numpy(value):

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()

    return np.asarray(value)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

def load_model():

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT}"
        )

    print("\nLoading trained PatchCore model...")

    model = Patchcore.load_from_checkpoint(
        str(CHECKPOINT),
        map_location="cpu",
        weights_only=False
    )

    model.eval()

    engine = Engine(
        accelerator="cpu",
        devices=1,
        default_root_dir=RESULTS
    )

    print("Model loaded successfully.")

    return model, engine


# ==========================================
# 4. INSPECT PRODUCT
# ==========================================

def inspect_image(
        image_path,
        model,
        engine,
        show_window=True
):

    image = cv2.imread(str(image_path))

    if image is None:
        print("Unable to read:", image_path)
        return None

    height, width = image.shape[:2]

    dataset = PredictDataset(
        path=image_path
    )

    print("\nAnalyzing:", image_path.name)

    start = time.perf_counter()

    predictions = engine.predict(
        model=model,
        dataset=dataset,
        return_predictions=True
    )

    elapsed = time.perf_counter() - start

    if not predictions:
        print("Prediction failed.")
        return None

    prediction = predictions[0]

    # Actual model-generated anomaly score

    score = float(
        to_numpy(
            prediction.pred_score
        ).reshape(-1)[0]
    )

    # Actual model-generated classification

    label = int(
        to_numpy(
            prediction.pred_label
        ).reshape(-1)[0]
    )

    result = (
        "DEFECTIVE" if label == 1 else "GOOD"
    )

    # Actual model-generated anomaly map

    anomaly_map = to_numpy(
        prediction.anomaly_map
    ).squeeze().astype(np.float32)

    if anomaly_map.ndim != 2:
        raise ValueError("Unexpected anomaly map shape.")

    if not np.isfinite(anomaly_map).all():
        raise ValueError("Invalid anomaly map values.")


    # ======================================
    # 5. EXPERIMENTAL PIXEL LOCALIZATION
    # ======================================

    # Apply threshold to original anomaly map.
    # Do not use visually normalized heatmap.

    mask = (
        anomaly_map > PIXEL_THRESHOLD
    ).astype(np.uint8)

    mask = cv2.resize(
        mask,
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    binary_mask = mask * 255

    # Calculate predicted defect area

    defect_pixels = np.count_nonzero(mask)

    total_pixels = mask.size

    defect_area = (
        defect_pixels / total_pixels
    ) * 100

    # Find defect coordinates

    ys, xs = np.where(mask > 0)

    location = None

    if len(xs) > 0:

        location = (
            int(xs.min()),
            int(ys.min()),
            int(xs.max()),
            int(ys.max())
        )


    # ======================================
    # 6. HEATMAP GENERATION
    # ======================================

    resized_map = cv2.resize(
        anomaly_map,
        (width, height)
    )

    # Fixed visualization scale for normalized
    # anomaly map values between 0 and 1.

    heatmap_gray = (
        np.clip(resized_map, 0, 1) * 255
    ).astype(np.uint8)

    heatmap = cv2.applyColorMap(
        heatmap_gray,
        cv2.COLORMAP_JET
    )


    # ======================================
    # 7. DEFECT OVERLAY
    # ======================================

    overlay = image.copy()

    red_layer = np.zeros_like(image)

    red_layer[:, :] = (0, 0, 255)

    highlighted = cv2.addWeighted(
        image,
        0.60,
        red_layer,
        0.40,
        0
    )

    overlay[mask > 0] = highlighted[mask > 0]

    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:

        x, y, w, h = cv2.boundingRect(
            contour
        )

        cv2.rectangle(
            overlay,
            (x, y),
            (x + w - 1, y + h - 1),
            (0, 0, 255),
            2
        )


    # ======================================
    # 8. ACCEPT OR REJECT DECISION
    # ======================================

    if label == 1:

        decision = "REJECT"
        output_folder = BAD_OUTPUT
        color = (0, 0, 255)

    else:

        decision = "ACCEPT"
        output_folder = GOOD_OUTPUT
        color = (0, 180, 0)

    # Keep classification independent from
    # experimental pixel threshold.

    shutil.copy2(
        image_path,
        output_folder / image_path.name
    )

    # Remove stale opposite classification
    # from earlier runs with the same filename.

    opposite = (
        GOOD_OUTPUT if label == 1
        else BAD_OUTPUT
    ) / image_path.name

    if opposite.exists():
        opposite.unlink()

    cv2.putText(
        overlay,
        result,
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )


    # ======================================
    # 9. SAVE RESULTS
    # ======================================

    stem = image_path.stem

    cv2.imwrite(
        str(
            HEATMAP_OUTPUT
            / f"{stem}_heatmap.png"
        ),
        heatmap
    )

    cv2.imwrite(
        str(
            MASK_OUTPUT
            / f"{stem}_mask.png"
        ),
        binary_mask
    )

    cv2.imwrite(
        str(
            OVERLAY_OUTPUT
            / f"{stem}_overlay.png"
        ),
        overlay
    )


    # ======================================
    # 10. PRINT RESULTS
    # ======================================

    print("\n" + "=" * 65)
    print("INSPECTION RESULTS")
    print("=" * 65)

    print("Product Category : SCREW")
    print("Image Name       :", image_path.name)
    print("Result           :", result)

    print(
        f"Anomaly Score    : {score:.4f}"
    )

    print(
        f"Pixel Threshold  : {PIXEL_THRESHOLD:.2f}"
    )

    print(
        f"Defect Area      : {defect_area:.2f}%"
    )

    print(
        "Defect Location  :", location
    )

    print(
        f"Prediction Time  : {elapsed:.3f} seconds"
    )

    print(
        "Decision         :", decision
    )

    if label == 1 and defect_pixels == 0:

        print(
            "WARNING: Defect detected but "
            "localization is unavailable."
        )

    if label == 0 and defect_pixels > 0:

        print(
            "WARNING: Classification and "
            "pixel localization disagree."
        )

    print(
        "Localization     : Experimental threshold"
    )

    print(
        "\nResults saved in:", RESULTS
    )


    # ======================================
    # 11. DISPLAY OUTPUT
    # ======================================

    if show_window:

        size = (320, 320)

        original_display = cv2.resize(
            image, size
        )

        heatmap_display = cv2.resize(
            heatmap, size
        )

        mask_display = cv2.resize(
            binary_mask,
            size,
            interpolation=cv2.INTER_NEAREST
        )

        mask_display = cv2.cvtColor(
            mask_display,
            cv2.COLOR_GRAY2BGR
        )

        overlay_display = cv2.resize(
            overlay, size
        )

        panels = [
            original_display,
            heatmap_display,
            mask_display,
            overlay_display
        ]

        titles = [
            "Original",
            "Anomaly Heatmap",
            "Predicted Mask",
            "Defect Localization"
        ]

        for panel, title in zip(
                panels, titles
        ):

            cv2.rectangle(
                panel,
                (0, 0),
                (320, 30),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                panel,
                title,
                (8, 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

        combined = np.vstack([
            np.hstack([
                original_display,
                heatmap_display
            ]),
            np.hstack([
                mask_display,
                overlay_display
            ])
        ])

        cv2.imshow(
            "AI Visual Defect Detection",
            combined
        )

        print(
            "\nPress any key on the image "
            "window to close."
        )

        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return {
        "image": image_path.name,
        "result": result,
        "score": score,
        "defect_area": defect_area,
        "location": location,
        "time": elapsed,
        "decision": decision
    }


# ==========================================
# 12. MAIN PROGRAM
# ==========================================

def main():

    print("=" * 65)
    print("AI VISUAL DEFECT DETECTION SYSTEM")
    print("=" * 65)

    print("Model: PatchCore")
    print("Device: CPU")
    print("Category: Screw")

    if not INPUT.is_dir():
        print("Input folder not found:", INPUT)
        return

    images = sorted([
        file for file in INPUT.iterdir()
        if file.is_file()
        and file.suffix.lower() in EXTENSIONS
    ])

    if not images:
        print("No input images found.")
        return

    print("\nAvailable images:")

    for file in images:
        print("-", file.name)

    print("\nSELECT INSPECTION MODE")
    print("1. Inspect single image")
    print("2. Inspect all images in input folder")

    choice = input(
        "\nEnter your choice: "
    ).strip()

    if choice == "1":

        image_name = input(
            "Enter screw image name: "
        ).strip()

        image_path = INPUT / image_name

        if image_path not in images:
            print("Image not found in input folder.")
            return

        model, engine = load_model()

        inspect_image(
            image_path,
            model,
            engine,
            show_window=True
        )

    elif choice == "2":

        model, engine = load_model()

        good_count = 0
        defective_count = 0
        failed_count = 0

        for image_path in images:

            try:

                result = inspect_image(
                    image_path,
                    model,
                    engine,
                    show_window=False
                )

                if result is None:
                    failed_count += 1

                elif result["result"] == "GOOD":
                    good_count += 1

                else:
                    defective_count += 1

            except Exception as error:

                failed_count += 1

                print(
                    "Inspection failed:",
                    image_path.name,
                    error
                )

        print("\n" + "=" * 65)
        print("BATCH INSPECTION SUMMARY")
        print("=" * 65)

        print("Total Images      :", len(images))
        print("Good Products     :", good_count)
        print("Defective Products:", defective_count)
        print("Failed Inspections:", failed_count)

    else:

        print("Invalid choice.")
        return

    print("\nINSPECTION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
