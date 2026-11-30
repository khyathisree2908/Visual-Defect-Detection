
from pathlib import Path

import cv2
import numpy as np
import torch

from anomalib.models import Patchcore
from anomalib.engine import Engine
from anomalib.data import PredictDataset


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

OUTPUT = ROOT / "results" / "threshold_analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)


def to_numpy(value):

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()

    return np.asarray(value)


def inspect_thresholds(model):

    print("\nMODEL THRESHOLD INFORMATION")
    print("=" * 60)

    post_processor = getattr(
        model, "post_processor", None
    )

    if post_processor is None:
        print("Post processor not found.")
        return

    for name, value in post_processor.state_dict().items():

        if value.numel() == 1:

            print(
                name,
                ":",
                value.detach().cpu().item()
            )


def analyze_image(image_name, model, engine):

    image_path = INPUT / image_name

    if not image_path.exists():
        print("Image not found:", image_path)
        return

    image = cv2.imread(str(image_path))

    if image is None:
        print("Unable to read image.")
        return

    dataset = PredictDataset(
        path=image_path
    )

    predictions = engine.predict(
        model=model,
        dataset=dataset,
        return_predictions=True
    )

    if not predictions:
        print("Prediction failed.")
        return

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
    ).squeeze()

    print("\n" + "=" * 60)
    print("IMAGE:", image_name)
    print("=" * 60)

    print(
        "Classification:",
        "DEFECTIVE" if label == 1 else "GOOD"
    )

    print("Anomaly Score:", score)

    print("Anomaly Map Shape:", anomaly_map.shape)

    print("Minimum Value:", np.min(anomaly_map))
    print("Maximum Value:", np.max(anomaly_map))
    print("Mean Value:", np.mean(anomaly_map))
    print("Standard Deviation:", np.std(anomaly_map))

    print(
        "95th Percentile:",
        np.percentile(anomaly_map, 95)
    )

    print(
        "99th Percentile:",
        np.percentile(anomaly_map, 99)
    )

    if prediction.pred_mask is not None:

        mask = to_numpy(
            prediction.pred_mask
        ).squeeze()

        print("Mask Values:", np.unique(mask))

        print(
            "Defective Pixels:",
            np.count_nonzero(mask)
        )

        print(
            "Predicted Defect Area:",
            np.count_nonzero(mask)
            / mask.size * 100,
            "%"
        )

    else:
        print("Predicted mask unavailable.")

    print("\nTHRESHOLD ANALYSIS")
    print("-" * 60)

    # Diagnostic only:
    # Do not use these thresholds for final decisions.

    thresholds = [
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
        0.45,
        0.50,
        0.55,
        0.60
    ]

    for threshold in thresholds:

        binary = anomaly_map > threshold

        area = (
            np.count_nonzero(binary)
            / binary.size
        ) * 100

        print(
            f"Threshold {threshold:.2f}"
            f" --> Area: {area:.4f}%"
        )

    # Save numerical anomaly map

    np.save(
        OUTPUT / f"{image_path.stem}_map.npy",
        anomaly_map
    )

    # Save visualization

    height, width = image.shape[:2]

    resized_map = cv2.resize(
        anomaly_map,
        (width, height)
    )

    normalized = cv2.normalize(
        resized_map,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    heatmap = cv2.applyColorMap(
        normalized,
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        image, 0.60,
        heatmap, 0.40,
        0
    )

    cv2.imwrite(
        str(
            OUTPUT /
            f"{image_path.stem}_heatmap.png"
        ),
        heatmap
    )

    cv2.imwrite(
        str(
            OUTPUT /
            f"{image_path.stem}_overlay.png"
        ),
        overlay
    )


def main():

    print("=" * 60)
    print("PATCHCORE LOCALIZATION DIAGNOSTICS")
    print("=" * 60)

    print("\nLoading trained model...")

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

    print("Model loaded successfully.")

    inspect_thresholds(model)

    analyze_image(
        "normal_test.png",
        model,
        engine
    )

    analyze_image(
        "defect_test.png",
        model,
        engine
    )

    print("\n" + "=" * 60)
    print("THRESHOLD ANALYSIS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
