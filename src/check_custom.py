
from pathlib import Path

import torch

from anomalib.models import Patchcore
from anomalib.engine import Engine
from anomalib.data import PredictDataset

ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT = (
    ROOT / "results" / "custom_bottle"
    / "Patchcore" / "custom_bottle"
    / "v0" / "weights" / "lightning"
    / "model.ckpt"
)

DATASET = (
    ROOT / "Dataset" / "CustomWebcam" / "bottle"
)

print("=" * 60)
print("CUSTOM PATCHCORE MODEL DIAGNOSTICS")
print("=" * 60)

model = Patchcore.load_from_checkpoint(
    str(CHECKPOINT),
    map_location="cpu",
    weights_only=False
)

model.eval()

print("\nMODEL THRESHOLDS AND NORMALIZATION")

for name, value in model.state_dict().items():

    if any(word in name.lower() for word in [
        "threshold",
        "image_min",
        "image_max",
        "pixel_min",
        "pixel_max"
    ]):

        print(name, ":", value)

engine = Engine(
    accelerator="cpu",
    devices=1,
    default_root_dir=ROOT / "results" / "custom_diagnostics"
)

good_images = sorted(
    (DATASET / "test" / "good").glob("*.png")
)[:3]

bad_images = sorted(
    (DATASET / "test" / "defective").glob("*.png")
)[:3]

images = (
    [("GOOD", p) for p in good_images]
    + [("DEFECTIVE", p) for p in bad_images]
)

for expected, image_path in images:

    dataset = PredictDataset(path=image_path)

    predictions = engine.predict(
        model=model,
        dataset=dataset,
        return_predictions=True
    )

    prediction = predictions[0]

    score = float(
        prediction.pred_score.reshape(-1)[0]
    )

    label = int(
        prediction.pred_label.reshape(-1)[0]
    )

    anomaly_map = prediction.anomaly_map

    print("\n" + "-" * 60)
    print("Image:", image_path)
    print("Expected:", expected)
    print("Predicted:", "DEFECTIVE" if label else "GOOD")
    print("Anomaly score:", score)

    print("Map minimum:", anomaly_map.min().item())
    print("Map maximum:", anomaly_map.max().item())
    print("Map mean:", anomaly_map.mean().item())

    print("\nRAW MODEL OUTPUT")

    image = prediction.image

    if image.ndim == 3:
        image = image.unsqueeze(0)

    with torch.inference_mode():
        raw = model.model(image)

    print("Raw anomaly score:", raw.pred_score)
    print("Raw map minimum:", raw.anomaly_map.min().item())
    print("Raw map maximum:", raw.anomaly_map.max().item())

print("\nDIAGNOSTICS COMPLETED")
