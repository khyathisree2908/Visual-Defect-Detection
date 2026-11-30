from pathlib import Path
import gc
import torch

from anomalib.data import MVTecAD
from anomalib.models import Patchcore
from anomalib.engine import Engine

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "Dataset" / "MVTECH"
RESULTS = ROOT / "results"

CATEGORIES = [
    "bottle", "cable", "capsule",
    "carpet", "grid", "hazelnut",
    "leather", "metal_nut", "pill",
    "screw", "tile", "toothbrush",
    "transistor", "wood", "zipper"
]

# Start with fewer categories to save time.
# Change to CATEGORIES to train all 15.

SELECTED = [
    "capsule",
    "metal_nut",
    "leather"
]

completed = []
failed = []

for category in SELECTED:

    print("\n" + "=" * 60)
    print("CATEGORY:", category.upper())
    print("=" * 60)

    output = RESULTS / category

    checkpoints = list(
        output.rglob("model.ckpt")
    )

    if checkpoints:
        print("Existing checkpoint found. Skipping.")
        completed.append(category)
        continue

    if not (DATASET / category / "train" / "good").exists():
        print("Dataset missing:", category)
        failed.append(category)
        continue

    try:

        datamodule = MVTecAD(
            root=DATASET,
            category=category,
            train_batch_size=8,
            eval_batch_size=8,
            num_workers=0
        )

        model = Patchcore(
            backbone="wide_resnet50_2",
            layers=["layer2", "layer3"],
            pre_trained=True,
            coreset_sampling_ratio=0.1,
            num_neighbors=9
        )

        engine = Engine(
            accelerator="cpu",
            devices=1,
            max_epochs=1,
            default_root_dir=output
        )

        engine.fit(
            model=model,
            datamodule=datamodule
        )

        checkpoints = list(
            output.rglob("model.ckpt")
        )

        if checkpoints:
            completed.append(category)
            print("TRAINING COMPLETED:", category)
        else:
            failed.append(category)
            print("Checkpoint not found.")

        del model, engine, datamodule

    except Exception as error:

        failed.append(category)
        print("ERROR:", error)

    finally:

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

print("\n" + "=" * 60)
print("TRAINING SUMMARY")
print("=" * 60)

print("Completed:", completed)
print("Failed:", failed)