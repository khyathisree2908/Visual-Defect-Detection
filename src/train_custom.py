
from pathlib import Path
import time

import torch

from anomalib.data import Folder
from anomalib.models import Patchcore
from anomalib.engine import Engine
from anomalib.data.utils import TestSplitMode, ValSplitMode


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "Dataset" / "CustomWebcam" / "bottle"

OUTPUT = ROOT / "results" / "custom_bottle"

OUTPUT.mkdir(parents=True, exist_ok=True)

TRAIN_GOOD = DATASET / "train" / "good"

TEST_GOOD = DATASET / "test" / "good"

TEST_DEFECTIVE = DATASET / "test" / "defective"


# ==========================================
# VERIFY DATASET
# ==========================================

print("=" * 65)
print("CUSTOM WEBCAM PATCHCORE TRAINING")
print("=" * 65)

for folder in [
    TRAIN_GOOD,
    TEST_GOOD,
    TEST_DEFECTIVE
]:

    if not folder.exists():

        raise FileNotFoundError(
            f"Dataset folder missing: {folder}"
        )

train_count = len(
    list(TRAIN_GOOD.glob("*.png"))
)

good_count = len(
    list(TEST_GOOD.glob("*.png"))
)

defective_count = len(
    list(TEST_DEFECTIVE.glob("*.png"))
)

print("\nDataset information")

print("Normal training images:", train_count)

print("Normal testing images:", good_count)

print("Defective testing images:", defective_count)

print(
    "Total images:",
    train_count + good_count + defective_count
)

if train_count < 50:

    raise ValueError(
        "At least 50 normal training images are required."
    )

if good_count < 20 or defective_count < 20:

    raise ValueError(
        "Complete the normal and defective testing sets."
    )


# ==========================================
# DEVICE CONFIGURATION
# ==========================================

device = (
    "gpu"
    if torch.cuda.is_available()
    else "cpu"
)

print("\nTraining device:", device.upper())


# ==========================================
# CUSTOM DATA MODULE
# ==========================================

datamodule = Folder(

    name="custom_bottle",

    root=DATASET,

    normal_dir="train/good",

    normal_test_dir="test/good",

    abnormal_dir="test/defective",

    train_batch_size=4,

    eval_batch_size=4,

    num_workers=0,

    test_split_mode=TestSplitMode.FROM_DIR,

    val_split_mode=ValSplitMode.FROM_TEST,

    val_split_ratio=0.5

)


# ==========================================
# PATCHCORE MODEL
# ==========================================

model = Patchcore(

    backbone="wide_resnet50_2",

    layers=[
        "layer2",
        "layer3"
    ],

    pre_trained=True,

    coreset_sampling_ratio=0.1,

    num_neighbors=9

)


# ==========================================
# TRAINING ENGINE
# ==========================================

engine = Engine(

    accelerator=device,

    devices=1,

    max_epochs=1,

    default_root_dir=OUTPUT

)


# ==========================================
# TRAIN CUSTOM MODEL
# ==========================================

def main():

    print("\nStarting custom PatchCore training...")

    start = time.perf_counter()

    engine.fit(

        model=model,

        datamodule=datamodule

    )

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 65)

    print("CUSTOM PATCHCORE TRAINING COMPLETED")

    print("=" * 65)

    print(
        "Training time:",
        round(elapsed, 2),
        "seconds"
    )

    # Find saved checkpoints

    checkpoints = list(
        OUTPUT.rglob("model.ckpt")
    )

    if checkpoints:

        latest = max(
            checkpoints,
            key=lambda p: p.stat().st_mtime
        )

        print("\nModel checkpoint saved:")

        print(latest)

        print(
            "Model size:",
            round(
                latest.stat().st_size / (1024 * 1024),
                2
            ),
            "MB"
        )

    else:

        print(
            "\nWarning: model.ckpt was not found."
        )

    print("\nExisting MVTec models are unchanged.")

    print("Results directory:", OUTPUT)


if __name__ == "__main__":

    main()
