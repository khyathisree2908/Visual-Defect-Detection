
from pathlib import Path

import torch

from anomalib.data import MVTecAD
from anomalib.models import Patchcore
from anomalib.engine import Engine

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "Dataset" / "MVTECH"
RESULTS = ROOT / "results"

CATEGORY = "screw"

RESULTS.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("PATCHCORE MODEL TRAINING")
print("=" * 65)

print("Category:", CATEGORY)
print("Dataset:", DATASET)

if not (DATASET / CATEGORY / "train" / "good").exists():
    raise FileNotFoundError("Training dataset not found.")

accelerator = "gpu" if torch.cuda.is_available() else "cpu"

print("Device:", accelerator)

# Dataset configuration

datamodule = MVTecAD(
    root=DATASET,
    category=CATEGORY,
    train_batch_size=4,
    eval_batch_size=4,
    num_workers=0
)

# PatchCore model

model = Patchcore(
    backbone="wide_resnet50_2",
    layers=["layer2", "layer3"],
    pre_trained=True,
    coreset_sampling_ratio=0.1,
    num_neighbors=9
)

# Training engine

engine = Engine(
    default_root_dir=RESULTS,
    accelerator=accelerator,
    devices=1,
    max_epochs=1
)

if __name__ == "__main__":

    print("\nTraining started...")

    engine.fit(
        model=model,
        datamodule=datamodule
    )

    print("\nTraining completed.")

    print(
        "Checkpoint:",
        engine.trainer.checkpoint_callback.best_model_path
    )
