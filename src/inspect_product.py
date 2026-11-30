from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "Input_Images"

OUTPUT = ROOT / "results" / "inspection"

GOOD = OUTPUT / "good"

BAD = OUTPUT / "bad"

HEATMAPS = OUTPUT / "heatmaps"


GOOD.mkdir(
    parents=True,
    exist_ok=True
)

BAD.mkdir(
    parents=True,
    exist_ok=True
)

HEATMAPS.mkdir(
    parents=True,
    exist_ok=True
)


print("=" * 60)
print("VISUAL DEFECT DETECTION SYSTEM")
print("=" * 60)

print()
print("INPUT :", INPUT)
print("GOOD  :", GOOD)
print("BAD   :", BAD)
print("MAPS  :", HEATMAPS)

print()
print("Inspection system ready.")

print("=" * 60)