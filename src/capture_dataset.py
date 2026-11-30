
from pathlib import Path
import cv2

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "Dataset" / "CustomWebcam" / "bottle"

TRAIN_GOOD = DATASET / "train" / "good"

TEST_GOOD = DATASET / "test" / "good"

TEST_DEFECTIVE = DATASET / "test" / "defective"

for folder in [
    TRAIN_GOOD,
    TEST_GOOD,
    TEST_DEFECTIVE
]:
    folder.mkdir(parents=True, exist_ok=True)

ROI_SIZE = 400

print("=" * 60)
print("CUSTOM WEBCAM DATASET CAPTURE")
print("=" * 60)

print("\n1. Capture normal training images")
print("2. Capture normal testing images")
print("3. Capture defective testing images")

choice = input("\nEnter choice: ").strip()

if choice == "1":

    SAVE_FOLDER = TRAIN_GOOD
    TARGET = 50

elif choice == "2":

    SAVE_FOLDER = TEST_GOOD
    TARGET = 20

elif choice == "3":

    SAVE_FOLDER = TEST_DEFECTIVE
    TARGET = 20

else:

    raise ValueError("Invalid choice")


# ==========================================
# CAMERA INITIALIZATION
# ==========================================

camera = cv2.VideoCapture(
    0,
    cv2.CAP_DSHOW
)

if not camera.isOpened():

    camera.release()

    raise RuntimeError("Unable to open webcam")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

count = len(list(SAVE_FOLDER.glob("*.png")))

print("\nSPACE : Capture image")
print("Q     : Exit")
print("Target images:", TARGET)
print("Already captured:", count)


# ==========================================
# CAPTURE DATASET
# ==========================================

try:

    while count < TARGET:

        success, frame = camera.read()

        if not success:

            print("Unable to read camera")
            break

        height, width = frame.shape[:2]

        size = min(ROI_SIZE, height, width)

        x = (width - size) // 2
        y = (height - size) // 2

        roi = frame[
            y:y + size,
            x:x + size
        ].copy()

        display = frame.copy()

        cv2.rectangle(
            display,
            (x, y),
            (x + size - 1, y + size - 1),
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            f"Captured: {count}/{TARGET}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            "SPACE: Capture | Q: Exit",
            (10, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        cv2.imshow(
            "Dataset Capture",
            display
        )

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q")):

            break

        if key == 32:

            index = count

            filename = (
                SAVE_FOLDER
                / f"image_{index:04d}.png"
            )

            while filename.exists():

                index += 1

                filename = (
                    SAVE_FOLDER
                    / f"image_{index:04d}.png"
                )

            saved = cv2.imwrite(
                str(filename),
                roi
            )

            if saved:

                count += 1

                print(
                    f"Captured {count}/{TARGET}:",
                    filename.name
                )

            else:

                print("Image saving failed")

except KeyboardInterrupt:

    print("\nCapture stopped.")

finally:

    camera.release()

    cv2.destroyAllWindows()

print("\nDataset capture completed.")

print("Total images:", count)

print("Saved in:", SAVE_FOLDER)
