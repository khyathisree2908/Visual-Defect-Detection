import cv2
import numpy as np


def normalize_anomaly_map(anomaly_map):

    anomaly_map = np.asarray(anomaly_map)

    anomaly_map = cv2.normalize(
        anomaly_map,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return anomaly_map.astype(np.uint8)


def create_heatmap(anomaly_map):

    normalized = normalize_anomaly_map(anomaly_map)

    heatmap = cv2.applyColorMap(
        normalized,
        cv2.COLORMAP_JET
    )

    return heatmap


def calculate_defect_area(anomaly_map, threshold):

    anomaly_map = np.asarray(anomaly_map)

    mask = anomaly_map > threshold

    defect_pixels = np.sum(mask)

    total_pixels = mask.size

    if total_pixels == 0:
        return 0.0

    percentage = (
        defect_pixels /
        total_pixels
    ) * 100

    return float(percentage)


def get_defect_location(anomaly_map, threshold):

    anomaly_map = np.asarray(anomaly_map)

    mask = (
        anomaly_map > threshold
    ).astype(np.uint8)

    ys, xs = np.where(mask > 0)

    if len(xs) == 0:
        return None

    return {
        "x_min": int(xs.min()),
        "y_min": int(ys.min()),
        "x_max": int(xs.max()),
        "y_max": int(ys.max())
    }