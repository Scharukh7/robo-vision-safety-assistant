import cv2
import numpy as np


def load_image(path: str):
    """
    Loads an image from disk using OpenCV.
    Returns a BGR image (height x width x 3).
    """
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at {path}")
    return img


def compute_safety_grid(
    img,
    grid_rows: int = 3,
    grid_cols: int = 3,
):
    """
    Very simple heuristic "safety" estimator.

    - Convert to grayscale
    - Split into grid_rows x grid_cols patches
    - Compute mean brightness per patch
    - Dark patches = probably objects / obstacles
    - Bright patches = more likely free space

    Returns: list of lists of labels: "safe" | "risky" | "blocked"
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_norm = gray / 255.0  # values in [0, 1]

    h, w = gray_norm.shape
    cell_h = h // grid_rows
    cell_w = w // grid_cols

    safety_grid: list[list[str]] = []

    for r in range(grid_rows):
        row_labels: list[str] = []
        for c in range(grid_cols):
            y0 = r * cell_h
            y1 = (r + 1) * cell_h
            x0 = c * cell_w
            x1 = (c + 1) * cell_w

            patch = gray_norm[y0:y1, x0:x1]
            mean_val = float(patch.mean())

            # Heuristic thresholds – you can tune later
            if mean_val < 0.25:
                label = "blocked"  # very dark
            elif mean_val < 0.5:
                label = "risky"    # medium dark
            else:
                label = "safe"     # bright area
            row_labels.append(label)

        safety_grid.append(row_labels)

    return safety_grid
