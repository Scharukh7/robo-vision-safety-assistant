import argparse

import cv2
import matplotlib.pyplot as plt

from perception import load_image, compute_safety_grid
from decision import decide_action_from_grid
from decision_ml import MLPolicy


def show_image(img, title="Image"):
    plt.figure(figsize=(6, 4))
    plt.title(title)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(img_rgb)
    plt.axis("off")
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(
        description="RoboVision Safety Assistant – compare rule-based vs ML policy."
    )
    parser.add_argument(
        "--image",
        type=str,
        default="test_scene.jpg",
        help="Path to input image (default: test_scene.jpg)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    img_path = args.image

    print("RoboVision Safety Assistant")
    print(f"Loading image: {img_path}")

    img = load_image(img_path)
    safety_grid = compute_safety_grid(img, grid_rows=3, grid_cols=3)

    print("\nSafety grid (top row = top of image):")
    for row in safety_grid:
        print(row)

    # Rule-based decision
    rule_action = decide_action_from_grid(safety_grid)

    # ML decision
    ml_policy = MLPolicy(model_path="policy_model.pkl")
    ml_action = ml_policy.predict_action(safety_grid)

    print(f"\nRule-based action: {rule_action}")
    print(f"ML-based action:    {ml_action}")

    show_image(img, title=f"Scene\nRule: {rule_action} | ML: {ml_action}")


if __name__ == "__main__":
    main()

