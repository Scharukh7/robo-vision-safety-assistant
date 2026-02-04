from typing import List

import numpy as np
import joblib

from dataset import ACTIONS, SAFETY_LABELS
from decision import SafetyGrid, decide_action_from_grid


class MLPolicy:
    def __init__(self, model_path: str = "policy_model.pkl"):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.actions = bundle["actions"]

        # Mapping must match dataset encoding
        self.label_to_int = {"safe": 0, "risky": 1, "blocked": 2}

    def grid_to_feature_vector(self, grid: SafetyGrid) -> np.ndarray:
        flat = []
        for row in grid:
            for cell in row:
                flat.append(self.label_to_int[cell])
        return np.array(flat, dtype=np.float32).reshape(1, -1)

    def predict_action(self, grid: SafetyGrid) -> str:
        """
        Predicts an action string given a safety grid using the trained ML model.
        """
        X = self.grid_to_feature_vector(grid)
        pred_label = int(self.model.predict(X)[0])
        return self.actions[pred_label]


def quick_demo():
    # Just a quick sanity check
    example_grid: SafetyGrid = [
        ["safe", "safe", "risky"],
        ["safe", "safe", "risky"],
        ["risky", "safe", "risky"],
    ]

    rule_action = decide_action_from_grid(example_grid)
    ml_policy = MLPolicy()
    ml_action = ml_policy.predict_action(example_grid)

    print("Example grid:")
    for row in example_grid:
        print(row)

    print("\nRule-based action:", rule_action)
    print("ML-based action:", ml_action)


if __name__ == "__main__":
    quick_demo()
