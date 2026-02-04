import random
from typing import List, Tuple

import numpy as np

from decision import decide_action_from_grid, SafetyGrid


ACTIONS = ["MOVE_FORWARD", "ROTATE_LEFT", "ROTATE_RIGHT", "STOP"]
SAFETY_LABELS = ["safe", "risky", "blocked"]


def random_safety_grid() -> SafetyGrid:
    """
    Generate a random 3x3 safety grid.
    Each cell is in {"safe", "risky", "blocked"}.
    """
    grid: SafetyGrid = []
    for _ in range(3):
        row = [random.choice(SAFETY_LABELS) for _ in range(3)]
        grid.append(row)
    return grid


def grid_to_feature_vector(grid: SafetyGrid) -> np.ndarray:
    """
    Convert 3x3 grid of strings to a numeric feature vector of length 9.
    We'll encode:
        safe -> 0
        risky -> 1
        blocked -> 2
    """
    mapping = {"safe": 0, "risky": 1, "blocked": 2}
    flat: List[int] = []
    for row in grid:
        for cell in row:
            flat.append(mapping[cell])
    return np.array(flat, dtype=np.float32)


def action_to_label(action: str) -> int:
    """
    Map an action string to an integer label.
    """
    return ACTIONS.index(action)


def generate_dataset(num_samples: int = 5000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a dataset of random safety grids and corresponding actions
    using the existing rule-based policy.
    Returns:
        X: (num_samples, 9) array of grid features
        y: (num_samples,) array of action labels
    """
    X_list = []
    y_list = []

    for _ in range(num_samples):
        grid = random_safety_grid()
        action = decide_action_from_grid(grid)

        if action == "UNKNOWN_GRID_SHAPE":
            continue

        X_list.append(grid_to_feature_vector(grid))
        y_list.append(action_to_label(action))

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int64)
    return X, y


def main():
    print("Generating imitation-learning dataset from rule-based policy...")
    X, y = generate_dataset(num_samples=5000)

    print("Dataset shapes:")
    print("X:", X.shape)  # (N, 9)
    print("y:", y.shape)  # (N,)

    unique, counts = np.unique(y, return_counts=True)
    print("\nAction distribution:")
    for label, count in zip(unique, counts):
        action_name = ACTIONS[label]
        print(f"{action_name}: {count}")

    # Save to disk
    np.savez("safety_policy_dataset.npz", X=X, y=y)
    print('\nSaved dataset to "safety_policy_dataset.npz"')


if __name__ == "__main__":
    main()
