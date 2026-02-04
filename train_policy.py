import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

from dataset import ACTIONS


def main():
    # 1. Load dataset
    data = np.load("safety_policy_dataset.npz")
    X = data["X"]  # shape: (N, 9)
    y = data["y"]  # shape: (N,)

    print("Loaded dataset:")
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    # 2. Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\nTrain size:", X_train.shape[0])
    print("Test size:", X_test.shape[0])

    # 3. Define model (simple, but solid)
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=42,
    )

    # 4. Train
    print("\nTraining model...")
    clf.fit(X_train, y_train)

    # 5. Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\nTest accuracy:", acc)
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=ACTIONS,
            digits=3,
        )
    )

    # 6. Save model + action mapping
    model_bundle = {
        "model": clf,
        "actions": ACTIONS,
    }

    joblib.dump(model_bundle, "policy_model.pkl")
    print('\nSaved trained policy model to "policy_model.pkl"')


if __name__ == "__main__":
    main()
