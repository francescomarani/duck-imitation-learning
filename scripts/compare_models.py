"""Compare Random Forest, SVM and CNN on drives they were not trained on.

python scripts/compare_models.py            # all three, needs TensorFlow
python scripts/compare_models.py --no-cnn   # the two models on the eight features
"""

import argparse
import csv

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from duck_collector import RESULTS_DIR, TRAINING_ROOMS
from duck_collector.dataset import load_episodes
from duck_collector.features import extract_all
from duck_collector.models import make_baseline_forest, make_svm, split_drives


def predict_all(episodes, with_cnn: bool) -> tuple[np.ndarray, dict]:
    """Recorded actions of the test drives and what each model predicts for them."""
    train, validation, (test_images, truth) = split_drives(episodes)
    features, test_features = extract_all(train[0]), extract_all(test_images)
    predictions = {
        "Random Forest": make_baseline_forest().fit(features, train[1]).predict(test_features),
        "SVM": make_svm().fit(features, train[1]).predict(test_features),
    }
    if with_cnn:
        from duck_collector.cnn import train_and_predict

        predictions["CNN"] = train_and_predict(train, validation, test_images)
    return truth, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-cnn", action="store_true")
    args = parser.parse_args()

    episodes = [e for e in load_episodes() if e.room in TRAINING_ROOMS]
    truth, predictions = predict_all(episodes, not args.no_cnn)
    rows = [
        {
            "model": name,
            "test_images": len(truth),
            "accuracy": round(accuracy_score(truth, guess), 3),
            "macro_f1": round(f1_score(truth, guess, average="macro", zero_division=0), 3),
        }
        for name, guess in predictions.items()
    ]
    for row in rows:
        print(row)

    if not args.no_cnn:  # keep the committed table complete
        RESULTS_DIR.mkdir(exist_ok=True)
        with open(RESULTS_DIR / "model_comparison.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
