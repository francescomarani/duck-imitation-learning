"""Drive a model in the four rooms and, if there are recorded drives, compare it with the driver.

python scripts/evaluate.py                                   # shipped model, writes results/
python scripts/evaluate.py --model models/retrained.joblib   # any other model, prints only
python scripts/evaluate.py --min-saturation 100              # retrain with another yellow, print
"""

import argparse
import csv
import random
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from duck_collector import MODEL_PATH, RESULTS_DIR, ROOMS, TRAINING_ROOMS, features
from duck_collector.dataset import load_dataset
from duck_collector.episodes import NUM_DUCKS, make_env, run_episode
from duck_collector.features import extract_all
from duck_collector.models import load_model, make_policy, train_final_model


def recorded_scores(model) -> dict[int, dict]:
    """Accuracy and macro F1 against the driver's actions, per recorded room."""
    try:
        data = load_dataset()
    except FileNotFoundError:
        return {}
    predicted = model.predict(extract_all(data.observations))
    scores = {}
    for room in sorted(set(data.rooms.tolist())):
        truth, guess = data.actions[data.rooms == room], predicted[data.rooms == room]
        scores[room] = {
            "images": len(truth),
            "accuracy": round(accuracy_score(truth, guess), 3),
            "macro_f1": round(f1_score(truth, guess, average="macro"), 3),
        }
    return scores


def ducks_collected(model, runs: int) -> dict[int, float]:
    """Share of the ducks collected while driving, per room."""
    policy = make_policy(model)
    share = {}
    for room in ROOMS:
        random.seed(0)  # the simulator draws duck size and camera height from this generator
        env = make_env(room)
        ducks = sum(run_episode(env, policy, seed).ducks for seed in range(runs))
        share[room] = round(ducks / (runs * NUM_DUCKS), 3)
    return share


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--runs", type=int, default=50, help="start positions per room")
    parser.add_argument("--min-saturation", type=int, help="retrain with this yellow threshold")
    args = parser.parse_args()

    if args.min_saturation is None:
        model = load_model(args.model)
    else:
        hue, _, value = features.YELLOW_LOW
        features.YELLOW_LOW = (hue, args.min_saturation, value)
        model = train_final_model(load_dataset())
        model.n_jobs = 1
    scores = recorded_scores(model)
    share = ducks_collected(model, args.runs)
    rows = [
        {
            "room": room,
            "used_for_training": "yes" if room in TRAINING_ROOMS else "no",
            **scores.get(room, {}),
            "ducks_collected": share[room],
        }
        for room in ROOMS
    ]
    print()
    for row in rows:
        print(row)

    shipped = args.model == MODEL_PATH and args.min_saturation is None
    if shipped and args.runs == 50 and len(scores) == len(ROOMS):
        RESULTS_DIR.mkdir(exist_ok=True)
        with open(RESULTS_DIR / "rooms.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
