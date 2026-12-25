"""Train the final Random Forest on rooms 0 and 1 and save it.

python scripts/train.py --output models/retrained.joblib
"""

import argparse
from pathlib import Path

from duck_collector import MODEL_PATH
from duck_collector.dataset import load_dataset
from duck_collector.models import save_model, train_final_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=MODEL_PATH.with_name("retrained.joblib"))
    args = parser.parse_args()

    save_model(train_final_model(load_dataset()), args.output)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
