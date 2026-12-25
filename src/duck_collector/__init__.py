"""Imitation learning of a duck-collecting robot from camera images."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "duck_forest.joblib"
RESULTS_DIR = ROOT / "results"
MEDIA_DIR = ROOT / "media"

ACTION_NAMES = ("turn_left", "turn_right", "move_forward")  # index = action id
ROOMS = (0, 1, 2, 3)
TRAINING_ROOMS = (0, 1)
