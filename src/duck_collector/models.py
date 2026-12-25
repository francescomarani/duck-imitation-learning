"""The classifiers: the final Random Forest and the baselines it is compared with."""

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from duck_collector import MODEL_PATH, TRAINING_ROOMS
from duck_collector.augmentation import augment
from duck_collector.dataset import Dataset, Episode
from duck_collector.features import extract_all, extract_features

SEED = 42


def make_forest(**params) -> RandomForestClassifier:
    """Random Forest with balanced class weights."""
    return RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1, **params)


def train_final_model(data: Dataset) -> RandomForestClassifier:
    """Train on rooms 0 and 1, using each image once as recorded and once augmented."""
    keep = np.isin(data.rooms, TRAINING_ROOMS)
    images, actions = data.observations[keep], data.actions[keep]
    rng = np.random.RandomState(SEED)
    augmented = np.array([augment(image, rng) for image in images])

    forest = make_forest(n_estimators=150, max_depth=25, min_samples_split=10, min_samples_leaf=5)
    features = np.concatenate([extract_all(images), extract_all(augmented)])
    return forest.fit(features, np.concatenate([actions, actions]))


def make_baseline_forest() -> RandomForestClassifier:
    """Random Forest used in the model comparison."""
    return make_forest(n_estimators=100, max_depth=20, min_samples_split=10, min_samples_leaf=5)


def make_svm() -> Pipeline:
    """RBF support vector machine on standardised features."""
    return make_pipeline(StandardScaler(), SVC(class_weight="balanced", random_state=SEED))


def split_drives(episodes: list[Episode]):
    """Random 60/20/20 split into (images, actions) for training, validation and testing.

    Whole drives are kept together: neighbouring images of one drive look almost the same.
    """
    order = np.random.RandomState(SEED).permutation(len(episodes))
    fifth = len(episodes) // 5
    return [
        (
            np.concatenate([episodes[i].observations for i in part]),
            np.concatenate([episodes[i].actions for i in part]),
        )
        for part in (order[2 * fifth :], order[fifth : 2 * fifth], order[:fifth])
    ]


def save_model(model: RandomForestClassifier, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(exist_ok=True)
    joblib.dump(model, path, compress=("xz", 3))


def load_model(path: Path = MODEL_PATH) -> RandomForestClassifier:
    """Load a saved forest. joblib files can run code, so load only files you trust."""
    model = joblib.load(path)
    model.n_jobs = 1  # one image at a time: starting worker threads costs more than it saves
    return model


def make_policy(model: RandomForestClassifier):
    """Function from a camera image to an action id."""

    def policy(observation: np.ndarray) -> int:
        return int(model.predict(extract_features(observation).reshape(1, -1))[0])

    return policy
