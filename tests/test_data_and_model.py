import numpy as np
import pytest

from duck_collector import DATA_DIR
from duck_collector.dataset import Episode, load_dataset, load_episodes, save_episodes
from duck_collector.features import extract_all
from duck_collector.models import load_model


def test_episodes_survive_saving(tmp_path):
    images = np.arange(3 * 60 * 80 * 3, dtype=np.uint8).reshape(3, 60, 80, 3)
    episode = Episode(images, np.array([0, 2, 1], np.uint8), 1, "20250101_120000", True)
    save_episodes(tmp_path / "room1.npz", [episode])
    (loaded,) = load_episodes(tmp_path)
    np.testing.assert_array_equal(loaded.observations, images)
    np.testing.assert_array_equal(loaded.actions, episode.actions)
    assert (loaded.room, loaded.name, loaded.by_team) == (1, "20250101_120000", True)


@pytest.mark.skipif(not (DATA_DIR / "room3.npz").exists(), reason="needs the recorded drives")
def test_shipped_model_on_room_3():
    data = load_dataset()
    in_room = data.rooms == 3
    predicted = load_model().predict(extract_all(data.observations[in_room]))
    assert round(float((predicted == data.actions[in_room]).mean()), 3) == 0.944
