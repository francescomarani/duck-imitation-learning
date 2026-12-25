"""Recorded drives, stored as compressed NumPy files.

One file holds the recordings of one room:
    observations     (N, 60, 80, 3) uint8 RGB images
    actions          (N,) action id given by the driver for each image
    room             room id
    episode_lengths  number of images of each recording
    episode_names    time stamp of each recording
    by_team          True if we drove it, False if it came with the simulator
"""

import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from duck_collector import DATA_DIR


@dataclass
class Episode:
    """One recorded drive."""

    observations: np.ndarray
    actions: np.ndarray
    room: int
    name: str
    by_team: bool


@dataclass
class Dataset:
    """All images of several drives, concatenated."""

    observations: np.ndarray
    actions: np.ndarray
    rooms: np.ndarray


def save_episodes(path: Path, episodes: list[Episode]) -> None:
    """Write the recordings of one room to a compressed file."""
    (room,) = {episode.room for episode in episodes}
    arrays = {
        "observations": np.concatenate([e.observations for e in episodes]),
        "actions": np.concatenate([e.actions for e in episodes]),
        "room": np.array(room),
        "episode_lengths": np.array([len(e.actions) for e in episodes]),
        "episode_names": np.array([e.name for e in episodes]),
        "by_team": np.array([e.by_team for e in episodes]),
    }
    # an .npz file is a zip of .npy files; LZMA makes it a third smaller than np.savez_compressed
    with zipfile.ZipFile(path, "w", zipfile.ZIP_LZMA) as archive:
        for name, array in arrays.items():
            with archive.open(f"{name}.npy", "w") as member:
                np.lib.format.write_array(member, array, allow_pickle=False)


def load_episodes(data_dir: Path = DATA_DIR) -> list[Episode]:
    """All recordings: first those of the simulator, then ours, each by room and time.

    The order matters, because training with a fixed seed depends on it.
    """
    episodes = []
    for path in sorted(data_dir.glob("room*.npz")):
        with np.load(path) as file:
            ends = np.cumsum(file["episode_lengths"])[:-1]
            episodes += [
                Episode(obs, actions, int(file["room"]), str(name), bool(by_team))
                for obs, actions, name, by_team in zip(
                    np.split(file["observations"], ends),
                    np.split(file["actions"], ends),
                    file["episode_names"],
                    file["by_team"],
                    strict=True,
                )
            ]
    if not episodes:
        raise FileNotFoundError(
            f"No recorded drives in {data_dir}: make some with collect_demos.py"
        )
    return sorted(episodes, key=lambda e: (e.by_team, e.room, e.name))


def load_dataset(data_dir: Path = DATA_DIR) -> Dataset:
    """All recorded images with their action and room."""
    episodes = load_episodes(data_dir)
    return Dataset(
        observations=np.concatenate([e.observations for e in episodes]),
        actions=np.concatenate([e.actions for e in episodes]),
        rooms=np.concatenate([np.full(len(e.actions), e.room) for e in episodes]),
    )
