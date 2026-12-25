"""Drive the robot with the arrow keys and save the drive as training data.

python scripts/collect_demos.py 0      # room 0, Esc to abort
"""

import argparse
import datetime
import time

import numpy as np
from pyglet.window import key

from duck_collector import DATA_DIR
from duck_collector.dataset import Episode, save_episodes
from duck_collector.episodes import make_env

KEY_ACTIONS = {key.LEFT: 0, key.RIGHT: 1, key.UP: 2}
MAX_STEPS = 1000
STEP_DELAY = 0.05  # [s], slows the robot down enough to steer it


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("room", type=int, choices=(0, 1, 2), help="room 3 is kept for testing")
    args = parser.parse_args()

    env = make_env(args.room, rendering=True)
    env.reset(seed=int(time.time()))
    observation = env.reinit(MAX_STEPS, wait_for_keypress=True)[0]
    observations, actions = [], []
    finished = False
    while not finished and len(actions) < MAX_STEPS:
        time.sleep(STEP_DELAY)
        env.render()  # waits for a key press
        if env.stop_simulation:
            break
        action = next((a for k, a in KEY_ACTIONS.items() if env.key_pressed[k]), None)
        if action is None:
            continue
        observations.append(observation)
        actions.append(action)
        observation, _, done, truncated, _ = env.step(action)
        finished = done and not truncated
    env.close()

    if not finished:
        print("Not all ducks were collected: nothing saved.")
        return
    name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = DATA_DIR / f"room{args.room}_{name}.npz"
    episode = Episode(
        np.array(observations), np.array(actions, np.uint8), args.room, name, by_team=True
    )
    DATA_DIR.mkdir(exist_ok=True)
    save_episodes(path, [episode])
    print(f"saved {len(actions)} images to {path}")


if __name__ == "__main__":
    main()
