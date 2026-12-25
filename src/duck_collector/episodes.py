"""Drive the robot in the simulator with a policy."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from duck_collector.third_party.pickup_objects import PickupObjects

MAX_STEPS = 220  # length of an evaluation run
NUM_DUCKS = 5


@dataclass
class Run:
    """What happened during one run."""

    observations: list[np.ndarray]
    actions: list[int]
    ducks: int


def make_env(room: int, **kwargs) -> PickupObjects:
    return PickupObjects(room_id=room, max_episode_time_step=1000, **kwargs)


def run_episode(
    env: PickupObjects,
    policy: Callable[[np.ndarray], int],
    seed: int,
    max_steps: int = MAX_STEPS,
    on_step: Callable[[PickupObjects, int], None] | None = None,
) -> Run:
    """Run one episode from the start position given by the seed.

    on_step(env, ducks) is called before every action and once after the last one.
    """
    env.reset(seed=seed)
    # reinit resets again; the layouts of the evaluation runs come from this second reset
    observation = env.reinit(2 * max_steps, wait_for_keypress=False)[0]
    run = Run(observations=[], actions=[], ducks=0)
    for _ in range(max_steps):
        if on_step:
            on_step(env, run.ducks)
        action = policy(observation)
        run.observations.append(observation)
        run.actions.append(action)
        observation, reward, done, truncated, _ = env.step(action)
        run.ducks += int(reward > 0)
        if done or truncated:
            break
    if on_step:
        on_step(env, run.ducks)
    return run
