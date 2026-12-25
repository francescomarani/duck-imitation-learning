"""Make the pictures and the animation of the README in media/.

python scripts/make_media.py
"""

import argparse
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from duck_collector import MEDIA_DIR, ROOMS, TRAINING_ROOMS
from duck_collector.dataset import load_dataset
from duck_collector.episodes import NUM_DUCKS, make_env, run_episode
from duck_collector.features import YELLOW_HIGH, largest_yellow_contour, yellow_mask
from duck_collector.models import load_model, make_policy

PANEL = (400, 300)  # [px] width and height of each half of the animation
ACTION_LABELS = ("turn left", "turn right", "forward")
OUTLINE = (230, 0, 160)  # magenta, RGB: visible on every floor


def write_text(image: np.ndarray, text: str, origin: tuple[int, int]) -> None:
    """White text with a dark outline."""
    for color, thickness in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(
            image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, thickness, cv2.LINE_AA
        )


def robot_panel(observation: np.ndarray, action: int) -> np.ndarray:
    """What the robot sees, with the detected duck and the chosen action."""
    scale = PANEL[0] // observation.shape[1]
    panel = cv2.resize(observation, PANEL, interpolation=cv2.INTER_NEAREST)
    contour = largest_yellow_contour(observation)
    if contour is not None:
        x, y, w, h = (scale * v for v in cv2.boundingRect(contour))
        cv2.rectangle(panel, (x, y), (x + w, y + h), OUTLINE, 3)
    write_text(panel, "robot camera (80 x 60)", (10, 28))
    write_text(panel, ACTION_LABELS[action], (10, PANEL[1] - 14))
    return panel


def animate(policy, room: int = 2, seed: int = 2) -> None:
    """GIF of one run: robot camera on the left, the room from above on the right."""
    random.seed(0)
    run = run_episode(make_env(room), policy, seed, max_steps=500)

    # Draw the view from above in a second run: drawing it changes the light of the robot camera.
    top_views = []

    def draw_top(env, ducks):
        view = cv2.resize(env.render_top_view(env.vis_fb), PANEL, interpolation=cv2.INTER_AREA)
        write_text(view, f"ducks: {ducks}/{NUM_DUCKS}", (10, 28))
        top_views.append(view)

    actions = iter(run.actions)
    random.seed(0)
    again = run_episode(
        make_env(room), lambda _: next(actions, 2), seed, max_steps=500, on_step=draw_top
    )
    assert again.ducks == run.ducks, "the replayed run differs from the recorded one"

    frames = [
        np.hstack([robot_panel(obs, action), top])
        for obs, action, top in zip(run.observations, run.actions, top_views, strict=False)
    ]
    last = np.hstack([robot_panel(run.observations[-1], run.actions[-1]), top_views[-1]])
    frames = frames[::2] + [last] * 12
    images = [Image.fromarray(f).quantize(128, dither=Image.Dither.NONE) for f in frames]
    images[0].save(
        MEDIA_DIR / "duck_run.gif",
        save_all=True,
        append_images=images[1:],
        duration=80,  # [ms] per frame
        loop=0,
        optimize=True,
    )
    print(f"duck_run.gif: {run.ducks} of {NUM_DUCKS} ducks in {len(run.actions)} steps")


def draw_rooms() -> None:
    """The four rooms from above and through the robot camera."""
    figure, axes = plt.subplots(2, 4, figsize=(10, 4.6))
    for room in ROOMS:
        random.seed(0)
        env = make_env(room)
        env.reset(seed=14)  # a start with ducks in view
        observation = env.render_obs(env.vis_fb)
        role = "training" if room in TRAINING_ROOMS else "not used for training"
        axes[0, room].set_title(f"Room {room}\n{role}", fontsize=11)
        axes[0, room].imshow(env.render_top_view(env.vis_fb))
        axes[1, room].imshow(observation)
    for axis in axes.flat:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(MEDIA_DIR / "rooms.png", dpi=130, facecolor="white")


def draw_masks() -> None:
    """One image of room 2 with the first yellow threshold and with the final one."""
    data = load_dataset()
    image = data.observations[data.rooms == 2][2050]
    first = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_RGB2HSV), (15, 100, 100), YELLOW_HIGH)
    figure, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    panels = {"Room 2": image, "Saturation above 100": first, "Above 200": yellow_mask(image)}
    for axis, (title, panel) in zip(axes, panels.items(), strict=True):
        axis.imshow(panel, cmap="gray", vmin=0, vmax=255)
        axis.set_title(title, fontsize=11)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(MEDIA_DIR / "yellow_mask.png", dpi=130, facecolor="white")


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    MEDIA_DIR.mkdir(exist_ok=True)
    draw_rooms()
    animate(make_policy(load_model()))
    draw_masks()  # last, because it needs the recorded drives


if __name__ == "__main__":
    main()
