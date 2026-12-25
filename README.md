# Duck collector

A small simulated robot that learned to pick up rubber ducks by copying a person. Someone drives it with the arrow keys, every camera image is saved with the key that was pressed, and a model learns to press the same keys.

![Left: the robot camera with the duck it is following. Right: the room from above while all five ducks are collected](media/duck_run.gif)

*A room the model never trained on. The pink box is the duck it is going for.*

It was trained in two rooms and collects 94% of the ducks in two others that are not in its training data. All it sees is an 80 x 60 image: no map, no positions.

![The four rooms, from above and through the robot camera](media/rooms.png)

## How it works

We look for yellow in the image, keep the biggest patch and describe it with eight numbers: where it is, how large, what shape. A Random Forest turns those into left, right or forward. Training takes a few seconds on a laptop.

## Results

| Room | Used for training | First filter | Final filter |
|---|---|--:|--:|
| 0 | yes | 95% | 97% |
| 1 | yes | 88% | 94% |
| 2 | no | 1% | **94%** |
| 3 | no | 92% | **94%** |

Share of the ducks collected in 50 drives per room, with five ducks and 220 steps each.

The first filter failed in room 2. The floor is cardboard and the sky is olive, so both counted as yellow and the robot went for the floor. The ducks have a stronger colour: raising the minimum saturation from 100 to 200 fixed it.

![A camera image of room 2 and the pixels kept by the first and by the final filter](media/yellow_mask.png)

We also tried an SVM on the same eight numbers and a small CNN on the raw image, and tested all three on drives they had not seen:

| Model | Same key as the driver | Macro F1 |
|---|--:|--:|
| Random Forest | 84% | **0.62** |
| SVM | 67% | 0.56 |
| CNN | **90%** | 0.58 |

The driver goes straight about 80% of the time, so a model can agree often and still turn badly. Macro F1 counts left, right and forward equally, and there the forest does best.

## Repository structure

```text
src/duck_collector/   features, augmentation, dataset, models, simulator runs
    third_party/      the duck room simulator (built on MiniWorld)
scripts/              collect drives, train, evaluate, compare models, make pictures
models/               the trained Random Forest
results/              the tables above as CSV
media/                pictures and animation of this page
tests/                checks of features, data format and model
```

The filter is in [`features.py`](src/duck_collector/features.py), the model in [`models.py`](src/duck_collector/models.py).

## Setup and run

Linux, Python 3.10 and OpenGL.

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest

python scripts/evaluate.py          # the table with the four rooms, about 10 minutes
python scripts/collect_demos.py 0   # drive room 0 yourself with the arrow keys
python scripts/train.py             # train on your drives, into models/retrained.joblib
python scripts/make_media.py        # the pictures on this page
```

Without a screen, set `PYGLET_HEADLESS=1` first. `evaluate.py --min-saturation 100` trains again with the first filter, `compare_models.py` compares the three models and needs TensorFlow: `pip install -e ".[cnn]"`. Both need recorded drives of rooms 0 and 1, like `train.py`.

## Credits

Francesco Marani and Simone Utili, TU Delft, MSc Robotics, 2025/26.

The simulator is built on [MiniWorld](https://github.com/Farama-Foundation/Miniworld) (Apache 2.0). The duck room and the keyboard recorder come from the TU Delft teaching staff.

## Data and materials

The 70 recorded drives are not included: 66 of them come from the TU Delft teaching staff, the other four are ours. The trained model is here, so the robot drives without them.
