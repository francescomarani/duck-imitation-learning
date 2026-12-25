"""Random lighting and sensor changes applied to the training images."""

import cv2
import numpy as np

BRIGHTNESS_RANGE = (0.7, 1.3)  # gain
CONTRAST_RANGE = (0.8, 1.2)  # gain around the mean
MAX_NOISE_STD = 10.0  # [grey levels]
SATURATION_RANGE = (0.7, 1.3)  # gain


def augment(image: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Return a copy of an RGB image with new brightness, contrast, noise and saturation."""
    out = np.clip(image.astype(float) * rng.uniform(*BRIGHTNESS_RANGE), 0, 255)

    mean = out.mean()
    out = np.clip((out - mean) * rng.uniform(*CONTRAST_RANGE) + mean, 0, 255)

    noise_std = rng.uniform(0, MAX_NOISE_STD)
    out = np.clip(out + rng.normal(0, noise_std, out.shape), 0, 255)

    hsv = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(float)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(*SATURATION_RANGE), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
