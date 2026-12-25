"""Eight numbers that describe the largest yellow area of a camera image."""

import cv2
import numpy as np

# OpenCV HSV ranges: hue in [0, 179], saturation and value in [0, 255].
# The cardboard floor and olive sky of room 2 are yellow too, but with a saturation below 200.
YELLOW_LOW = (15, 200, 100)
YELLOW_HIGH = (35, 255, 255)

FEATURE_NAMES = (
    "center_x",  # [px]
    "center_y",  # [px]
    "area",  # [px^2], grows as the duck gets closer
    "width",  # [px]
    "height",  # [px]
    "aspect_ratio",  # width / height
    "rel_x",  # -1 left edge, +1 right edge
    "rel_y",  # -1 top edge, +1 bottom edge
)


def yellow_mask(image: np.ndarray) -> np.ndarray:
    """Binary mask (0 or 255) of the yellow pixels of an RGB image."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    return cv2.inRange(hsv, np.array(YELLOW_LOW), np.array(YELLOW_HIGH))


def largest_yellow_contour(image: np.ndarray) -> np.ndarray | None:
    """Outline of the biggest yellow area, taken to be the nearest duck."""
    contours, _ = cv2.findContours(yellow_mask(image), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea) if contours else None


def extract_features(image: np.ndarray) -> np.ndarray:
    """Feature vector of an RGB image, in the order of FEATURE_NAMES."""
    image_h, image_w = image.shape[:2]
    contour = largest_yellow_contour(image)
    if contour is None:
        return np.array([image_w / 2, image_h / 2, 0, 0, 0, 1, 0, 0])

    x, y, w, h = cv2.boundingRect(contour)
    center_x, center_y = x + w / 2, y + h / 2
    return np.array(
        [
            center_x,
            center_y,
            cv2.contourArea(contour),
            w,
            h,
            w / h,
            (center_x - image_w / 2) / (image_w / 2),
            (center_y - image_h / 2) / (image_h / 2),
        ]
    )


def extract_all(images: np.ndarray) -> np.ndarray:
    """Feature matrix (N, 8) of a stack of images (N, H, W, 3)."""
    return np.array([extract_features(image) for image in images])
