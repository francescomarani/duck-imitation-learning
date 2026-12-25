import numpy as np

from duck_collector.augmentation import augment
from duck_collector.features import FEATURE_NAMES, extract_features

YELLOW = (255, 215, 0)
BROWN = (110, 80, 60)


def camera_image(x: int | None = None) -> np.ndarray:
    """A brown 80 x 60 image, with a 10 x 10 yellow square at column x."""
    image = np.full((60, 80, 3), BROWN, dtype=np.uint8)
    if x is not None:
        image[30:40, x : x + 10] = YELLOW
    return image


def named(image: np.ndarray) -> dict[str, float]:
    return dict(zip(FEATURE_NAMES, extract_features(image), strict=True))


def test_square_on_the_left():
    features = named(camera_image(x=5))
    assert (features["center_x"], features["center_y"]) == (10, 35)
    assert (features["width"], features["height"], features["area"]) == (10, 10, 81)
    assert features["rel_x"] == -0.75


def test_side_of_the_duck_gives_the_sign_of_rel_x():
    assert named(camera_image(x=65))["rel_x"] > 0
    assert named(camera_image(x=35))["rel_x"] == 0


def test_no_yellow_means_no_area():
    np.testing.assert_array_equal(extract_features(camera_image()), [40, 30, 0, 0, 0, 1, 0, 0])


def test_cardboard_floor_and_olive_sky_are_not_ducks():
    for color in ((190, 155, 110), (178, 178, 48)):  # room 2
        image = np.full((60, 80, 3), color, dtype=np.uint8)
        assert named(image)["area"] == 0


def test_augmentation_is_repeatable_and_keeps_the_input():
    image = camera_image(x=20)
    first = augment(image, np.random.RandomState(0))
    second = augment(image, np.random.RandomState(0))
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(image, camera_image(x=20))
    assert first.shape == image.shape and first.dtype == np.uint8
