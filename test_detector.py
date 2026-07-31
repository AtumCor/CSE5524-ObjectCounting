import numpy as np
from skimage import draw
from config import DetectionConfig
from object_detector import detect_objects

def test_empty_image():
    mask = np.zeros((300, 400), dtype=bool)
    result = detect_objects(mask, DetectionConfig(min_area=100))
    assert result.object_count == 0

def test_three_separate_objects():
    mask = np.zeros((300, 400), dtype=bool)
    rows, cols = draw.disk((70, 70), 25, shape=mask.shape); mask[rows, cols] = True
    rows, cols = draw.rectangle(start=(50, 150), end=(110, 215), shape=mask.shape); mask[rows, cols] = True
    rows, cols = draw.ellipse(90, 310, 22, 35, shape=mask.shape); mask[rows, cols] = True
    result = detect_objects(mask, DetectionConfig(min_area=100))
    assert result.object_count == 3

def test_small_noise_removed():
    mask = np.zeros((300,  400), dtype=bool)
    rows, cols = draw.disk((150, 200), 35, shape=mask.shape); mask[rows, cols] = True
    mask[10, 10] = True; mask[20:22, 350:352] = True; mask[280, 50] = True
    result = detect_objects(mask, DetectionConfig(min_area=100))
    assert result.object_count == 1

def test_border_object_removal():
    mask = np.zeros((300, 400), dtype=bool)
    mask[60:130, 0:50] = True
    rows, cols = draw.disk((170, 220), 30, shape=mask.shape); mask[rows, cols] = True
    result = detect_objects(mask, DetectionConfig(min_area=100, remove_border_objects=True))
    assert result.object_count == 1

if __name__ == "__main__":
    test_empty_image(); test_three_separate_objects(); test_small_noise_removed(); test_border_object_removal()
    print("All tests passed.")
