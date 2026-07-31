# tests for the object detector

import numpy as np
from skimage import draw

from object_detector import detect_objects


def test_empty_image():
    binary = np.zeros((200, 300), dtype=np.uint8)
    _, regions = detect_objects(binary, min_area=50)
    assert len(regions) == 0

def test_three_objects():
    binary = np.zeros((250, 350), dtype=np.uint8)

    rows, cols = draw.disk((60, 60), 20, shape=binary.shape)
    binary[rows, cols] = 255

    rows, cols = draw.rectangle(start=(40, 130),end=(90, 180),shape=binary.shape,)
    binary[rows, cols] = 255

    rows, cols = draw.ellipse(70,270,20,30,shape=binary.shape,)
    binary[rows, cols] = 255

    _, regions = detect_objects(binary,min_area=50,remove_border=False,)
    assert len(regions) == 3

if __name__ == "__main__":
    test_empty_image()
    test_three_objects()
    print("All tests passed.")
