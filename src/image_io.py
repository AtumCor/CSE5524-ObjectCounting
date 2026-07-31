# Temporary image-loading functions for testing object detection and counting
from pathlib import Path
from skimage import io

def load_project_images(image_path, mask_path):
    image_path = Path(image_path)
    mask_path = Path(mask_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Could not find original image: {image_path}")
    if not mask_path.exists():
        raise FileNotFoundError(f"Could not find thresholded mask: {mask_path}")
    original_image = io.imread(image_path)
    binary_mask = io.imread(mask_path, as_gray=True)
    if original_image.shape[:2] != binary_mask.shape:
        raise ValueError("The original image and thresholded mask must have the same height and width.")
    return original_image, binary_mask
