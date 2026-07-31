import numpy as np
from skimage import morphology, segmentation
from config import DetectionConfig

def clean_binary_mask(binary_mask, config):
    if binary_mask is None:
        raise ValueError("binary_mask cannot be None.")
    cleaned_mask = np.asarray(binary_mask) > 0
    cleaned_mask = morphology.remove_small_objects(
        cleaned_mask,
        max_size=config.min_area,
        connectivity=config.connectivity,
    )
    cleaned_mask = morphology.remove_small_holes(
        cleaned_mask,
        max_size=config.remove_small_holes_area,
        connectivity=config.connectivity,
    )
    if config.remove_border_objects:
        cleaned_mask = segmentation.clear_border(cleaned_mask)
    return cleaned_mask
