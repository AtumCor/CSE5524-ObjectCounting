# Connected-component detection and object counting
from skimage import measure
from mask_cleanup import clean_binary_mask
from models import DetectionResult

def detect_objects(binary_mask, config):
    cleaned_mask = clean_binary_mask(binary_mask, config)
    labeled_image = measure.label(cleaned_mask, connectivity=config.connectivity)
    all_regions = measure.regionprops(labeled_image)
    valid_regions = []
    for region in all_regions:
        if region.area < config.min_area:
            continue
        if config.max_area is not None and region.area > config.max_area:
            continue
        valid_regions.append(region)
    valid_regions.sort(key=lambda region: (region.bbox[0], region.bbox[1]))
    return DetectionResult(cleaned_mask, labeled_image, valid_regions)
