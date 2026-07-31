from config import DetectionConfig
from object_detector import detect_objects

def run_detection_section(thresholded_image, min_area=150, max_area=None, remove_border_objects=False):
    config = DetectionConfig(
        min_area=min_area,
        max_area=max_area,
        remove_border_objects=remove_border_objects,
    )
    return detect_objects(thresholded_image, config)
