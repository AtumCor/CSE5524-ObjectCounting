from image_io import load_project_images
from config import DetectionConfig
from object_detector import detect_objects
from visualization import display_results

def main():
    original_image, binary_mask = load_project_images(
        image_path="data/sample.jpg",
        mask_path="data/sample_threshold.png",
    )
    config = DetectionConfig(min_area=150, remove_border_objects=False)
    detection_result = detect_objects(binary_mask, config)
    print(f"Final object count: {detection_result.object_count}")
    display_results(original_image, detection_result)

if __name__ == "__main__":
    main()
