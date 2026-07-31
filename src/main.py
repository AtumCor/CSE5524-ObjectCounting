from pathlib import Path

from object_detector import detect_objects
from preprocessing import load_image, to_grayscale, apply_blur, threshold_image
from visualization import save_result


DATA_FOLDER = Path("data")
RESULTS_FOLDER = Path("results")

# Shared parameters. These may need tuning for a specific dataset.
BLUR_KERNEL = 5
THRESHOLD_METHOD = "otsu"
MIN_AREA = 150
MAX_AREA = None
HOLE_AREA = 30
REMOVE_BORDER = True

# Turn this on for piles of roughly round touching objects such as pills,
# coins, or candy. It may over-segment long or irregular objects.
USE_WATERSHED = True
WATERSHED_MIN_DISTANCE = 20

def main():
    image_paths = sorted(
        path
        for path in DATA_FOLDER.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )

    if not image_paths:
        raise FileNotFoundError("No images found in the data folder.")

    if USE_WATERSHED:
        print("Using watershed to separate touching objects.")
    else:
        print("Not using watershed. Touching objects may be counted as one.")

    RESULTS_FOLDER.mkdir(exist_ok=True)

    for image_path in image_paths:
        # Preprocessing workflow
        img = load_image(str(image_path))
        gray = to_grayscale(img)
        blur = apply_blur(gray, kernel_size=BLUR_KERNEL)
        binary = threshold_image(
            blur,
            method=THRESHOLD_METHOD,
            thresh_val=127,
            invert=True,
        )

        # Detection and counting workflow
        cleaned_mask, regions = detect_objects(
            binary,
            min_area=MIN_AREA,
            max_area=MAX_AREA,
            hole_area=HOLE_AREA,
            remove_border=REMOVE_BORDER,
            use_watershed=USE_WATERSHED,
            watershed_min_distance=WATERSHED_MIN_DISTANCE,
        )

        print(f"{image_path.name}: {len(regions)} objects")

        save_result(
            image_name=image_path.stem,
            original_image=img,
            gray_image=gray,
            blurred_image=blur,
            binary_image=binary,
            cleaned_mask=cleaned_mask,
            regions=regions,
            output_folder=RESULTS_FOLDER,
        )


if __name__ == "__main__":
    main()
