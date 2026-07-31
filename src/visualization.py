from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def draw_bounding_boxes(axis, regions):
    # Draw a numbered bounding box around each detected object
    for object_number, region in enumerate(regions, start=1):
        min_row, min_col, max_row, max_col = region.bbox

        rectangle = Rectangle((min_col, min_row),max_col - min_col,max_row - min_row,fill=False,linewidth=2,)

        axis.add_patch(rectangle)
        axis.text(min_col,max(min_row - 5, 5),str(object_number),fontsize=9,)

def save_result(image_name,original_image,gray_image,blurred_image,binary_image,cleaned_mask,regions,output_folder,):
    # Save a figure showing the complete workflow
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    original_rgb = original_image[:, :, ::-1]

    figure, axes = plt.subplots(2, 3, figsize=(14, 8))

    axes[0, 0].imshow(original_rgb)
    axes[0, 0].set_title("Original")

    axes[0, 1].imshow(gray_image, cmap="gray")
    axes[0, 1].set_title("Grayscale")

    axes[0, 2].imshow(blurred_image, cmap="gray")
    axes[0, 2].set_title("Gaussian Blur")

    axes[1, 0].imshow(binary_image, cmap="gray")
    axes[1, 0].set_title("Thresholded")

    axes[1, 1].imshow(cleaned_mask, cmap="gray")
    axes[1, 1].set_title("Cleaned Mask")

    axes[1, 2].imshow(original_rgb)
    draw_bounding_boxes(axes[1, 2], regions)
    axes[1, 2].set_title(f"Object Count: {len(regions)}")

    for axis in axes.flat:
        axis.axis("off")

    figure.tight_layout()
    figure.savefig(
        output_folder / f"{image_name}_result.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(figure)
