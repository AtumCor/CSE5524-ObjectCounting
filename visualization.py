# Matplotlib visualization for object-counting results
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

def draw_bounding_boxes(axis, regions):
    for object_number, region in enumerate(regions, start=1):
        min_row, min_col, max_row, max_col = region.bbox
        rectangle = Rectangle(
            (min_col, min_row),
            max_col - min_col,
            max_row - min_row,
            fill=False,
            linewidth=2,
        )
        axis.add_patch(rectangle)
        axis.text(min_col, max(min_row - 5, 5), str(object_number), fontsize=10)

def display_results(original_image, detection_result):
    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original_image, cmap="gray")
    axes[0].set_title("Original Image")
    axes[0].axis("off")
    axes[1].imshow(detection_result.cleaned_mask, cmap="gray")
    axes[1].set_title("Cleaned Binary Mask")
    axes[1].axis("off")
    axes[2].imshow(original_image, cmap="gray")
    draw_bounding_boxes(axes[2], detection_result.regions)
    axes[2].set_title(f"Detected Objects: {detection_result.object_count}")
    axes[2].axis("off")
    figure.tight_layout()
    plt.show()
