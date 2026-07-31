# Object detection and counting

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, measure, morphology, segmentation


def _watershed_labels(mask, min_distance):
    # Separate some touching objects using distance-transform watershed
    distance = ndi.distance_transform_edt(mask)

    peak_coordinates = feature.peak_local_max(
        distance,
        labels=mask,
        min_distance=min_distance,
        exclude_border=False,
    )

    marker_mask = np.zeros(mask.shape, dtype=bool)
    if len(peak_coordinates) > 0:
        marker_mask[tuple(peak_coordinates.T)] = True

    markers = measure.label(marker_mask)

    if markers.max() == 0:
        return measure.label(mask, connectivity=2)

    # negation to creat "peaks"
    return segmentation.watershed(
        -distance,
        markers,
        mask=mask,
    )

def detect_objects(
    binary_image,
    min_area=150,
    max_area=None,
    hole_area=30,
    remove_border=True,
    use_watershed=False,
    watershed_min_distance=20,
):
    """
    Detect foreground objects from the thresholded image.

    Parameters
    ----------
    binary_image:
        Thresholded image with white objects and a black background.
    min_area:
        Regions smaller than this are treated as noise.
    max_area:
        Optional largest region allowed.
    hole_area:
        Fill holes smaller than this many pixels. Set to 0 to disable.
    remove_border:
        Remove regions touching the image edge.
    use_watershed:
        Try to split touching objects using classical watershed.
    watershed_min_distance:
        Minimum spacing between watershed object centers.
    """
    mask = np.asarray(binary_image) > 0

    if remove_border:
        mask = segmentation.clear_border(mask)

    cleaned_mask = morphology.remove_small_objects(
        mask,
        max_size=min_area,
        connectivity=2,
    )

    if hole_area > 0:
        cleaned_mask = morphology.remove_small_holes(
            cleaned_mask,
            max_size=hole_area,
            connectivity=2,
        )

    if use_watershed:
        labeled_image = _watershed_labels(
            cleaned_mask,
            min_distance=watershed_min_distance,
        )
    else:
        labeled_image = measure.label(
            cleaned_mask,
            connectivity=2,
        )

    regions = []

    for region in measure.regionprops(labeled_image):
        if region.area < min_area:
            continue

        if max_area is not None and region.area > max_area:
            continue

        regions.append(region)

    regions.sort(
        key=lambda region: (
            region.bbox[0],
            region.bbox[1],
        )
    )

    return cleaned_mask, regions
