import cv2

from preprocessing import (
    load_image,
    to_grayscale,
    apply_blur,
    threshold_image
)

# Choose image to test
IMAGE_PATH = "images/legos.jpg"

# Load image
img = load_image(IMAGE_PATH)

# Preprocessing
gray = to_grayscale(img)

# Apply Gaussian blur
blur = apply_blur(gray, kernel_size=5)

binary = threshold_image(
    blur,
    method="otsu",
    thresh_val=127
)

# Save each preprocessing stage
cv2.imwrite("results/gray.jpg", gray)

cv2.imwrite("results/blur.jpg", blur)

cv2.imwrite("results/binary.jpg", binary)

# Display final result
cv2.imshow("Binary Image", binary)
cv2.waitKey(0)
cv2.destroyAllWindows()