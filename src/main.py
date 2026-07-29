import cv2
from preprocessing import preprocess

# ----------------------------
# Change these to test images
# ----------------------------
IMAGE_PATH = "images/legos.jpg"

BLUR_KERNEL = 5

THRESHOLD_METHOD = "binary"
# Options:
# "binary"
# "otsu"
# "adaptive"

# ----------------------------
# Run preprocessing
# ----------------------------
binary = preprocess(
    IMAGE_PATH,
    blur_kernel=BLUR_KERNEL,
    method=THRESHOLD_METHOD
)

# ----------------------------
# Save output
# ----------------------------
cv2.imwrite("results/binary.jpg", binary)

print("Finished preprocessing!")
print("Saved to results/binary.jpg")

# ----------------------------
# Display output
# ----------------------------
cv2.imshow("Binary Image", binary)
cv2.waitKey(0)
cv2.destroyAllWindows()