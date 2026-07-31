import cv2
import numpy as np


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not load image at {path}")
    return img

def to_grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def apply_blur(gray_img, kernel_size=5):
    # kernel_size must be odd
    return cv2.GaussianBlur(gray_img, (kernel_size, kernel_size), 0)

def threshold_image(blurred_img,method="otsu",thresh_val=127,invert=True,):
    """
    method options: 'binary', 'otsu', 'adaptive'

    Modified so invert=True makes dark objects white and the bright background black.
    This is the expected foreground convention for object_detector.py.
    """
    threshold_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY

    if method == "binary":
        _, result = cv2.threshold(blurred_img,thresh_val,255,threshold_type,)
    elif method == "otsu":
        _, result = cv2.threshold(blurred_img,0,255,threshold_type + cv2.THRESH_OTSU,)
    elif method == "adaptive":
        adaptive_type = (cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY)
        result = cv2.adaptiveThreshold(blurred_img,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,adaptive_type,blockSize=11,C=2,)
    else:
        raise ValueError(f"Unknown method: {method}")

    return result

def preprocess(path,blur_kernel=5,method="otsu",thresh_val=127,invert=True,):
    img = load_image(path)
    gray = to_grayscale(img)
    blurred = apply_blur(gray, blur_kernel)
    binary = threshold_image(blurred,method,thresh_val,invert=invert,)
    return binary

if __name__ == "__main__":
    # quick manual test
    result = preprocess("data/lego_sample.jpg",blur_kernel=5,method="otsu",invert=True,)
    cv2.imshow("Preprocessed", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
