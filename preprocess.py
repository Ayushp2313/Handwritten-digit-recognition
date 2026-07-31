import cv2
import numpy as np


def preprocess_image(image):
    """
    Takes an uploaded image (numpy array) and converts it into
    a 28x28 normalized image suitable for the CNN model.
    """

    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Reduce noise
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Threshold (white digit on black background)
    _, thresh = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Find contours
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # If no digit found
    if len(contours) == 0:
        resized = cv2.resize(thresh, (28, 28))
        resized = resized.astype("float32") / 255.0
        return resized.reshape(1, 28, 28, 1)

    # Largest contour = digit
    largest = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(largest)

    digit = thresh[y:y+h, x:x+w]

    # Make square image
    size = max(w, h)

    square = np.zeros((size, size), dtype=np.uint8)

    x_offset = (size - w) // 2
    y_offset = (size - h) // 2

    square[
        y_offset:y_offset+h,
        x_offset:x_offset+w
    ] = digit

    # Add border
    square = cv2.copyMakeBorder(
        square,
        20,
        20,
        20,
        20,
        cv2.BORDER_CONSTANT,
        value=0
    )

    # Resize to MNIST size
    resized = cv2.resize(square, (28, 28))

    # Normalize
    resized = resized.astype("float32") / 255.0

    # CNN input shape
    resized = resized.reshape(1, 28, 28, 1)

    return resized


def preprocess_uploaded_file(uploaded_file):
    """
    Reads an uploaded file from Streamlit and preprocesses it.
    """

    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    processed = preprocess_image(image)

    return image, processed