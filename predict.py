import tensorflow as tf
import numpy as np
from preprocess import preprocess_image

# Load model once when the application starts
model = tf.keras.models.load_model("model.keras")


def predict_digit(image):
    """
    Predict digit from an OpenCV image (numpy array).

    Returns:
        predicted_digit (int)
        confidence (float)
        probabilities (numpy array)
    """

    processed = preprocess_image(image)

    prediction = model.predict(processed, verbose=0)

    predicted_digit = int(np.argmax(prediction))

    confidence = float(np.max(prediction))

    probabilities = prediction[0]

    return predicted_digit, confidence, probabilities


def predict_from_uploaded_file(uploaded_file):
    """
    Predict directly from a Streamlit uploaded file.
    """

    import cv2

    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    digit, confidence, probabilities = predict_digit(image)

    return image, digit, confidence, probabilities


def probability_dictionary(probabilities):
    """
    Convert probabilities into a dictionary.
    """

    return {
        str(i): float(probabilities[i])
        for i in range(10)
    }