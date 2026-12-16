"""EngageAI - Student Engagement Detection System (Flask backend)."""

import io
import logging
import os
import threading

import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "student_engagement_model.keras")
MODEL_FILE_ID = "1OjV0oEzdPiqf4VP1CvXr5450-127j8c3"

IMG_SIZE = (224, 224)
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

# Confirm this order matches the model's training class order.
CLASS_NAMES = [
    "Very Low Engagement",
    "Low Engagement",
    "High Engagement",
    "Very High Engagement",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("engageai")

app = Flask(__name__)
app.json.sort_keys = False
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit
CORS(app)

_model = None
_detector = None
_model_lock = threading.Lock()
_detector_lock = threading.Lock()


def get_model():
    """Download and load the Keras model once, on first use."""
    global _model

    if _model is not None:
        return _model

    with _model_lock:
        if _model is not None:
            return _model

        import gdown
        from tensorflow.keras.models import load_model

        if not os.path.isfile(MODEL_PATH):
            os.makedirs(MODEL_DIR, exist_ok=True)
            log.info("Downloading model from Google Drive...")

            url = "https://drive.google.com/uc?id=1OjV0oEzdPiqf4VP1CvXr5450-127j8c3"
            downloaded_path = gdown.download(
                url=url,
                output=MODEL_PATH,
                quiet=False,
            )

            if not downloaded_path or not os.path.isfile(MODEL_PATH):
                raise RuntimeError(
                    "Model download failed. Check the Google Drive file ID "
                    "and make sure the file is accessible."
                )

        log.info("Loading model from %s", MODEL_PATH)
        _model = load_model(MODEL_PATH)

    return _model


def get_detector():
    """Create the MTCNN face detector once, on first use."""
    global _detector

    if _detector is not None:
        return _detector

    with _detector_lock:
        if _detector is None:
            from mtcnn import MTCNN

            _detector = MTCNN()

    return _detector


def allowed_file(filename):
    """Check whether the filename has a supported image extension."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def detect_and_crop_face(rgb):
    """Return (cropped_face, face_found), using the full image as fallback."""
    try:
        faces = get_detector().detect_faces(rgb)
    except Exception as exc:
        log.warning("Face detection failed: %s", exc)
        return rgb, False

    if not faces:
        return rgb, False

    best_face = max(
        faces,
        key=lambda face: max(0, face["box"][2]) * max(0, face["box"][3]),
    )
    x, y, width, height = best_face["box"]

    image_height, image_width = rgb.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(image_width, x + width)
    y2 = min(image_height, y + height)

    if x2 <= x1 or y2 <= y1:
        return rgb, False

    return rgb[y1:y2, x1:x2], True


def preprocess(face):
    """Resize and normalize an RGB image for model input."""
    import cv2

    face = cv2.resize(face, IMG_SIZE)
    face = face.astype("float32") / 255.0
    return np.expand_dims(face, axis=0)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify(
        status="ok",
        model_exists=os.path.isfile(MODEL_PATH),
    )


@app.route("/predict", methods=["POST"])
def predict():
    uploaded_file = request.files.get("image") or request.files.get("file")

    if uploaded_file is None or uploaded_file.filename == "":
        return jsonify(error="No image uploaded."), 400

    if not allowed_file(uploaded_file.filename):
        return jsonify(error="Unsupported format. Use JPG, JPEG or PNG."), 400

    try:
        image = Image.open(io.BytesIO(uploaded_file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify(error="The file is not a valid image."), 400

    try:
        rgb = np.array(image)
        face, face_found = detect_and_crop_face(rgb)
        batch = preprocess(face)

        probabilities = np.asarray(
            get_model().predict(batch, verbose=0)[0],
            dtype=float,
        )

        if probabilities.size != len(CLASS_NAMES):
            raise ValueError(
                f"Expected {len(CLASS_NAMES)} model outputs, "
                f"received {probabilities.size}."
            )

        predicted_index = int(np.argmax(probabilities))

    except Exception:
        log.exception("Prediction failed")
        return jsonify(error="Prediction failed. Check the server log."), 500

    return jsonify(
        prediction=CLASS_NAMES[predicted_index],
        confidence=round(float(probabilities[predicted_index]) * 100, 1),
        face_detected=face_found,
        probabilities={
            name: round(float(probability) * 100, 1)
            for name, probability in zip(CLASS_NAMES, probabilities)
        },
    )


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Image is larger than 8 MB."), 413


def warm_up():
    """Load the model and face detector in the background."""
    try:
        get_model()
        get_detector()
    except Exception:
        log.exception("Background warm-up failed")


if __name__ == "__main__":
    threading.Thread(target=warm_up, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, debug=False)
