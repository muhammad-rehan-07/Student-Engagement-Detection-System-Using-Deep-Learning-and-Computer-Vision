"""EngageAI - Student Engagement Detection System (Flask backend)."""
import io
import logging
import os

import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "student_engagement_model.keras")
IMG_SIZE = (224, 224)
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

# DAiSEE engagement levels 0..3. If your training generator used a different
# class order (check `train_generator.class_indices`), edit this list.
CLASS_NAMES = [
    "Very Low Engagement",
    "Low Engagement",
    "High Engagement",
    "Very High Engagement",
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("engageai")

app = Flask(__name__)
app.json.sort_keys = False  # keep class order Very Low -> Very High
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit
CORS(app)

_model = None
_detector = None


def get_model():
    """Load the Keras model once, on first use."""
    global _model
    if _model is None:
        from tensorflow.keras.models import load_model

        if _model is None:
    from tensorflow.keras.models import load_model
    import gdown

    if not os.path.exists(MODEL_PATH):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

        log.info("Downloading model from Google Drive...")

        gdown.download(
            "https://drive.google.com/uc?id=1OjV0oEzdPiqf4VP1CvXr5450-127j8c3",
            MODEL_PATH,
            quiet=False
        )

    log.info("Loading model from %s", MODEL_PATH)
    _model = load_model(MODEL_PATH)

return _model


def get_detector():
    """Create the MTCNN face detector once, on first use."""
    global _detector
    if _detector is None:
        from mtcnn import MTCNN

        _detector = MTCNN()
    return _detector


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def detect_and_crop_face(rgb):
    """Return (cropped_face, face_found). Falls back to the full image."""
    try:
        faces = get_detector().detect_faces(rgb)
    except Exception as exc:  # detector failure should not break prediction
        log.warning("Face detection failed: %s", exc)
        return rgb, False
    if not faces:
        return rgb, False
    best = max(faces, key=lambda f: f["box"][2] * f["box"][3])
    x, y, w, h = best["box"]
    x, y = max(x, 0), max(y, 0)
    return rgb[y : y + h, x : x + w], True


def preprocess(face):
    import cv2

    face = cv2.resize(face, IMG_SIZE)
    face = face.astype("float32") / 255.0  # normalize to [0, 1]
    return np.expand_dims(face, axis=0)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify(status="ok", model_exists=os.path.exists(MODEL_PATH))


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image") or request.files.get("file")
    if file is None or file.filename == "":
        return jsonify(error="No image uploaded."), 400
    if not allowed_file(file.filename):
        return jsonify(error="Unsupported format. Use JPG, JPEG or PNG."), 400

    try:
        image = Image.open(io.BytesIO(file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify(error="The file is not a valid image."), 400

    try:
        rgb = np.array(image)
        face, face_found = detect_and_crop_face(rgb)
        batch = preprocess(face)
        probs = get_model().predict(batch, verbose=0)[0]
        idx = int(np.argmax(probs))
    except Exception:
        log.exception("Prediction failed")
        return jsonify(error="Prediction failed. Check the server log."), 500

    return jsonify(
        prediction=CLASS_NAMES[idx],
        confidence=round(float(probs[idx]) * 100, 1),
        face_detected=face_found,
        probabilities={n: round(float(p) * 100, 1) for n, p in zip(CLASS_NAMES, probs)},
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Image is larger than 8 MB."), 413


if __name__ == "__main__":
    import threading

    # Warm up model + detector in the background so the first prediction is fast.
    threading.Thread(target=lambda: (get_model(), get_detector()), daemon=True).start()
    app.run(host="0.0.0.0", port=5000, debug=False)
