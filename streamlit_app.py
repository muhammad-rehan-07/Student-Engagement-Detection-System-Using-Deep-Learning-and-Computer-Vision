"""EngageAI - your original web page, served by Streamlit."""

import base64
import io
import tempfile
from pathlib import Path

import cv2
import gdown
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps

BASE = Path(__file__).parent
MODEL_DIR = BASE / "model"
MODEL_PATH = MODEL_DIR / "student_engagement_model.keras"
MODEL_FILE_ID = "1OjV0oEzdPiqf4VP1CvXr5450-127j8c3"

# Must match the class order used to train the model.
CLASS_NAMES = [
    "Very Low Engagement",
    "Low Engagement",
    "High Engagement",
    "Very High Engagement",
]

SCROLL_FIX = """<style>
html{height:100%;overflow:hidden}
body{height:100%;min-height:0;overflow-y:auto;scroll-behavior:smooth;scroll-padding-top:84px}
</style>"""

# Connects the page to Python: main.js still calls fetch("/predict").
BRIDGE = """<script>
const pending = {};
const send = (type, data) => parent.postMessage({isStreamlitMessage: true, type, ...data}, "*");
const realFetch = window.fetch.bind(window);
window.fetch = (url, opt) => url !== "/predict" ? realFetch(url, opt) : new Promise((resolve) => {
  const reader = new FileReader();
  reader.onload = () => {
    const id = Date.now() + "-" + Math.random();
    pending[id] = resolve;
    send("streamlit:setComponentValue", {value: {id, data: reader.result.split(",")[1]}, dataType: "json"});
  };
  reader.readAsDataURL(opt.body.get("image"));
});
addEventListener("message", (e) => {
  if (e.data.type !== "streamlit:render") return;
  const r = e.data.args.result;
  if (r && pending[r.id]) {
    pending[r.id]({ok: !r.body.error, json: async () => r.body});
    delete pending[r.id];
  }
});
send("streamlit:componentReady", {apiVersion: 1});
send("streamlit:setFrameHeight", {height: 800});
</script>"""

st.set_page_config(page_title="EngageAI", page_icon="🧠", layout="wide")

st.markdown(
    """<style>
header[data-testid="stHeader"], footer {display:none}
.block-container, [data-testid="stMainBlockContainer"] {padding:0 !important; max-width:100% !important}
[data-testid="stVerticalBlock"] {gap:0}
[data-testid="stElementContainer"]:has(style) {display:none}
iframe {display:block; width:100% !important; height:100vh !important; height:100dvh !important; border:0}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def build_page():
    """Combine templates/ and static/ into one page for Streamlit."""

    def read(path):
        return (BASE / path).read_text(encoding="utf-8")

    html = read("templates/index.html")
    html = html.replace(
        """<link rel="stylesheet" href="{{ url_for('static', filename='css/style.css') }}">""",
        f"<style>{read('static/css/style.css')}</style>",
    )
    html = html.replace(
        """<script src="{{ url_for('static', filename='js/main.js') }}"></script>""",
        f"{BRIDGE}<script>{read('static/js/main.js')}</script>",
    )
    html = html.replace("</head>", f"{SCROLL_FIX}</head>")

    folder = Path(tempfile.mkdtemp())
    (folder / "index.html").write_text(html, encoding="utf-8")
    return components.declare_component("engageai_page", path=str(folder))


@st.cache_resource(show_spinner="Downloading and loading the model...")
def load_resources():
    """Download the model if needed, then load it and the face detector."""
    from mtcnn import MTCNN
    from tensorflow.keras.models import load_model

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.is_file():
        downloaded_path = gdown.download(
            id=MODEL_FILE_ID,
            output=str(MODEL_PATH),
            quiet=False,
        )

        if not downloaded_path or not MODEL_PATH.is_file():
            raise RuntimeError(
                "Model download failed. Check the Google Drive file ID "
                "and make sure the file is shared with anyone who has the link."
            )

    model = load_model(str(MODEL_PATH), compile=False)
    detector = MTCNN()
    return model, detector


def predict(data):
    """Decode an image, require a detected face, and predict engagement."""
    try:
        image = Image.open(io.BytesIO(base64.b64decode(data)))
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((1600, 1600))
        rgb = np.array(image)

        model, detector = load_resources()

        try:
            faces = detector.detect_faces(rgb)
        except Exception as exc:
            print(f"Face detection failed: {exc}")
            faces = []

        if not faces:
            return {
                "error": (
                    "No face detected. Please upload an image where "
                    "the student's face is visible."
                )
            }

        best_face = max(
            faces,
            key=lambda face_info: (
                max(0, face_info["box"][2]) * max(0, face_info["box"][3])
            ),
        )

        x, y, width, height = best_face["box"]
        image_height, image_width = rgb.shape[:2]

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(image_width, x + width)
        y2 = min(image_height, y + height)

        if x2 <= x1 or y2 <= y1:
            return {
                "error": (
                    "Could not crop the detected face. "
                    "Please try another image."
                )
            }

        face = rgb[y1:y2, x1:x2]

        if face.size == 0:
            return {
                "error": (
                    "Could not crop the detected face. "
                    "Please try another image."
                )
            }

        batch = cv2.resize(face, (224, 224)).astype("float32")[None] / 255.0
        probabilities = model.predict(batch, verbose=0)[0]

        if len(probabilities) != len(CLASS_NAMES):
            raise ValueError(
                f"Expected {len(CLASS_NAMES)} model outputs, "
                f"received {len(probabilities)}."
            )

    except Exception as exc:
        print(f"Prediction failed: {exc}")
        return {"error": "Prediction failed. Check the app logs and try again."}

    best_index = int(np.argmax(probabilities))

    return {
        "prediction": CLASS_NAMES[best_index],
        "confidence": round(float(probabilities[best_index]) * 100, 1),
        "face_detected": True,
        "probabilities": {
            name: round(float(probability) * 100, 1)
            for name, probability in zip(CLASS_NAMES, probabilities)
        },
    }


page = build_page()
component_request = page(
    result=st.session_state.get("result"),
    key="page",
    default=None,
)

if (
    component_request
    and component_request["id"]
    != st.session_state.get("result", {}).get("id")
):
    st.session_state.result = {
        "id": component_request["id"],
        "body": predict(component_request["data"]),
    }
    st.rerun()
