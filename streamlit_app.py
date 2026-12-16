"""EngageAI - Streamlit front end."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL_PATH = Path(__file__).parent / "model" / "student_engagement_model.keras"

# Must match your training labels (check train_generator.class_indices).
CLASS_NAMES = [
    "Very Low Engagement",
    "Low Engagement",
    "High Engagement",
    "Very High Engagement",
]

# Fill in with your real details. Empty values are hidden.
ACCURACY = None  # e.g. 87.5
TEAM = []        # e.g. [("Name", "Role", "Student ID")]
CONTACT = ""     # e.g. "team@university.edu"

st.set_page_config(page_title="EngageAI", page_icon="🧠", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_resources():
    from mtcnn import MTCNN
    from tensorflow.keras.models import load_model

    return load_model(MODEL_PATH, compile=False), MTCNN()


def crop_face(rgb, detector):
    """Return (largest face, True), or (full image, False) if none is found."""
    try:
        faces = detector.detect_faces(rgb)
    except Exception:
        return rgb, False
    if not faces:
        return rgb, False
    x, y, w, h = max(faces, key=lambda f: f["box"][2] * f["box"][3])["box"]
    x, y = max(x, 0), max(y, 0)
    face = rgb[y:y + h, x:x + w]
    return (face, True) if face.size else (rgb, False)


def predict(image):
    model, detector = load_resources()
    face, found = crop_face(np.array(image), detector)
    batch = cv2.resize(face, (224, 224)).astype("float32")[None] / 255.0
    return model.predict(batch, verbose=0)[0], face, found


st.title("🧠 EngageAI")
st.write("Student engagement detection from a face image, using a CNN trained on DAiSEE.")

with st.sidebar:
    st.header("About")
    st.write("1. Upload or capture a photo\n2. MTCNN finds the face\n3. The CNN scores four engagement levels")
    st.metric("Model accuracy", f"{ACCURACY}%" if ACCURACY else "--")
    st.caption("Images are processed in memory and not saved by this app.")
    if TEAM:
        st.header("Team")
        for name, role, sid in TEAM:
            st.write(f"**{name}**, {role} ({sid})")
    if CONTACT:
        st.header("Contact")
        st.write(CONTACT)

left, right = st.columns(2)

with left:
    source = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
    if source == "Upload":
        file = st.file_uploader("Student image", type=["jpg", "jpeg", "png"])
    else:
        file = st.camera_input("Take a photo")

    image = None
    if file:
        try:
            # exif_transpose keeps phone photos upright
            image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
            image.thumbnail((1600, 1600))
        except (UnidentifiedImageError, OSError):
            st.error("That file is not a valid image.")
        if image and source == "Upload":
            st.image(image, width="stretch")

with right:
    if image is None:
        st.info("Your result will appear here.")
    else:
        with st.spinner("Analyzing engagement..."):
            probs, face, found = predict(image)
        best = int(np.argmax(probs))
        st.metric("Predicted engagement", CLASS_NAMES[best])
        st.progress(float(probs[best]), text=f"Confidence: {probs[best]:.1%}")
        if found:
            st.image(face, caption="Detected face", width=180)
        else:
            st.warning("No face was found, so the whole image was analyzed.")
        table = pd.DataFrame({"Level": CLASS_NAMES, "Probability (%)": np.round(probs * 100, 1)})
        st.dataframe(table, hide_index=True, width="stretch")
