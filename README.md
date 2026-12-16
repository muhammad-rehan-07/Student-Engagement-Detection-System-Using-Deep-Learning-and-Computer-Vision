# EngageAI - Student Engagement Detection System

Flask app that detects a face with MTCNN, resizes to 224x224, normalizes to [0,1],
and classifies engagement with a CNN trained on DAiSEE.

## Run
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements-flask.txt
python app.py                                      # http://127.0.0.1:5000
```

## Structure
```
engageai/
├── app.py                  Flask backend (/ , /predict, /health)
├── requirements.txt
├── model/student_engagement_model.keras
├── templates/index.html
└── static/{css/style.css, js/main.js}
```

## API
`POST /predict` (multipart field `image`)
```json
{"prediction": "High Engagement", "confidence": 91.4, "face_detected": true,
 "probabilities": {"Very Low Engagement": 1.2, "Low Engagement": 3.1, "High Engagement": 91.4, "Very High Engagement": 4.3}}
```

## Customize before presenting
- Class order: `CLASS_NAMES` in `app.py` (must match your training labels).
- Accuracy, charts, team members, contact links: `SITE` object at the top of `static/js/main.js`
  and the team/contact blocks in `templates/index.html`.

## Streamlit version
Run locally (Python 3.12):
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Deploy on Streamlit Community Cloud:
1. Push this folder to a GitHub repository with `git push` (the 45 MB model is too big for the web uploader).
2. Go to https://share.streamlit.io, choose **Create app**, and select the repository and branch.
3. Set the main file path to `streamlit_app.py`.
4. Under **Advanced settings**, choose **Python 3.12**, then **Deploy**.

The Streamlit app displays `templates/index.html`, `static/css/style.css` and `static/js/main.js`,
so design edits go in those files. `CLASS_NAMES` for Streamlit is in `streamlit_app.py`.
