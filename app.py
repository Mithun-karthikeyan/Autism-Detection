import streamlit as st
import numpy as np
import cv2
import dlib
import joblib
import json
import matplotlib.pyplot as plt              # 🔥 NEW (needed for ROC img fallback)
from skimage.feature import hog
from PIL import Image

# ─── Load Models ─────────────────────────────────────────────────────────────
MODEL_PATH = "rf_model_dlib.pkl"
PCA_PATH   = "pca_model.pkl"
MODEL      = joblib.load(MODEL_PATH)
PCA_MODEL  = joblib.load(PCA_PATH)

DETECTOR  = dlib.get_frontal_face_detector()
PREDICTOR = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

HOG_FEATURE_LENGTH = 3780
LANDMARK_FEATURES  = 136
PCA_COMPONENTS     = 200  # must match your training script

# ─── Feature Extraction Helpers (unchanged) ─────────────────────────────────
def extract_landmark_features(gray, face_rect):
    shape = PREDICTOR(gray, face_rect)
    coords = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)])
    return coords.flatten().astype(np.float64), coords

def compute_hog(face_img):
    face_float = face_img.astype('float32') / 255.0
    hog_vector, hog_vis = hog(
        face_float,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=True,
        feature_vector=True,
        channel_axis=None
    )
    if len(hog_vector) < HOG_FEATURE_LENGTH:
        hog_vector = np.pad(hog_vector, (0, HOG_FEATURE_LENGTH - len(hog_vector)), mode='constant')
    else:
        hog_vector = hog_vector[:HOG_FEATURE_LENGTH]
    return hog_vector.astype(np.float64), hog_vis

# ─── Streamlit Interface (original) ──────────────────────────────────────────
st.set_page_config(page_title="🔬 Autism Detection", layout="centered")
st.title("🔬 Autism Detection Using Facial Features")
st.write("Upload a frontal face image to predict autism traits using facial features.")

uploaded = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])
if uploaded:
    pil_img = Image.open(uploaded).convert("RGB")
    img_np  = np.array(pil_img)
    st.image(img_np, caption="🖼️ Original RGB Image", use_container_width=True)

    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    st.image(gray, caption="🔳 Grayscale Image", use_container_width=True, channels="GRAY")

    faces = DETECTOR(gray)
    landmark_coords = None

    if faces:
        face = faces[0]
        x, y, w, h = face.left(), face.top(), face.width(), face.height()

        boxed_img = cv2.cvtColor(gray.copy(), cv2.COLOR_GRAY2BGR)
        cv2.rectangle(boxed_img, (x, y), (x+w, y+h), (255, 0, 0), 2)
        st.image(boxed_img, caption="🔲 Face Detected", use_container_width=True)

        cropped = gray[y:y+h, x:x+w]
        st.success("✅ Face Detected")
        _, landmark_coords = extract_landmark_features(gray, face)
    else:
        st.warning("⚠ No face detected, using full image.")
        cropped = cv2.resize(gray, (64, 128))

    face_patch = cv2.resize(cropped, (64, 128))
    st.image(face_patch, caption="📏 Resized 64x128 Image", use_container_width=True, channels="GRAY")

    # Draw landmarks if detected
    if landmark_coords is not None:
        scale_x, scale_y = 64 / w, 128 / h
        standardized_landmarks = np.array([
            [(x_ - x) * scale_x, (y_ - y) * scale_y] for (x_, y_) in landmark_coords
        ]).astype(int)

        overlay = cv2.cvtColor(face_patch.copy(), cv2.COLOR_GRAY2BGR)
        for (lx, ly) in standardized_landmarks:
            cv2.circle(overlay, (lx, ly), 1, (0, 255, 0), -1)

        st.subheader("📍 Facial Landmarks on Image")
        st.image(overlay, use_container_width=True)

    # Extract features
    hog_vec, hog_img = compute_hog(face_patch)
    reduced_hog = PCA_MODEL.transform([hog_vec])[0]

    if landmark_coords is None:
        landmarks = np.zeros(LANDMARK_FEATURES)
    else:
        landmarks = landmark_coords.flatten()

    features = np.concatenate((reduced_hog, landmarks)).reshape(1, -1)

    st.subheader("📸 HOG Visualization")
    fig, ax = plt.subplots()
    ax.imshow(hog_img, cmap='gray')
    ax.axis('off')
    st.pyplot(fig)

    # Predict
    pred  = MODEL.predict(features)[0]
    label = "Autistic" if pred == 1 else "Non-Autistic"
    st.markdown(f"### 🎯 Prediction: **{label}**")

# ─── Existing Overall Metrics Block (unchanged) ──────────────────────────────
st.subheader("📊 Model Evaluation Metrics")
try:
    with open("metrics.json", "r") as f:
        metrics = json.load(f)
    st.markdown(f"""
    - **Accuracy:** `{metrics['accuracy']:.4f}`
    - **Precision:** `{metrics['precision']:.4f}`
    - **Recall:** `{metrics['recall']:.4f}`
    - **F1 Score:** `{metrics['f1_score']:.4f}`
    """)
except FileNotFoundError:
    st.warning("⚠ Evaluation metrics not found. Please train the model first.")

# ─── 🔥 NEW:  Show ROC-AUC if present ────────────────────────────────────────
if "metrics" in locals() and "roc_auc" in metrics:
    st.markdown(f"- **ROC AUC:** `{metrics['roc_auc']:.4f}`")

# ─── 🔥 NEW:  Class-wise Precision / Recall / F1 ─────────────────────────────
try:
    with open("classification_report.json", "r") as f:
        cls_rep = json.load(f)
    st.subheader("🗂️ Class-wise Metrics")
    for cls in ["Non-Autistic", "Autistic"]:
        st.markdown(f"**{cls}**")
        st.markdown(f"- Precision: `{cls_rep[cls]['precision']:.3f}`")
        st.markdown(f"- Recall   : `{cls_rep[cls]['recall']   :.3f}`")
        st.markdown(f"- F1 Score : `{cls_rep[cls]['f1-score']:.3f}`")
        st.markdown("---")
        
except FileNotFoundError:
    st.info("Class-wise metrics file not found (classification_report.json).")

# ─── 🔥 NEW:  Additional Performance Visuals ─────────────────────────────────
st.subheader("📌 Feature Importance")
st.image("feature_importance.png", use_container_width=True)

st.subheader("🔍 Confusion Matrix")
st.image("confusion_matrix.png", use_container_width=True)

st.subheader("📈 ROC Curve")
st.image("roc_curve.png", use_container_width=True)
