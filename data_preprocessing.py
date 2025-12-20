import os
import numpy as np
import cv2
import dlib
import joblib
import json
import matplotlib.pyplot as plt
from skimage.feature import hog
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, classification_report
)
from sklearn.decomposition import PCA
import time

# ─────────────────────────────────────────────────────────────────────────────
# Paths & constants
# ─────────────────────────────────────────────────────────────────────────────
DATASET_PATH      = "D:/PROJECTS/AutismDataset/AutismDataset/augmented"
CATEGORIES        = ["Autistic", "Non_Autistic"]

HOG_FEATURE_LENGTH = 3780
LANDMARK_FEATURES  = 136
PCA_COMPONENTS     = 500       # ← Increase or set None to skip PCA

# ─────────────────────────────────────────────────────────────────────────────
# dlib face detector & landmark predictor
# ─────────────────────────────────────────────────────────────────────────────
detector  = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# ─────────────────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────────────────
def extract_hog_features(image: np.ndarray) -> np.ndarray:
    vec = hog(image, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
              visualize=False, feature_vector=True)
    if len(vec) < HOG_FEATURE_LENGTH:
        vec = np.pad(vec, (0, HOG_FEATURE_LENGTH - len(vec)))
    else:
        vec = vec[:HOG_FEATURE_LENGTH]
    return vec.astype(np.float64)

def extract_landmark_features(img_gray: np.ndarray, face_rect) -> np.ndarray:
    shape = predictor(img_gray, face_rect)
    pts = np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)], dtype=np.float64)
    x_min, y_min = np.min(pts, axis=0)
    x_max, y_max = np.max(pts, axis=0)
    w, h = x_max - x_min, y_max - y_min
    if w == 0 or h == 0:
        return pts.flatten()
    normalized = (pts - [x_min, y_min]) / [w, h]
    return normalized.flatten()

def preprocess_image(path: str):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        print(f"❌ Could not read / empty: {path}")
        return None

    faces = detector(img)
    if faces:
        face = faces[0]
        x, y, w, h = face.left(), face.top(), face.width(), face.height()
        x = max(0, x)
        y = max(0, y)
        x2 = min(x + w, img.shape[1])
        y2 = min(y + h, img.shape[0])
        w = x2 - x
        h = y2 - y

        if w > 10 and h > 10:
            face_img = img[y:y+h, x:x+w]
            if face_img.size > 0:
                landmarks = extract_landmark_features(face_img, face)
            else:
                return None
        else:
            return None
    else:
        face_img = img
        landmarks = np.zeros(LANDMARK_FEATURES)

    try:
        face_img = cv2.resize(face_img, (64, 128))
    except cv2.error:
        return None

    hog_features = extract_hog_features(face_img)
    return hog_features, landmarks

def load_dataset():
    hog_features, landmarks, labels = [], [], []
    for label, category in enumerate(CATEGORIES):
        folder = os.path.join(DATASET_PATH, category)
        print(f"\n🔍 Processing category: {category}")
        for filename in os.listdir(folder):
            path = os.path.join(folder, filename)
            print(f"➡️  Processing: {filename}", end=" ... ")

            res = preprocess_image(path)
            if res is not None:
                hog_vec, lm_vec = res
                hog_features.append(hog_vec)
                landmarks.append(lm_vec)
                labels.append(label)
                print("✅ Accepted")
            else:
                print("❌ Rejected")
    return np.array(hog_features), np.array(landmarks), np.array(labels)


# ─────────────────────────────────────────────────────────────────────────────
# Load and prepare dataset
# ─────────────────────────────────────────────────────────────────────────────
hog_data, lm_data, y = load_dataset()
print(f"✅ Loaded {len(y)} usable samples.")

# ─────────────────────────────────────────────────────────────────────────────
# Apply PCA (optional)
# ─────────────────────────────────────────────────────────────────────────────
if PCA_COMPONENTS:
    print("📉 Running PCA on HOG …")
    start = time.time()
    pca = PCA(n_components=PCA_COMPONENTS, svd_solver='randomized', random_state=42).fit(hog_data)
    hog_reduced = pca.transform(hog_data)
    print(f"✅ PCA done in {time.time() - start:.2f} seconds")
else:
    print("⚠️ Skipping PCA – using raw HOG")
    hog_reduced = hog_data
    pca = None

X = np.hstack((hog_reduced, lm_data))
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ─────────────────────────────────────────────────────────────────────────────
# Train Random Forest with Grid Search
# ─────────────────────────────────────────────────────────────────────────────

param_dist = {
    "n_estimators": randint(50, 200),
    "max_depth": randint(5, 20)
}

search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_distributions=param_dist,
    n_iter=10,         # Try only 10 combinations (customizable)
    cv=3,
    n_jobs=-1,
    random_state=42
)
search.fit(X_train, y_train)
clf = search.best_estimator_
print("🎯 Best parameters:", search.best_estimator_)

# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────
y_pred   = clf.predict(X_test)
y_proba  = clf.predict_proba(X_test)[:, 1]

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)

print("\n✅ Training done")
print(f"Accuracy : {accuracy :.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall   :.4f}")
print(f"F1 Score : {f1       :.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# Visualisations
# ─────────────────────────────────────────────────────────────────────────────
# Compute feature importances
importances = clf.feature_importances_

# Labels for features
hog_labels = [f"hog_{i}" for i in range(hog_reduced.shape[1])]
landmark_labels = [f"landmark_{i}" for i in range(LANDMARK_FEATURES)]
feat_labels = hog_labels + landmark_labels

# Plot feature importances without x-tick labels
plt.figure(figsize=(14, 6))
plt.bar(range(len(importances)), importances)
plt.xlabel("Feature Index")
plt.ylabel("Importance")
plt.title("Random Forest Feature Importances")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

# Optionally: Save the feature names to a file for reference
with open("feature_labels.txt", "w") as f:
    for i, label in enumerate(feat_labels):
        f.write(f"{i}: {label}\n")

# OR just print them in the console
print("\n📋 Feature Index Mapping:")
for i, label in enumerate(feat_labels):
    print(f"{i}: {label}")


ConfusionMatrixDisplay.from_estimator(
    clf, X_test, y_test,
    display_labels=["Non-Autistic", "Autistic"],
    cmap="Blues", values_format="d"
)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_curve.png")
plt.close()

report_dict = classification_report(
    y_test, y_pred,
    target_names=["Non-Autistic", "Autistic"],
    output_dict=True
)
with open("classification_report.json", "w") as fp:
    json.dump(report_dict, fp, indent=2)

# ─────────────────────────────────────────────────────────────────────────────
# Save artifacts
# ─────────────────────────────────────────────────────────────────────────────
joblib.dump(clf, "rf_model_dlib.pkl")
if pca:
    joblib.dump(pca, "pca_model.pkl")

with open("metrics.json", "w") as fp:
    json.dump({
        "accuracy" : accuracy,
        "precision": precision,
        "recall"   : recall,
        "f1_score" : f1,
        "roc_auc"  : roc_auc
    }, fp, indent=2)

print("\n💾 Artifacts saved:")
print("  • rf_model_dlib.pkl")
if pca:
    print("  • pca_model.pkl")
print("  • metrics.json")
print("  • classification_report.json")
print("  • feature_importance.png")
print("  • confusion_matrix.png")
print("  • roc_curve.png")
