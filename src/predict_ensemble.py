from pathlib import Path
import numpy as np
import json

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image

from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess

# =========================
# CONFIG
# =========================

BASE_DIR = Path(__file__).resolve().parents[1]   # HAM10000/
RESULTS_DIR = BASE_DIR / "results"
MODEL_DIR = RESULTS_DIR / "models"

IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.90   # below this → Unknown / Not confident

# Model paths
RESNET_PATH = MODEL_DIR / "resnet50_ham10000.keras"
EFFB0_PATH = MODEL_DIR / "efficientnet_b0_ham10000.keras"
EFFB3_PATH = MODEL_DIR / "efficientnet_b3_ham10000.keras"
MOBILENET_PATH = MODEL_DIR / "mobilenet_v2_ham10000.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"


# =========================
# LOAD MODELS
# =========================

def load_models():
    print("Loading models...")
    # Check files exist first
    missing = [p for p in (RESNET_PATH, EFFB0_PATH, EFFB3_PATH, MOBILENET_PATH, CLASS_NAMES_PATH) if not p.exists()]
    if missing:
        print("❌ Missing files:")
        for m in missing:
            print("  -", m)
        raise FileNotFoundError("One or more model/class files are missing. See list above.")

    try:
        resnet = keras.models.load_model(RESNET_PATH)
        effb0 = keras.models.load_model(EFFB0_PATH)
        effb3 = keras.models.load_model(EFFB3_PATH)
        mobilenet = keras.models.load_model(MOBILENET_PATH)
    except Exception as e:
        print("❌ Error loading models:", e)
        raise

    with open(CLASS_NAMES_PATH, "r") as f:
        class_names = json.load(f)

    # Validate model output sizes match class names
    expected = len(class_names)
    for name, m in ("resnet", resnet), ("effb0", effb0), ("effb3", effb3), ("mobilenet", mobilenet):
        try:
            out = m.output_shape
            if out is None or out[-1] != expected:
                print(f"❌ Model output mismatch for {name}: model outputs {out}, expected {expected}")
                raise ValueError("Model output size does not match class names length")
        except Exception:
            # If model has multiple outputs or unknown shape, raise to surface the issue
            print(f"❌ Unable to verify output shape for {name}")
            raise

    print("✅ All models loaded and validated successfully")
    return resnet, effb0, effb3, mobilenet, class_names


# =========================
# IMAGE LOADING
# =========================

def load_image(img_path):
    # Force RGB and float32, return batch dimension
    img = image.load_img(img_path, target_size=IMG_SIZE, color_mode="rgb")
    x = image.img_to_array(img).astype("float32")
    x = np.expand_dims(x, axis=0)
    return x


# =========================
# ENSEMBLE PREDICTION
# =========================

def predict_ensemble(img_path: str, confidence_threshold: float = CONFIDENCE_THRESHOLD):
    img_path = Path(img_path)
    if not img_path.exists():
        print("❌ Image not found:", img_path)
        return

    print(f"\n🔍 Predicting for: {img_path.name}\n")

    # Load models
    resnet, effb0, effb3, mobilenet, class_names = load_models()

    # Load image
    x = load_image(img_path)

    # =========================
    # MODEL PREDICTIONS
    # =========================

    preds_resnet = resnet.predict(resnet_preprocess(x.copy()), verbose=0)[0]
    preds_effb0 = effb0.predict(effnet_preprocess(x.copy()), verbose=0)[0]
    preds_effb3 = effb3.predict(effnet_preprocess(x.copy()), verbose=0)[0]
    preds_mobilenet = mobilenet.predict(mobilenet_preprocess(x.copy()), verbose=0)[0]

    # =========================
    # SOFT VOTING (AVERAGE)
    # =========================

    ensemble_probs = (
        preds_resnet +
        preds_effb0 +
        preds_effb3 +
        preds_mobilenet
    ) / 4.0

    pred_idx = int(np.argmax(ensemble_probs))
    pred_class = class_names[pred_idx]
    confidence = float(ensemble_probs[pred_idx])

    # =========================
    # PRINT RESULTS
    # =========================

    print("📊 Ensemble Class Probabilities:")
    for i, cls in enumerate(class_names):
        print(f"  {cls}: {ensemble_probs[i]:.4f}")

    print(f"\n🎯 FINAL ENSEMBLE PREDICTION: {pred_class}")
    print(f"📈 Confidence: {confidence:.2f}")

    # =========================
    # CONFIDENCE CHECK
    # =========================

    if confidence < confidence_threshold:
        print("\n⚠️ LOW CONFIDENCE WARNING")
        print("👉 The image may not show a clear dermatoscopic skin lesion.")
        print("👉 It could be normal skin or a non-skin image.")
        return

    # =========================
    # DISCLAIMER
    # =========================

    print("\n📌 Disclaimer:")
    print("This result is for educational and research purposes only.")
    print("It is NOT a medical diagnosis.")
    print("Please consult a dermatologist for professional advice.\n")


# =========================
# MAIN
# =========================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Predict lesion class with ensemble models")
    parser.add_argument("image", nargs="?", help="Path to image file to predict")
    parser.add_argument("--threshold", "-t", type=float, default=CONFIDENCE_THRESHOLD,
                        help="Confidence threshold (default: %(default)s)")
    args = parser.parse_args()

    if not args.image:
        print("Usage: python src/predict_ensemble.py /path/to/image.jpg")
    else:
        try:
            predict_ensemble(args.image, confidence_threshold=args.threshold)
        except Exception as e:
            print("Prediction failed:", e)
