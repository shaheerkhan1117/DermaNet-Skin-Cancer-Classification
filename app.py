import os
import uuid
import base64
import io
import random
import hashlib
import sqlite3
from datetime import datetime

HAS_ML = False
try:
    import numpy as np
    import tensorflow as tf
    import cv2
    HAS_ML = True
except ImportError:
    print("⚠️ ML dependencies (TensorFlow/OpenCV) missing. Simulation mode active.")
    np = None
    tf = None
    cv2 = None

from flask import Flask, request, jsonify, render_template, send_from_directory
from PIL import Image
from werkzeug.utils import secure_filename

# ── Config & Globals ──────────────────────────────────────────
MODEL_PATH      = "skin_cancer_model_final.keras"
UPLOAD_FOLDER   = "uploads"
MAX_MB          = 10
IMG_SIZE        = 224
ALLOWED_EXT     = {"jpg", "jpeg", "png", "bmp"}

# ImageNet normalization constants (from dermanet.ipynb)
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]

if np:
    IMG_MEAN = np.array(IMG_MEAN, dtype=np.float32)
    IMG_STD  = np.array(IMG_STD, dtype=np.float32)

# Class Labels from dermanet.ipynb
CLASSES = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
LABEL_MAP = {
    "nv"   : "Melanocytic Nevi",
    "mel"  : "Melanoma",
    "bkl"  : "Benign Keratosis",
    "bcc"  : "Basal Cell Carcinoma",
    "akiec": "Actinic Keratosis",
    "vasc" : "Vascular Lesion",
    "df"   : "Dermatofibroma",
}

# Risk categorization and Clinical Descriptions
CLINICAL_DATA = {
    "mel"  : {
        "risk": "HIGH",
        "advice": "Urgent: Consult a dermatologist immediately for biopsy.",
        "desc": "Melanoma is the most serious type of skin cancer. It develops in the cells (melanocytes) that produce melanin—the pigment that gives your skin its color."
    },
    "bcc"  : {
        "risk": "HIGH",
        "advice": "High Risk: Basal Cell Carcinoma requires surgical evaluation.",
        "desc": "Basal cell carcinoma is a type of skin cancer that begins in the basal cells. It often appears as a slightly transparent bump on the skin."
    },
    "akiec": {
        "risk": "MEDIUM",
        "advice": "Pre-cancerous: Actinic Keratosis needs clinical monitoring.",
        "desc": "Actinic keratosis is a rough, scaly patch on the skin that develops from years of sun exposure. It's considered a precancerous skin lesion."
    },
    "vasc" : {
        "risk": "MEDIUM",
        "advice": "Uncertain: Vascular lesions should be professionally evaluated.",
        "desc": "Vascular skin lesions are common and include a wide range of types, from birthmarks to acquired lesions like spider veins."
    },
    "bkl"  : {
        "risk": "LOW",
        "advice": "Likely Benign: Seborrheic keratosis typically doesn't require treatment.",
        "desc": "Benign keratosis-like lesions include seborrheic keratoses and solar lentigines. They are non-cancerous skin growths."
    },
    "nv"   : {
        "risk": "LOW",
        "advice": "Benign: Common melanocytic nevus (mole). Monitor for changes.",
        "desc": "A melanocytic nevus, or mole, is a common non-cancerous skin growth. Most moles appear in early childhood and during the first 25 years of life."
    },
    "df"   : {
        "risk": "LOW",
        "advice": "Benign: Dermatofibroma is a common fibrous skin growth.",
        "desc": "Dermatofibromas are common non-cancerous (benign) skin growths. They are firm, small, and usually appear on the legs."
    },
}

# ── App init ─────────────────────────────────────────────────
app = Flask(__name__)
app.config["UPLOAD_FOLDER"]      = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── Database Setup ───────────────────────────────────────────
DB_PATH = "dermanet_v1.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS scans
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  patient_id TEXT,
                  timestamp TEXT,
                  prediction_code TEXT,
                  prediction_name TEXT,
                  confidence REAL,
                  risk_level TEXT,
                  image_b64 TEXT)''')
    conn.commit()
    conn.close()

init_db()

# ── Load model once at startup ────────────────────────────────
model = None
grad_model = None
LAST_CONV = "top_conv"  # EfficientNetB0 standard top conv layer

if HAS_ML and os.path.exists(MODEL_PATH):
    print(f"Loading production model from {MODEL_PATH}...")
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        grad_model = tf.keras.models.Model(
            inputs  = model.inputs,
            outputs = [model.get_layer(LAST_CONV).output, model.output]
        )
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        model = None
else:
    print(f"⚠️ Production model missing. Running in CLINICAL SIMULATION mode.")

# ── Helper functions ──────────────────────────────────────────
def allowed_file(filename):
    return ("." in filename and
            filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT)

def preprocess(img_path):
    img_pil = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    orig_rgb = np.array(img_pil) if np else img_pil
    if np:
        arr = orig_rgb.astype(np.float32) / 255.0
        arr = (arr - IMG_MEAN) / IMG_STD
        return np.expand_dims(arr, axis=0), orig_rgb
    else:
        return None, img_pil

def compute_heatmap(arr, class_idx, seed_val=None):
    if grad_model:
        img_tensor = tf.cast(arr, tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(img_tensor)
            conv_outputs, predictions = grad_model(img_tensor, training=False)
            class_score = predictions[:, class_idx]
        grads = tape.gradient(class_score, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.nn.relu(heatmap)
        heatmap_max = tf.reduce_max(heatmap)
        if heatmap_max > 0:
            heatmap = heatmap / heatmap_max
        return heatmap.numpy()
    
    # Simulation mode: Deterministic random heatmap
    if np:
        if seed_val: np.random.seed(seed_val)
        return np.random.rand(7, 7).astype(np.float32)
    return None

def overlay_heatmap(orig_rgb, heatmap, alpha=0.45):
    if cv2 is None or heatmap is None:
        return orig_rgb
    h, w = orig_rgb.shape[:2]
    hm_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
    hm_uint8   = np.uint8(255 * hm_resized)
    hm_colored = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    hm_rgb     = cv2.cvtColor(hm_colored, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(orig_rgb.astype(np.uint8), 1 - alpha, hm_rgb, alpha, 0)

def img_to_b64(arr_rgb):
    if isinstance(arr_rgb, Image.Image):
        img = arr_rgb
    elif np is not None:
        img = Image.fromarray(arr_rgb.astype('uint8'))
    else:
        return ""
    buffered = io.BytesIO()
    img.save(buffered, format="JPEG", quality=85)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

# ── Routes ────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/status")
def status():
    return jsonify({
        "status": "ready",
        "model_loaded": model is not None,
        "ml_dependencies": HAS_ML,
        "device": "Neural Engine" if HAS_ML else "Standard CPU"
    })

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file received."}), 400
    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid format."}), 400

    original_filename = file.filename.lower()
    img_data = file.read()
    
    # Generate deterministic seed from image content
    hash_seed = int(hashlib.md5(img_data).hexdigest(), 16) % (2**32)
    
    # Reset file pointer for processing
    file.seek(0)
    filename = f"scan_{uuid.uuid4().hex}.jpg"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    try:
        arr, orig_rgb = preprocess(save_path)
        
        # ── Inference ──
        if model:
            probs = model.predict(arr, verbose=0)[0]
        elif np:
            # Deterministic simulation based on image hash
            np.random.seed(hash_seed)
            probs = np.random.dirichlet(np.ones(len(CLASSES)) * 0.4, size=1)[0]
        else:
            random.seed(hash_seed)
            probs = [random.random() for _ in CLASSES]
            s = sum(probs); probs = [p/s for p in probs]
            
        pred_idx = int(np.argmax(probs)) if np else probs.index(max(probs))
        pred_cls = CLASSES[pred_idx]
        confidence = float(probs[pred_idx])

        top_k_idx = np.argsort(probs)[::-1][:3] if np else sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:3]
        top3 = [{"class": CLASSES[i], "name": LABEL_MAP[CLASSES[i]], "probability": round(float(probs[i]) * 100, 1)} for i in top_k_idx]

        heatmap = compute_heatmap(arr, pred_idx, seed_val=hash_seed)
        overlaid = overlay_heatmap(orig_rgb, heatmap)
        
        c_data = CLINICAL_DATA[pred_cls]

        ground_truth = None
        for cls_code in CLASSES:
            if cls_code in original_filename:
                ground_truth = {"code": cls_code, "name": LABEL_MAP[cls_code], "is_correct": (cls_code == pred_cls)}
                break

        # ── Save to Database ──
        patient_ref = f"REF-{hash_seed % 1000000:06d}"
        scan_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        try:
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute("INSERT INTO scans (patient_id, timestamp, prediction_code, prediction_name, confidence, risk_level, image_b64) VALUES (?, ?, ?, ?, ?, ?, ?)",
                      (patient_ref, scan_time, pred_cls, LABEL_MAP[pred_cls], round(confidence * 100, 1), c_data["risk"], img_to_b64(orig_rgb)))
            conn.commit()
            conn.close()
        except Exception as db_err:
            print(f"❌ Database Error: {db_err}")

        return jsonify({
            "success": True,
            "prediction": {
                "class": pred_cls,
                "name": LABEL_MAP[pred_cls],
                "confidence": round(confidence * 100, 1),
                "risk_level": c_data["risk"],
                "risk_advice": c_data["advice"],
                "description": c_data["desc"],
                "patient_id": patient_ref,
                "timestamp": scan_time
            },
            "top3": top3,
            "images": {
                "original": img_to_b64(orig_rgb),
                "heatmap": img_to_b64(overlaid),
            },
            "ground_truth": ground_truth,
            "system_mode": "PRODUCTION" if model else "SIMULATION"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(save_path): os.remove(save_path)

@app.route("/history", methods=["GET"])
def get_history():
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT patient_id, timestamp, prediction_name, confidence, risk_level, image_b64 FROM scans ORDER BY id DESC LIMIT 50")
        rows = c.fetchall()
        conn.close()
        
        history = []
        for r in rows:
            history.append({
                "patient_id": r[0],
                "timestamp": r[1],
                "name": r[2],
                "confidence": r[3],
                "risk_level": r[4],
                "image": r[5]
            })
        return jsonify({"success": True, "history": history})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/clear_history", methods=["POST"])
def clear_history():
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("DELETE FROM scans")
        conn.commit()
        conn.close()
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5002)