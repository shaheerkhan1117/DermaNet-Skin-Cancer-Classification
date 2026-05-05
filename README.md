# 🩺 DermaNet.ai | Clinical Neural Inference Engine

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0+-000000?style=flat-square&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](https://opensource.org/licenses/MIT)

**DermaNet.ai** is a professional-grade clinical diagnostic ecosystem designed for high-precision skin lesion screening. Utilizing an **EfficientNet-B0** backbone trained on **35,314 clinical images**, the platform bridges the gap between deep learning research and clinical utility through medical explainability (Grad-CAM) and a premium "Clinical OS" interface.

---

## 💎 Core Capabilities

### 🧠 Neural Diagnostic Engine
*   **7-Class Classification**: Specialized detection for Melanoma (mel), Melanocytic Nevi (nv), Basal Cell Carcinoma (bcc), Actinic Keratosis (akiec), Benign Keratosis (bkl), Vascular Lesions (vasc), and Dermatofibroma (df).
*   **Explainable AI (XAI)**: Live generation of **Grad-CAM Attention Matrices**, highlighting the exact morphological features (pigment networks, globules, vascular patterns) driving the diagnosis.
*   **Top-3 Probabilistic Distribution**: Provides a confidence-ranked differential diagnosis for complex clinical cases.

### 🏥 Clinical OS Dashboard
*   **Glassmorphism UI**: A premium, HIPAA-compliant aesthetic designed for hospital workstations and mobile tablets.
*   **Case Archive & Persistence**: Integrated **SQLite database** to store patient sessions, unique Reference IDs, and historical diagnostic audits.
*   **Clinical PDF Reporting**: One-click generation of professional clinical reports containing diagnostic summaries, risk advice, and Grad-CAM visualizations.
*   **Performance Benchmarking**: Real-time insights into model AUC (92.4%), inference latency (420ms), and training dynamics.

---

## 🛠️ Technical Architecture

### Stack
-   **Backend**: Flask (Python 3.14 compatible)
-   **Neural Engine**: TensorFlow / Keras (EfficientNet-B0)
-   **Computer Vision**: OpenCV (Heatmap processing & ImageNet normalization)
-   **Database**: SQLite3 (Persistence layer)
-   **Frontend**: ES6+ JavaScript, Vanilla CSS3 (Design Tokens System)

### Dataset Provenance
The model is trained on a multi-source augmented dataset of **35,314 images**:
1.  **ISIC 2019 Archive**: Large-scale multiclass images.
2.  **HAM10000**: The "Clinical MNIST" for dermatology.
3.  **Melanoma Hub**: High-precision oncology samples.

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/usamasikandar67/DermaNet.ai.git
cd DermaNet.ai
```

### 2. Fast Initialization
Run the specialized startup script which handles environment creation and dependency checking:
```bash
chmod +x run_app.sh
./run_app.sh
```

### 3. Manual Installation (Optional)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install flask tensorflow opencv-python Pillow numpy
python app.py
```

The application will be available at `http://localhost:5002`.

---

## 📂 Project Structure

```text
├── app.py                # Flask Backend & Inference Logic
├── skin_cancer_model.keras # Trained EfficientNet-B0 Weights
├── dermanet_v1.db        # SQLite Database (Auto-generated)
├── static/
│   ├── css/style.css     # "Clinical OS" Design System
│   ├── js/app.js         # Frontend Orchestration
│   └── images/results/   # Validation Benchmarks & EDA
└── templates/index.html  # Multi-tab Dashboard UI
```

---

## ⚖️ Clinical Disclaimer

**IMPORTANT**: DermaNet.ai is an experimental tool developed for clinical research and educational purposes. It is **NOT** a certified medical device and should **NOT** be used for self-diagnosis. All AI-generated findings must be validated by a board-certified dermatologist.

---

<div align="center">
  <p>© 2026 DermaNet Neural Research | Advancing Precision Dermatology</p>
</div>
