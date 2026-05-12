#!/bin/bash

# DermScan AI - Fast Startup Script
# This version prioritizes getting the app running quickly in MOCK mode.

echo "🚀 Starting DermScan AI Setup..."

# Check if .venv exists
if [ -d ".venv" ]; then
    echo "✅ Virtual environment found."
    source .venv/bin/activate
else
    echo "⚠️  Virtual environment not found. Creating one..."
    python3 -m venv .venv
    source .venv/bin/activate
fi

# Install core requirements (Small & Fast)
echo "📦 Installing core dependencies..."
pip install flask Pillow --quiet

# Optional ML dependencies (Large & Slow)
# We use --only-binary :all: to avoid building from source on new Python versions
echo "📦 Attempting to find ML binaries (will skip if not available for Python 3.14)..."
pip install numpy opencv-python tensorflow --only-binary :all: --quiet 2>/dev/null

# Check what we managed to install
CORE_OK=$(python3 -c "import flask, PIL; print('OK')" 2>/dev/null)
ML_OK=$(python3 -c "import numpy, tensorflow, cv2; print('OK')" 2>/dev/null)

if [ "$CORE_OK" == "OK" ]; then
    echo "✅ Core dependencies ready."
    if [ "$ML_OK" == "OK" ]; then
        echo "✅ ML dependencies (TensorFlow/OpenCV) are available."
    else
        echo "💡 Note: ML binaries not found for this Python version. Running in MOCK mode."
        echo "   (This is normal for very new Python versions like 3.14)"
    fi
else
    echo "❌ Failed to install core dependencies. Please check your internet connection."
    exit 1
fi

echo "🌐 Starting the web server on http://localhost:5002"
python3 app.py
