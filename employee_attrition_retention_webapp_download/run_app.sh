#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
#  HR Attrition & Retention — Streamlit App Launcher
#  Place this script in the same folder as streamlit_app.py
# ─────────────────────────────────────────────────────────────────────────────

echo "📦 Installing dependencies..."
pip install -r requirements_streamlit.txt

echo ""
echo "🚀 Starting Streamlit app..."
echo "   Open your browser at: http://localhost:8501"
echo ""

streamlit run streamlit_app.py --server.port 8501 --server.headless false
