# Mudra Detection

This project provides a FastAPI-based API that uses a PyTorch EfficientNet B4 model to detect hand mudras from images.

Quick start (uses the project's `.venv`):

1. Create a virtual environment (already created by the helper in this repo):

   . .venv/bin/activate

2. Install requirements (if not already installed):

   python -m pip install -r requirements.txt

3. Start the API server (development mode):

   # from project root

   . .venv/bin/activate
   python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000

Endpoints:

- GET /health — health check
- POST /predict — upload an image file to get a predicted mudra and confidence

Notes:

- The model weights file `mudra_Model_35.pth` must be present in the project root.
- If you want a runnable helper script, use `./run.sh` (make it executable if needed: `chmod +x run.sh`).
