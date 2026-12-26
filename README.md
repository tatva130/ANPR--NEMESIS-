# NEMESIS — Multi-Camera Vehicle Tracker (Part 1 Prototype)

Working Streamlit prototype covering **50%** of the Team NEMESIS synopsis:
- Clean web dashboard to upload **2 camera footages**
- Real **YOLOv8n** vehicle detection & sharpest-frame extraction
- Real **EasyOCR** partial/full number plate reading with confidence scores
- Cross-camera matching using **Levenshtein plate similarity + HSV color matching** (with color-only fallback when plates are unreadable)
- `Cam 1 → Cam 2` route visualization + **Sample Demo Mode** for instant presentations

## How to Run (Windows PowerShell)

No need to run `Activate.ps1` (Windows blocks it by default). Run Streamlit directly from `.venv`:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`.

*(First time you click **Track Vehicle Across Cameras** in upload mode, YOLOv8n ~6 MB and EasyOCR ~100 MB download automatically once.)*

## Project Structure

- `app.py` — Streamlit web dashboard (Steps 3–5)
- `core/pipeline.py` — Real YOLOv8 + EasyOCR + HSV color + 2-camera matcher
- `core/demo_data.py` — Built-in synthetic CCTV demo scenario
- `sample_data/` — Put your 2 short `.mp4` traffic clips here
- `requirements.txt` — UI packages
- `requirements-ai.txt` — AI packages (`opencv-python-headless`, `torch`, `torchvision`, `ultralytics`, `easyocr`)
