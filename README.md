# NEMESIS — Multi-Camera Vehicle Tracker (Part 1 Prototype)

Working Streamlit prototype covering **50%** of the Team NEMESIS synopsis:
- Clean web dashboard with **Upload Your Videos** mode & **Sample Demo Mode**
- Real **YOLOv8n** vehicle detection & sharpest-frame extraction
- Dedicated **YOLOv8 License Plate Detector** (`models/license_plate_detector.pt`)
- Real **EasyOCR** partial/full number plate reading with confidence scores
- Cross-camera matching using **Levenshtein plate similarity + HSV color matching**
- `Cam 1 → Cam 2` route visualization

## How to Run Locally (Windows PowerShell)

No need to run `Activate.ps1` (Windows blocks it by default). Run Streamlit directly from `.venv`:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Free Cloud Deployment

### Option A — Hugging Face Spaces (Recommended, 16 GB Free RAM)
1. Go to https://huggingface.co/new-space
2. Pick **Space SDK: Docker** (Blank template), **Hardware: CPU basic (free)**, and create the Space.
3. Upload/connect this GitHub repo (`https://github.com/tatva130/ANPR--NEMESIS-`) — the included `Dockerfile` builds and launches on port `7860` automatically.

### Option B — Streamlit Community Cloud (Fastest Setup)
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Select repo **`tatva130/ANPR--NEMESIS-`**, branch **`main`**, main file **`app.py`**.
3. Pick **Python 3.11** under Advanced settings and click **Deploy**.  
   *(Uses `requirements.txt` and `packages.txt` automatically. Note: free tier has lower RAM than Hugging Face Spaces.)*

### Connecting a `.com` Domain
Buy a `.com` domain (e.g., Cloudflare Registrar, Namecheap, or GoDaddy) and set up **URL Forwarding / Redirect** to your live Space or Streamlit URL.

## Project Structure

- `app.py` — Streamlit web dashboard
- `core/pipeline.py` — YOLOv8 vehicle + plate detector, EasyOCR, HSV color & 2-camera matcher
- `models/license_plate_detector.pt` — Pre-trained YOLOv8 license plate detector
- `sample_data/` — Built-in sample traffic clips for Sample Demo Mode
- `requirements.txt` — Combined UI + CPU-only AI dependencies
- `packages.txt` — Linux system libraries for OpenCV
- `Dockerfile` — Ready for Hugging Face Spaces / Render / Railway
