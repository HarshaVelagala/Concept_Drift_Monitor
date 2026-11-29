# Concept Drift Monitor — Full Stack Prototype

React/Vite frontend + FastAPI CSV analysis backend.

## Windows PowerShell setup

### 1) Backend (terminal 1)
```powershell
cd Concept_Drift_Monitor\backend
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```
Test: http://127.0.0.1:8000/api/health — expected source is `csv-upload-analysis`.

### 2) Frontend (terminal 2)
```powershell
cd Concept_Drift_Monitor\frontend
npm install
npm run dev
```
Open the Vite URL printed in the terminal (typically http://localhost:5173). Vite can select 5174/5175 if earlier ports are occupied; backend CORS allows these ports.

Optional: set `VITE_API_URL` in `frontend/.env.local` to point the frontend at another API base URL. It defaults to `http://localhost:8000`. For a frontend hosted on another origin, configure the backend's comma-separated `CDM_ALLOWED_ORIGINS` environment variable with that frontend origin; the local Vite origins remain allowed.

## CSV format
Required columns: `temperature`, `vibration`, `current`, `rpm`. Common aliases are supported. CSV files are limited to 10 MB and at least 20 valid rows after cleaning.

## Analysis notes
Rows are compared in file order: the first half is the reference dataset and the second half is the recent dataset, so chronological ordering matters. PSI uses reference-derived quantile bins and heuristic thresholds. Four KS tests use Benjamini-Hochberg correction to control the false discovery rate. This is not streaming detection or a full KSWIN implementation and does not imply ESP32 or other hardware integration.

Run backend tests from `backend` with `python -m pytest`.

## Deploy on Render

The root `render.yaml` defines a single Docker web service. Render builds the Vite frontend into the image and FastAPI serves it from the same origin as the API. Connect this GitHub repository in Render, choose **New Blueprint Instance**, and select `render.yaml`. The service uses the free plan in Singapore and checks `/api/health` after deploy. The app stores no uploaded CSV files.
