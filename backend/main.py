from datetime import datetime
import io
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Concept Drift Monitor API", version="1.0.1")

# Vite may use 5173, 5174 or 5175 if a previous server occupies a port.
LOCAL_ORIGINS = [
    "http://localhost:5173", "http://localhost:5174", "http://localhost:5175",
    "http://127.0.0.1:5173", "http://127.0.0.1:5174", "http://127.0.0.1:5175",
]
ALLOWED_ORIGINS = list(dict.fromkeys([
    *LOCAL_ORIGINS,
    *(origin.strip() for origin in os.getenv("CDM_ALLOWED_ORIGINS", "").split(",") if origin.strip()),
]))
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_BYTES = 10 * 1024 * 1024
MIN_ROWS = 20
SENSOR_COLUMNS = ["temperature", "vibration", "current", "rpm"]
ALIASES = {
    "temperature": ["temperature", "temp", "temperature_c", "temp_c", "temperature_f", "temp_f", "temperature_celsius", "air_temperature"],
    "vibration": ["vibration", "vibration_mm_s", "vibration_mms", "vibration_velocity", "vibration_velocity_mm_s", "vib", "vib_mm_s"],
    "current": ["current", "electrical_current", "electrical_current_a", "current_a", "amps", "amperage", "motor_current", "current_amp"],
    "rpm": ["rpm", "motor_rpm", "rotational_speed", "rotation_speed", "speed_rpm", "motor_speed_rpm"],
}


def _column_key(value) -> str:
    """Normalize punctuation, whitespace, and unit decorations in CSV headers."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    # Pick one source column per sensor. Prefer a canonical header, then the
    # earliest listed alias, then the leftmost column. This avoids duplicate
    # canonical names when a file contains both (for example) temp and temperature.
    normalized = [(_column_key(column), column) for column in df.columns]
    selected = {}
    for canonical, aliases in ALIASES.items():
        priorities = [_column_key(canonical), *(_column_key(alias) for alias in aliases)]
        candidates = [(priority, index, column) for index, (key, column) in enumerate(normalized)
                      for priority, alias_key in enumerate(priorities) if key == alias_key]
        if candidates:
            selected[canonical] = min(candidates)[2]
    # Construct explicitly so duplicate aliases are discarded deterministically.
    result = pd.DataFrame(index=df.index)
    for canonical, source in selected.items():
        result[canonical] = df.iloc[:, list(df.columns).index(source)]
    return result


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)
    missing = [c for c in SENSOR_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required sensor columns: " + ", ".join(missing))
    df = df[SENSOR_COLUMNS].copy()
    for column in SENSOR_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < MIN_ROWS:
        raise ValueError(f"Need at least {MIN_ROWS} valid rows after cleaning; found {len(df)}.")
    return df.reset_index(drop=True)


def psi(reference, current, bins=10) -> float:
    reference = np.asarray(reference, dtype=float).ravel()
    current = np.asarray(current, dtype=float).ravel()
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if reference.size == 0 or current.size == 0:
        return 0.0
    if np.array_equal(reference, current) or (np.ptp(reference) == 0 and np.ptp(current) == 0 and reference[0] == current[0]):
        return 0.0
    # Quantile cut points come only from the reference data. Infinite outer
    # edges keep observations outside its range in the first/last bins.
    quantiles = np.linspace(0, 1, max(2, int(bins) + 1))[1:-1]
    interior = np.unique(np.quantile(reference, quantiles))
    edges = np.concatenate(([-np.inf], interior, [np.inf]))
    r, _ = np.histogram(reference, bins=edges)
    c, _ = np.histogram(current, bins=edges)
    # Add a small count prior so empty bins yield finite scores without
    # distorting the bin boundaries.
    smoothing = 0.5
    rp = (r + smoothing) / (len(reference) + smoothing * len(r))
    cp = (c + smoothing) / (len(current) + smoothing * len(c))
    return float(np.sum((cp - rp) * np.log(cp / rp)))


def benjamini_hochberg(p_values):
    """Return Benjamini-Hochberg adjusted p-values in original order."""
    values = np.asarray(p_values, dtype=float)
    count = len(values)
    if count == 0:
        return []
    order = np.argsort(values)
    sorted_values = values[order]
    adjusted_sorted = np.minimum(1.0, sorted_values * count / np.arange(1, count + 1))
    adjusted_sorted = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
    adjusted = np.empty(count, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def analyze(df: pd.DataFrame, alpha: float = 0.05):
    n = len(df)
    half = n // 2
    results = {}
    raw_ks_p_values = []
    for feature in SENSOR_COLUMNS:
        values = df[feature].to_numpy()
        reference, recent = values[:half], values[half:]
        score = psi(reference, recent)
        ks = ks_2samp(reference, recent, method="auto")
        raw_ks_p_values.append(float(ks.pvalue))
        psi_status = "LOW" if score < 0.1 else "MODERATE" if score < 0.25 else "HIGH"
        ks_drift = bool(ks.pvalue < alpha)
        results[feature] = {
            "psi": round(score, 5), "psi_status": psi_status,
            "ks_statistic": round(float(ks.statistic), 5),
            "ks_p_value": round(float(ks.pvalue), 8), "ks_drift": ks_drift,
            "drift_signal": bool(score >= 0.25 or ks_drift),
            "reference_mean": round(float(np.mean(reference)), 4),
            "recent_mean": round(float(np.mean(recent)), 4),
            "reference_std": round(float(np.std(reference)), 4),
            "recent_std": round(float(np.std(recent)), 4),
        }
    adjusted = benjamini_hochberg(raw_ks_p_values)
    for (name, value), adjusted_p in zip(results.items(), adjusted):
        value["ks_adjusted_p_value"] = round(float(adjusted_p), 8)
        value["ks_drift"] = bool(adjusted_p < alpha)
        value["drift_signal"] = bool(value["psi"] >= 0.25 or value["ks_drift"])
    detected = [name for name, value in results.items() if value["drift_signal"]]
    return {
        "rows_analyzed": n, "split_index": half, "alpha": alpha,
        "overall": "DRIFT DETECTED" if detected else "NORMAL",
        "affected_features": detected, "features": results,
        "ks_correction": "Benjamini-Hochberg false discovery rate (FDR) correction across the four feature tests",
        "note": "Rows are split in file order: first half is the reference and second half is recent. Row ordering matters. PSI thresholds are heuristic. The KS test is a two-sample comparison, not streaming KSWIN.",
    }


@app.get("/api/health")
def health():
    return {"status": "ok", "source": "csv-upload-analysis"}


@app.get("/api/dashboard")
def dashboard():
    return {
        "timestamp": datetime.now().isoformat(), "source": "DEMO",
        "system_status": "READY", "baseline_samples": "CSV analysis",
        "metrics": {c: {"value": "--", "unit": u} for c, u in [
            ("temperature", "°C"), ("vibration", "mm/s"), ("current", "A"), ("rpm", "RPM")
        ]},
        "conditions": {"fire_sensor": "NOT CONNECTED", "temperature_safety": "CSV ONLY", "motor_state": "NOT CONNECTED", "baseline": "UPLOAD CSV"},
        "drift": {"overall": "WAITING FOR CSV", "detectors": {"PSI": "READY", "KS": "READY"}, "last_event": "Upload a dataset to analyze"},
        "baseline": {c: "--" for c in SENSOR_COLUMNS},
    }


async def process_upload(file: UploadFile):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")
    raw = await file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="CSV exceeds 10 MB limit.")
    try:
        original = pd.read_csv(io.BytesIO(raw))
        if original.empty:
            raise ValueError("The CSV is empty.")
        df = clean_frame(original)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    preview = df.head(8).to_dict(orient="records")
    summary = {
        c: {"min": round(float(df[c].min()), 4), "max": round(float(df[c].max()), 4),
            "mean": round(float(df[c].mean()), 4), "std": round(float(df[c].std()), 4)}
        for c in SENSOR_COLUMNS
    }
    return {
        "filename": file.filename, "raw_rows": len(original), "valid_rows": len(df),
        "invalid_rows": len(original) - len(df), "columns": list(df.columns),
        "preview": preview, "summary": summary, "analysis": analyze(df),
    }


@app.post("/api/upload")
async def upload_csv(file: UploadFile = File(...)):
    return await process_upload(file)


@app.post("/api/analyze")
async def analyze_csv(file: UploadFile = File(...)):
    return await process_upload(file)


# In production the Docker image includes the built Vite app, served from this
# same origin so browser requests to /api need no cross-origin configuration.
FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
FRONTEND_INDEX = FRONTEND_DIST / "index.html"
if FRONTEND_INDEX.is_file():
    assets = FRONTEND_DIST / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="frontend-assets")

    @app.get("/", include_in_schema=False)
    async def frontend_index():
        return FileResponse(FRONTEND_INDEX)
