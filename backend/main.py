"""Optional local proxy for the deployed SolarIQ ML API.

This service does not load a second model or require local model/data files.
It forwards the same endpoints used by the frontend to the deployed Render API.
Run from this folder: uvicorn main:app --reload
"""
from typing import Any
import os
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

REMOTE_API = os.getenv("SOLARIQ_API_URL", "https://solariq-ml-api.onrender.com").rstrip("/")
app = FastAPI(title="SolarIQ API Proxy", description="Local proxy for the deployed SolarIQ Random Forest API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

async def forward(method: str, path: str, params: dict | None = None, payload: Any = None):
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.request(method, REMOTE_API + path, params=params, json=payload)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach deployed SolarIQ API: {exc}") from exc
    try:
        data = response.json()
    except ValueError:
        data = {"detail": response.text}
    if response.is_error:
        detail = data.get("detail", data) if isinstance(data, dict) else data
        raise HTTPException(status_code=response.status_code, detail=detail)
    return data

@app.get("/")
async def root():
    return {"service": "SolarIQ local proxy", "remote_api": REMOTE_API, "docs": "/docs"}

@app.get("/health")
async def health():
    return await forward("GET", "/health")

@app.get("/model-info")
async def model_info():
    return await forward("GET", "/model-info")

@app.get("/metrics")
async def metrics():
    return await forward("GET", "/metrics")

@app.get("/anomalies")
async def anomalies(request: Request):
    return await forward("GET", "/anomalies", dict(request.query_params))

@app.get("/analysis/deviations")
async def deviations():
    return await forward("GET", "/analysis/deviations")

@app.get("/analysis/associations")
async def associations():
    return await forward("GET", "/analysis/associations")

@app.get("/predict/sample/{plant_id}")
async def sample_prediction(plant_id: int):
    return await forward("GET", f"/predict/sample/{plant_id}")

@app.post("/predict")
async def predict(payload: dict):
    return await forward("POST", "/predict", payload=payload)
