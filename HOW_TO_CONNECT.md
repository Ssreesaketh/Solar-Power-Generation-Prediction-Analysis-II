# SolarIQ – quick start

1. Extract `SolarIQ_ML_Integrated_Edition.zip`.
2. Open `frontend/index.html` in Chrome or Edge. If local-file requests are blocked, run `python -m http.server 5500` from the `frontend` folder and visit `http://localhost:5500`.
3. The frontend is configured for `https://solariq-ml-api.onrender.com`.
4. Check `/health` and `/docs` on the Render API.
5. Open Forecasting and click **Run sample prediction** to demonstrate the Random Forest endpoint with bundled historical data.
6. Read `frontend/EXPLAIN.md` for the viva explanation and `LIVE_CODING.md` for small code changes.

Important: this is a historical-data sample prediction, not live sensor forecasting. Live prediction requires 97 consecutive real readings from a sensor or data feed.
