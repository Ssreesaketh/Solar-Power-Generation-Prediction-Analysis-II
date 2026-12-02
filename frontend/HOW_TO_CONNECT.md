# Connecting SolarIQ to the deployed ML API

The frontend is already configured to use the deployed API:

`https://solariq-ml-api.onrender.com`

## Verify the service

Open these addresses in a browser:

- `/health` – should report `status: healthy` and `model_loaded: true`.
- `/model-info` – model name and forecast horizon.
- `/docs` – interactive FastAPI documentation.

If the service is asleep on Render's free tier, allow it time to wake up and retry.

## Test from the frontend

1. Open `index.html` through a browser or local web server.
2. Check the Dashboard API connection status.
3. Open Forecasting and check the MAE, RMSE, R² and sMAPE values.
4. Click **Run sample prediction**. The result is based on the backend's bundled historical data, not live sensors.
5. Open browser Developer Tools (F12) → Console and Network if a request fails.

## Prediction data source

The Forecasting page currently offers the backend sample-prediction workflow only. It uses historical readings bundled with the deployed backend and is not live sensor data. The backend also exposes `POST /predict` for a future integration with a real data source, but the current Forecasting page does not provide CSV upload.

## Optional local proxy

The `backend/` folder contains a lightweight proxy, not a second ML model. To run it:

```bash
cd backend
python -m venv venv
# Windows: venv\\Scripts\\activate
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Then change `API_URL` in `frontend/js/api.js` to `http://127.0.0.1:8000`. Change it back to the Render URL when using the deployed API directly.
