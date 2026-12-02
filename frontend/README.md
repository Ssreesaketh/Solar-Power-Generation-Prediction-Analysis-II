# SolarIQ – Solar Plant Management

A plain HTML, CSS and JavaScript frontend connected to the deployed SolarIQ FastAPI Random Forest service.

## Run the frontend

1. Extract the project ZIP.
2. Open `frontend/index.html` in Chrome or Edge. If the browser blocks requests from a local file, run a small local web server from the `frontend` folder:
   - `python -m http.server 5500`
   - Open `http://localhost:5500`
3. The frontend connects to `https://solariq-ml-api.onrender.com` by default. The URL is defined once at the top of `js/api.js`.
4. Open the Forecasting page and select **Run sample prediction** to request a prediction from the backend's bundled historical data. The Forecasting page uses this sample workflow only; it does not include CSV upload.

## What is real and what is not

- Model information, evaluation metrics, historical deviations and environmental association summaries are requested from the deployed API.
- The sample prediction calls `/predict/sample/{plant_id}`. It uses historical readings bundled with the backend; it is a demonstration, not live sensor data.
- The project does not currently receive live sensor telemetry, consumer demand or inverter telemetry. Do not describe these as live features.
- Historical deviations are investigation signals, not proof of equipment faults.

## Folder guide

| File or folder | Purpose |
|---|---|
| `index.html` | Page layout and script loading order |
| `css/style.css` | All visual styling |
| `js/api.js` | API URL, requests, plant IDs and prediction helpers |
| `js/app.js` | URL routing and application startup |
| `js/data.js` | Initial plant profiles and empty local lists |
| `js/state.js` | Frontend state and update functions |
| `js/ui.js`, `js/components.js` | Shared interface elements |
| `js/pages/` | One JavaScript file per page |
| `js/charts.js` | SVG chart drawing helpers |
| `backend/main.py` | Optional local proxy to the same deployed API |

## Change the API address

Open `frontend/js/api.js` and edit only this line:

```js
const API_URL = "https://solariq-ml-api.onrender.com";
```

For the optional local proxy, use `http://127.0.0.1:8000` instead.

## Important plant mapping

The trained backend supports plant IDs `4135001` and `4136001`. The starter profiles are already mapped to those IDs. A newly registered plant is not automatically assigned a trained model.
