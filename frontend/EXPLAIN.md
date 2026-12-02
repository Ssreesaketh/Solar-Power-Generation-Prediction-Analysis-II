# SolarIQ code explanation – simple viva notes

## 1. How the website starts

1. `index.html` loads the JavaScript files in order. Shared helper files are loaded before the pages that use them.
2. `app.js` reads the URL after `#`, such as `#/dashboard`.
3. `onRouteChange()` chooses the correct page and calls its `init...()` function once when the page changes.
4. `renderApp()` draws the sidebar, header and selected page.
5. `loadForecasts()` in `api.js` requests information from the deployed FastAPI service. The Dashboard also calls `GET /predict/sample/{plant_id}` for each supported plant.

## 2. How the frontend talks to the ML backend

The backend address is stored in one place at the top of `js/api.js`:

```js
const API_URL = "https://solariq-ml-api.onrender.com";
```

`fetch()` sends an HTTP request. `await` waits for the server response. `response.json()` converts the JSON response into a JavaScript object. `try/catch` handles a failed request without crashing the whole page.

The startup function requests:

| Endpoint | Purpose |
|---|---|
| `GET /health` | Check whether the API and model are available |
| `GET /model-info` | Read model details and forecast horizon |
| `GET /metrics` | Read held-out test metrics |
| `GET /anomalies` | Read historical unusual-deviation records |
| `GET /analysis/deviations` | Read deviation summary |
| `GET /analysis/associations` | Read environmental association summaries |
| `GET /predict/sample/{plant_id}` | Run a sample prediction using bundled historical readings |
| `POST /predict` | Predict one interval ahead from 97 real readings |
| `GET /predict/sample/{plant_id}` | Run a demonstration prediction using historical data on the backend |

## 3. How the Dashboard prediction cards work

1. `initDashboard()` starts the dashboard data request when the Dashboard opens.
2. `dashboardPlantList()` selects plant profiles that have a supported backend ID.
3. `loadDashboardPredictions()` calls `getSamplePrediction()` for each supported plant.
4. The API runs the trained Random Forest model using its bundled historical readings.
5. `renderDashboard()` displays the predicted AC power, forecast timestamp, model name and source. It also shows the number of distinct inverter IDs represented in the source dataset (22 for each supported plant).
6. The Refresh predictions button repeats the request.

The cards are real model predictions, but their input is historical dataset data. The Dashboard also shows dataset inverter coverage: the supplied Plant 1 and Plant 2 datasets each contain 22 distinct `SOURCE_KEY` values. This is a dataset-wide count, not a live count of online or healthy inverters. They are not live generation readings. A live dashboard requires a real-time sensor/inverter data feed and an API endpoint that receives those readings. Demand and supply-demand balance also require separate demand data.

## 4. Important JavaScript concepts

- **Variable:** `let currentPath = ""` stores the current page path.
- **Array:** `allPaths` stores the available page paths.
- **Object:** `apiData` groups information received from the backend.
- **Function:** `getPlantMetrics(plant)` finds a plant's evaluation row.
- **Condition:** `if (response.ok)` checks whether an HTTP request succeeded.
- **Loop:** `for` repeats an operation for each plant or table row.
- **Event:** `addEventListener("click", ...)` runs code when a button is clicked.
- **Callback:** a function passed to another function, for example the click handler.
- **Promise:** `fetch()` returns a Promise because the response arrives later.
- **async/await:** makes Promise-based code easier to read from top to bottom.
- **JSON:** a text format used to exchange objects between frontend and backend.

## 5. How to explain the Random Forest results

MAE is the average absolute prediction error. RMSE penalizes larger errors more strongly. R² describes how much variation the model explains relative to a baseline. sMAPE expresses a symmetric percentage error. These values are evaluation results on held-out historical test data, not a guarantee of live performance.

## 6. How to make common changes

- **Change backend URL:** edit `API_URL` in `js/api.js`.
- **Change a page heading or text:** edit the corresponding file in `js/pages/`.
- **Change Dashboard prediction cards:** edit `loadDashboardPredictions()` or `renderDashboard()` in `js/pages/dashboard.js`.
- **Update the dataset inverter count:** edit `getDatasetInverterCount()` in `js/pages/dashboard.js` if the source dataset changes. The current values (22 for each plant) were counted from the supplied Plant 1 and Plant 2 CSV datasets.
- **Change colors or spacing:** edit `css/style.css`.
- **Add a page:** add its path to `allPaths`, then add its init and render calls in `app.js`, and include its script in `index.html`.
- **Change the sample prediction display:** edit `renderSamplePrediction()` in `js/pages/forecasting.js`.
- **Change CSV validation:** edit `convertForecastCsv()` in `js/pages/forecasting.js`.

## 7. What the project does not currently claim

The frontend does not have a live sensor connection. The Forecasting page runs a sample prediction using historical readings bundled with the backend. It does not currently accept CSV uploads or automatically receive live readings. It cannot show live solar generation, consumer demand, inverter health or a live supply-demand balance without those data sources. Historical deviations should be investigated and must not automatically be called equipment faults.

## Simple 15-minute prediction section

The Forecasting page keeps the prediction area intentionally simple. Select a plant and click **Run 15-minute prediction**. The page calls `getSamplePrediction(plant)` in `js/api.js`, which requests `/predict/sample/{plant_id}` from the deployed FastAPI service. The result displays the predicted plant-level AC power and forecast timestamp. The input is the historical sample bundled with the backend, not live sensor data. The evaluation metrics above are separate historical test-set metrics.

### Dashboard prediction timestamps
The Dashboard shows three different times so the historical demonstration is not confused with live data:
- **Input reading time**: timestamp of the final historical reading sent into the model.
- **Dataset forecast time**: 15 minutes after that historical input timestamp; this is the timestamp the model is predicting for within the dataset timeline.
- **Prediction requested today**: the browser's current local date and time when the sample prediction API request completed. This is when the demo was run, not the time of a live plant measurement.

The bundled sample data is historical (for example, June 2020). Do not change the dataset forecast timestamp to today's date; doing so would falsely imply that the model received today's plant readings.
