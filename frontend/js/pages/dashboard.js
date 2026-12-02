// SolarIQ dashboard.
// This page uses the deployed ML API only. It never labels sample data as live telemetry.

let dashboardPredictionState = {
  loading: false,
  lastLoadedAt: null,
  results: {},
  errors: {}
};

function initDashboard() {
  // Keep already loaded results when the user returns to the dashboard.
  if (!dashboardPredictionState.lastLoadedAt && !dashboardPredictionState.loading) {
    loadDashboardPredictions(false);
  }
}

function dashboardPlantList() {
  return (state.plants || []).filter(function (plant) {
    return !!getBackendPlantId(plant);
  });
}

function dashboardPower(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toLocaleString(undefined, { maximumFractionDigits: 2 }) : "—";
}

function dashboardTime(value) {
  if (!value) return "Not available";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString();
}

// The source dataset contains 22 distinct inverter IDs for each trained plant.
// This is dataset coverage, not a count of currently online/working inverters.
function getDatasetInverterCount(plant) {
  const plantId = getBackendPlantId(plant);
  const countsByPlant = {
    4135001: 22,
    4136001: 22
  };
  return countsByPlant[plantId] ?? null;
}

// Ask the model to predict from its bundled historical dataset for each supported plant.
// This is a real model inference, but it is a historical-data demonstration, not live telemetry.
async function loadDashboardPredictions(showMessage) {
  if (dashboardPredictionState.loading) return;

  const plants = dashboardPlantList();
  if (!plants.length) return;

  dashboardPredictionState.loading = true;
  dashboardPredictionState.errors = {};
  if (typeof renderApp === "function" && currentPath === "/dashboard") renderApp();

  const requests = plants.map(async function (plant) {
    const id = getBackendPlantId(plant);
    try {
      const result = await getSamplePrediction(plant);
      // This is today's request time, separate from the historical dataset timestamps.
      result.dashboard_requested_at = new Date().toISOString();
      dashboardPredictionState.results[id] = result;
    } catch (error) {
      dashboardPredictionState.errors[id] = error.message || "Prediction request failed";
    }
  });

  await Promise.all(requests);
  dashboardPredictionState.loading = false;
  dashboardPredictionState.lastLoadedAt = new Date().toISOString();

  if (typeof renderApp === "function" && currentPath === "/dashboard") renderApp();
}

function renderDashboard(root) {
  const plants = dashboardPlantList();
  let predictionCards = "";
  let successfulPredictions = 0;

  plants.forEach(function (plant) {
    const id = getBackendPlantId(plant);
    const prediction = dashboardPredictionState.results[id];
    const error = dashboardPredictionState.errors[id];

    let body = "";
    if (prediction) {
      successfulPredictions++;
      body =
        '<div class="dashboard-prediction-main">' +
          '<div class="dashboard-power-label">Predicted AC power</div>' +
          '<div class="dashboard-power-value">' + dashboardPower(prediction.predicted_ac_power) + '</div>' +
          '<div class="dashboard-power-meta">' + esc(prediction.units || 'Dataset AC_POWER units') + '</div>' +
        '</div>' +
        '<div class="dashboard-time-grid">' +
          '<div class="dashboard-time-item"><span class="dashboard-time-label">Input reading time</span><strong>' + esc(dashboardTime(prediction.input_timestamp)) + '</strong><small>Last timestamp in the historical input data</small></div>' +
          '<div class="dashboard-time-item"><span class="dashboard-time-label">Dataset forecast time</span><strong>' + esc(dashboardTime(prediction.forecast_timestamp)) + '</strong><small>15 minutes after the input reading</small></div>' +
        '</div>' +
        '<div class="dashboard-card-footer">' +
          '<span class="dashboard-inverter-pill">' + icon("cpu", 14) + ' ' + (getDatasetInverterCount(plant) ?? '—') + ' dataset inverters</span>' +
          '<span class="dashboard-model-pill">' + esc(prediction.model || "Random Forest") + ' · 15 min</span>' +
        '</div>' +
        '<div class="dashboard-request-time">' + icon("clock", 13) + ' Prediction requested today: ' + esc(dashboardTime(prediction.dashboard_requested_at)) + '</div>' +
        '<p class="dashboard-source-note">Historical dataset demonstration · Not live plant telemetry</p>';
    } else if (error) {
      body = '<p class="muted">Prediction unavailable: ' + esc(error) + '</p>' +
        '<p class="muted"><strong>' + (getDatasetInverterCount(plant) ?? '—') + '</strong> unique inverters represented in this plant dataset.</p>';
    } else if (dashboardPredictionState.loading) {
      body = '<p class="muted">Requesting prediction from the ML backend…</p>' +
        '<p class="muted"><strong>' + (getDatasetInverterCount(plant) ?? '—') + '</strong> unique inverters represented in this plant dataset.</p>';
    } else {
      body = '<p class="muted">No prediction loaded yet. Use Refresh predictions.</p>' +
        '<p class="muted"><strong>' + (getDatasetInverterCount(plant) ?? '—') + '</strong> unique inverters represented in this plant dataset.</p>';
    }

    predictionCards +=
      '<div class="plant-card dashboard-prediction-card">' +
        '<header><strong>' + icon("sun", 16) + ' ' + esc(plant.name) + '</strong><span class="dashboard-sample-badge">Sample prediction</span></header>' +
        '<p class="muted dashboard-plant-id">Plant ID: ' + esc(String(id)) + '</p>' +
        body +
      '</div>';
  });

  let metricCards = "";
  plants.forEach(function (plant) {
    const metrics = getPlantMetrics(plant);
    if (!metrics) return;
    metricCards +=
      '<div class="plant-card">' +
        '<header><strong>' + esc(plant.name) + '</strong></header>' +
        '<div class="mini-stats">' +
          '<div><b>' + dashboardPower(metrics.MAE) + '</b><span>MAE</span></div>' +
          '<div><b>' + dashboardPower(metrics.RMSE) + '</b><span>RMSE</span></div>' +
          '<div><b>' + (Number.isFinite(Number(metrics.R2)) ? (Number(metrics.R2) * 100).toFixed(2) + '%' : '—') + '</b><span>R² score</span></div>' +
        '</div>' +
        '<p class="muted">Held-out test rows: ' + esc(String(metrics.Rows || "—")) + ' · sMAPE: ' + dashboardPower(metrics.sMAPE_percent) + '%</p>' +
      '</div>';
  });

  const apiHealthy = apiData.health && apiData.health.status === "healthy";
  const modelName = apiData.modelInfo && apiData.modelInfo.model ? apiData.modelInfo.model : "Not available";
  const horizon = apiData.modelInfo && apiData.modelInfo.forecast_horizon_minutes ? apiData.modelInfo.forecast_horizon_minutes : 15;
  const anomalyCount = apiData.anomalies && Number.isFinite(Number(apiData.anomalies.count)) ? Number(apiData.anomalies.count) : null;
  const refreshLabel = dashboardPredictionState.loading ? "Loading predictions…" : "Refresh predictions";
  const loadedTime = dashboardPredictionState.lastLoadedAt ? dashboardTime(dashboardPredictionState.lastLoadedAt) : "Not requested yet";

  root.innerHTML =
    '<div class="page-content">' +
      '<section class="hero">' +
        '<div>' +
          '<div class="hero-top">Dashboard · SolarIQ Random Forest</div>' +
          '<h1>SOLAR PLANT<br />MANAGEMENT</h1>' +
          '<p>Plant-level 15-minute AC power predictions from the connected Random Forest model.</p>' +
          '<div class="hero-tiles">' +
            '<div class="glass hero-tile"><div class="t-head"><span>ML API status</span></div><div class="t-value">' + (apiHealthy ? 'Healthy' : 'Not verified') + '</div><div class="t-foot"><span>' + esc(apiConnection.message) + '</span></div></div>' +
            '<div class="glass hero-tile"><div class="t-head"><span>Model</span></div><div class="t-value">' + esc(modelName) + '</div><div class="t-foot"><span>Forecast horizon: ' + esc(String(horizon)) + ' minutes</span></div></div>' +
          '</div>' +
        '</div>' +
        '<div class="glass hero-stats"><div><b>' + successfulPredictions + '/' + plants.length + '</b><span>Sample predictions loaded</span></div><div><b>' + (anomalyCount === null ? '—' : anomalyCount) + '</b><span>Historical unusual deviations</span></div></div>' +
      '</section>' +
      '<div class="section-heading" style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap">' +
        '<div><h2>Model predictions</h2><p class="muted">Generated by calling the deployed ML API for each supported plant.</p></div>' +
        '<button class="button button-primary" id="dashboard-refresh" ' + (dashboardPredictionState.loading ? 'disabled' : '') + '>' + esc(refreshLabel) + '</button>' +
      '</div>' +
      '<div class="grid cols-2">' + (predictionCards || '<p class="muted">No plants are mapped to the trained ML models.</p>') + '</div>' +
      '<div class="grid cols-2">' +
        panel('Random Forest evaluation', '', metricCards || '<p class="muted">Evaluation metrics are not available. Check the API connection.</p>') +
        panel('Data status and interpretation', '',
          '<div class="notes">' +
            '<div class="note"><div class="note-icon info">' + icon('info', 15) + '</div><div><b>Inverter count</b><span>The source dataset contains 22 distinct inverter IDs for each supported plant. This is the number represented in the dataset, not the number currently online or healthy.</span></div></div>' +
            '<div class="note"><div class="note-icon info">' + icon('info', 15) + '</div><div><b>Prediction source</b><span>These dashboard predictions use the backend’s bundled historical dataset. They demonstrate actual model inference, not live sensor readings.</span></div></div>' +
            '<div class="note"><div class="note-icon info">' + icon('info', 15) + '</div><div><b>Live monitoring requirement</b><span>To display current plant generation continuously, connect an inverter, IoT gateway or regularly updated CSV/API feed. This application does not currently receive live telemetry.</span></div></div>' +
            '<div class="note"><div class="note-icon info">' + icon('info', 15) + '</div><div><b>Demand and supply balance</b><span>Consumer demand data is not provided by the ML API, so no demand or supply-demand balance is invented here.</span></div></div>' +
            '<div class="note"><div class="note-icon info">' + icon('info', 15) + '</div><div><b>Historical deviations</b><span>Deviation records are investigation signals, not proof of equipment faults.</span></div></div>' +
          '</div><p class="muted">Last prediction request: ' + esc(loadedTime) + '</p>'
        ) +
      '</div>' +
    '</div>';

  const refreshButton = document.getElementById('dashboard-refresh');
  if (refreshButton) {
    refreshButton.addEventListener('click', function () {
      loadDashboardPredictions(true);
    });
  }
}
