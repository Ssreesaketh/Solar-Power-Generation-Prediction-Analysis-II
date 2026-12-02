// Forecasting page: displays backend evaluation results and a historical sample.
let samplePrediction = null;
let samplePredictionError = "";
let samplePredictionLoading = false;

function initForecasting() {
  samplePrediction = null;
  samplePredictionError = "";
  samplePredictionLoading = false;
}

function forecastingValue(value, digits) {
  const number = Number(value);
  return value === null || value === undefined || value === "" || !Number.isFinite(number)
    ? "Not available"
    : number.toFixed(digits);
}

function renderSamplePrediction() {
  if (samplePredictionLoading) {
    return '<p class="muted">Getting the prediction...</p>';
  }

  if (samplePredictionError) {
    return '<p class="error-text">' + esc(samplePredictionError) + '</p>';
  }

  if (!samplePrediction) {
    return '<p class="muted">Run the model to see the next 15-minute AC power prediction.</p>';
  }

  const power = forecastingValue(samplePrediction.predicted_ac_power, 2);
  const units = samplePrediction.units || 'dataset AC_POWER units';
  const forecastTime = samplePrediction.forecast_timestamp
    ? new Date(samplePrediction.forecast_timestamp).toLocaleString()
    : 'Not supplied';

  return '<div class="sample-result">' +
    '<span class="sample-result-label">Predicted AC power</span>' +
    '<div class="sample-result-value">' + esc(power) + '</div>' +
    '<span class="sample-result-units">' + esc(units) + '</span>' +
    '<p class="muted small">Forecast for: ' + esc(forecastTime) + '</p>' +
    '</div>';
}


// The connected ML API currently publishes held-out evaluation metrics
// for the deployed Random Forest model only. Do not display illustrative
// scores for algorithms that were not evaluated and saved by this project.
// Comparative benchmark trained on the two uploaded merged plant datasets.
// All four models use the same features, chronological 80/20 split and 15-minute target.
function renderModelComparison() {
  const comparison = [
    { name: "Linear Regression", mae: 1320.18, rmse: 2138.43, r2: 0.9039 },
    { name: "Ridge Regression", mae: 1327.90, rmse: 2137.62, r2: 0.9040 },
    { name: "Decision Tree", mae: 1289.01, rmse: 2508.39, r2: 0.8678 },
    { name: "Random Forest", mae: 1051.48, rmse: 2115.54, r2: 0.9059 }
  ];

  return '<div class="table table-scroll"><table>' +
    '<thead><tr>' +
      '<th>Model</th>' +
      '<th class="num">MAE (kW)</th>' +
      '<th class="num">RMSE (kW)</th>' +
      '<th class="num">R²</th>' +
    '</tr></thead><tbody>' +
    comparison.map(function (item) {
      const isChosen = item.name === "Random Forest";
      return '<tr' + (isChosen ? ' class="selected-model-row"' : '') + '>' +
        '<td>' + (isChosen ? '<b>' + esc(item.name) + '</b> <span class="muted small">(chosen model)</span>' : esc(item.name)) + '</td>' +
        '<td class="num">' + item.mae.toFixed(2) + '</td>' +
        '<td class="num">' + item.rmse.toFixed(2) + '</td>' +
        '<td class="num">' + item.r2.toFixed(4) + '</td>' +
      '</tr>';
    }).join("") +
    '</tbody></table></div>' +
    '<p class="muted small">Offline comparative benchmark using both supplied plant datasets. All models were evaluated on the same chronological 20% holdout set (1,279 plant-time samples), predicting the next 15-minute AC power. Lower MAE/RMSE and higher R² are better. Random Forest achieved the strongest result across all three metrics. These comparison scores are separate from the deployed API model’s per-plant evaluation metrics above.</p>';
}

function renderForecastingFromApi(root) {
  const plant = getSelectedPlant();
  if (!plant) {
    renderNoPlantState(root, "Forecasting & Generation Analysis", "Select a trained plant to view model results.");
    return;
  }

  const metrics = getPlantMetrics(plant);
  const modelName = apiData.modelInfo && apiData.modelInfo.model
    ? apiData.modelInfo.model : "Random Forest";
  const horizon = apiData.modelInfo && apiData.modelInfo.forecast_horizon_minutes
    ? apiData.modelInfo.forecast_horizon_minutes : 15;

  let metricHtml = '<p class="muted">Evaluation metrics are not available for this plant.</p>';
  if (metrics) {
    metricHtml = '<div class="grid cols-4">' +
      tile({ iconName: "target", label: "MAE", value: forecastingValue(metrics.MAE, 2), note: "Test data" }) +
      tile({ iconName: "activity", label: "RMSE", value: forecastingValue(metrics.RMSE, 2), note: "Test data" }) +
      tile({ iconName: "gauge", label: "R² score", value: forecastingValue(metrics.R2, 4), note: "Test data" }) +
      tile({ iconName: "percent", label: "sMAPE", value: forecastingValue(metrics.sMAPE_percent, 2) + (metrics.sMAPE_percent == null ? "" : "%"), note: "Test data" }) +
      '</div><p class="muted small">Evaluation rows: ' + esc(String(metrics.Rows ?? "Not available")) + '</p>';
  }

  const predictionPanel =
    '<div id="sample-prediction-result" class="sample-prediction-result">' + renderSamplePrediction() + '</div>' +
    '<button class="solar-predict-btn" id="run-sample-prediction" type="button" ' + (samplePredictionLoading ? 'disabled aria-busy="true"' : '') + '>' +
      '<span class="solar-predict-icon" aria-hidden="true">☀</span>' +
      '<span>' + (samplePredictionLoading ? "Generating prediction..." : "Run 15-minute prediction") + '</span>' +
      '<span class="solar-predict-arrow" aria-hidden="true">→</span>' +
    '</button>' +
    '<p class="muted small sample-source-note"></p>';

  const modelPanel =
    '<div class="cond"><span class="note-icon ok">' + icon("cpu", 15) + '</span><div><b>' + esc(String(modelName)) + '</b><small>Plant-level AC power regression</small></div></div>' +
    '<div class="cond"><span class="note-icon info">' + icon("database", 15) + '</span><div><b>Backend plant ID</b><small>' + esc(String(getBackendPlantId(plant) || "Not mapped")) + '</small></div></div>' +
    '<div class="cond"><span class="note-icon info">' + icon("clock", 15) + '</span><div><b>Forecast horizon</b><small>' + esc(String(horizon)) + ' minutes</small></div></div>';

  root.innerHTML = '<div class="page-content">' +
    '<div class="page-title"><h1>Forecasting</h1><p>Random Forest results for ' + esc(plant.name) + '.</p></div>' +
    panel("Model evaluation", "", metricHtml) +
    '<div class="grid cols-2 forecasting-bottom">' +
      panel("15-minute prediction", "", predictionPanel, "prediction-panel") +
      panel("Model details", "", modelPanel) +
    '</div>' +
    panel("Model comparison", "", renderModelComparison()) +
    '<p class="muted small forecasting-footnote">Evaluation metrics are calculated using held-out historical test data. The sample prediction uses historical readings bundled with the backend.</p>' +
    '</div>';

  const sampleButton = root.querySelector("#run-sample-prediction");
  if (sampleButton) {
    sampleButton.addEventListener("click", async function () {
      samplePredictionLoading = true;
      samplePredictionError = "";
      renderForecastingFromApi(root);
      try {
        samplePrediction = await getSamplePrediction(plant);
      } catch (error) {
        samplePrediction = null;
        samplePredictionError = "Sample prediction could not be loaded: " + error.message;
      }
      samplePredictionLoading = false;
      renderForecastingFromApi(root);
    });
  }

}

function renderForecasting(root) {
  if (apiConnection.status === "connecting") {
    root.innerHTML = '<div class="page-content"><div class="page-title"><h1>Forecasting & Generation Analysis</h1><p>Connecting to SolarIQ ML backend...</p></div><div class="panel"><p class="muted">Loading model evaluation results...</p></div></div>';
    return;
  }

  if (apiConnection.status !== "connected") {
    root.innerHTML = '<div class="page-content"><div class="page-title"><h1>Forecasting & Generation Analysis</h1><p>Could not connect to the ML API.</p></div><div class="panel"><p class="muted">Check your internet connection and Render service, then retry.</p><button class="btn primary" id="retry-forecasting-api">Retry connection</button></div></div>';
    const button = root.querySelector("#retry-forecasting-api");
    if (button) button.addEventListener("click", loadForecasts);
    return;
  }

  renderForecastingFromApi(root);
}
