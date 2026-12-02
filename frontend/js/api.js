// SolarIQ API connection.
// Change this one URL if the backend address changes.
const API_URL = "https://solariq-ml-api.onrender.com";

// Data received from the deployed Random Forest API.
const apiData = {
  health: null,
  modelInfo: null,
  metrics: [],
  anomalies: null,
  deviationSummary: null,
  associations: null,
  endpointErrors: []
};

let apiConnection = {
  status: "disconnected",
  message: "Waiting for API connection"
};

// Send a GET request and return its JSON response.
async function apiGet(endpoint) {
  let response;
  try {
    response = await fetch(API_URL + endpoint, {
      method: "GET",
      headers: { "Accept": "application/json" }
    });
  } catch (error) {
    throw new Error("Network/CORS error contacting " + API_URL + ": " +
      (error && error.message ? error.message : "request failed"));
  }

  const rawBody = await response.text();
  let body = {};
  if (rawBody) {
    try {
      body = JSON.parse(rawBody);
    } catch (parseError) {
      body = { detail: rawBody.slice(0, 1200) };
    }
  }

  if (!response.ok) {
    let detail = body.detail || body.message || body.error || rawBody || "HTTP " + response.status;
    if (typeof detail !== "string") {
      try { detail = JSON.stringify(detail); }
      catch (error) { detail = String(detail); }
    }
    throw new Error("HTTP " + response.status + " from " + endpoint + ": " + detail);
  }
  return body;
}

// Keep one failed optional endpoint from stopping the other requests.
async function safeApiGet(endpoint, fallback) {
  try {
    return await apiGet(endpoint);
  } catch (error) {
    apiData.endpointErrors.push(endpoint + ": " + error.message);
    console.warn("SolarIQ API request failed", endpoint, error.message);
    return fallback;
  }
}

// Load the information used by Dashboard, Forecasting, Health and Analysis.
async function loadForecasts() {
  apiConnection = { status: "connecting", message: "Connecting to SolarIQ ML API..." };
  apiData.endpointErrors = [];
  if (typeof renderApp === "function") renderApp();

  const results = await Promise.all([
    safeApiGet("/health", null),
    safeApiGet("/model-info", null),
    safeApiGet("/metrics", []),
    safeApiGet("/anomalies?unusual_only=false&limit=5000", null),
    safeApiGet("/analysis/deviations", null),
    safeApiGet("/analysis/associations", null)
  ]);

  apiData.health = results[0];
  apiData.modelInfo = results[1];
  apiData.metrics = Array.isArray(results[2]) ? results[2] : [];
  apiData.anomalies = results[3];
  apiData.deviationSummary = results[4];
  apiData.associations = results[5];

  if (apiData.health && apiData.health.status === "healthy") {
    const failedCount = apiData.endpointErrors.length;
    apiConnection = {
      status: "connected",
      message: failedCount
        ? "API reachable; " + failedCount + " optional request(s) unavailable"
        : "Connected to SolarIQ ML API"
    };
  } else {
    apiConnection = {
      status: "disconnected",
      message: "Could not confirm that the ML API is healthy"
    };
  }

  if (typeof renderApp === "function") renderApp();
  return apiConnection;
}

// Map the two trained dataset IDs to their plant profiles.
function getBackendPlantId(plant) {
  if (!plant) return null;
  if (plant.backendId !== undefined && plant.backendId !== null) return Number(plant.backendId);
  if (plant.plantId !== undefined && plant.plantId !== null) return Number(plant.plantId);
  if (plant.id === "plant-1") return 4135001;
  if (plant.id === "plant-2") return 4136001;
  return null;
}

// Find evaluation metrics for the selected trained plant.
function getPlantMetrics(plant) {
  const id = getBackendPlantId(plant);
  if (!id || !Array.isArray(apiData.metrics)) return null;
  return apiData.metrics.find(function (row) {
    return Number(row.PLANT_ID) === id;
  }) || null;
}

// Fetch historical unusual-deviation records for one trained plant.
async function loadAnomalies(plant) {
  const id = getBackendPlantId(plant);
  if (!id) return null;
  return safeApiGet(
    "/anomalies?plant_id=" + encodeURIComponent(id) + "&unusual_only=false&limit=5000",
    null
  );
}

// Ask the backend for a sample prediction using its bundled historical data.
// This is a demonstration, not a prediction from live sensors.
async function getSamplePrediction(plant) {
  const id = getBackendPlantId(plant);
  if (!id) throw new Error("This plant is not linked to a trained backend model.");
  return apiGet("/predict/sample/" + encodeURIComponent(id));
}
