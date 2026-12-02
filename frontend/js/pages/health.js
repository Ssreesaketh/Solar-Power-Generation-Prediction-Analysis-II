// Plant Health: display only values returned by the SolarIQ ML API.
// The report is based on historical model evaluation data, not live sensors.
let healthScanState = {
  plantId: null,
  records: null,
  summary: null,
  status: "Not scanned",
  lastScan: "—",
  message: "Run the scan to load the latest ML anomaly report."
};

function initHealth() {
  let plant = getSelectedPlant();
  let id = getBackendPlantId(plant);
  if (healthScanState.plantId !== id) {
    healthScanState = {
      plantId: id,
      records: null,
      summary: null,
      status: "Not scanned",
      lastScan: "—",
      message: "Run the scan to load the latest ML anomaly report."
    };
  }
}

function healthValue(record, names) {
  if (!record) return null;
  for (let i = 0; i < names.length; i++) {
    let value = record[names[i]];
    if (value !== undefined && value !== null && value !== "") return value;
  }
  return null;
}

function healthIsUnusual(record) {
  let value = healthValue(record, ["is_unusual_deviation", "IS_UNUSUAL_DEVIATION"]);
  return value === true || value === 1 || String(value).toLowerCase() === "true";
}

function healthPlantId(record) {
  return healthValue(record, ["PLANT_ID", "plant_id", "plantId"]);
}

function healthNumber(value, decimals) {
  let number = Number(value);
  return Number.isFinite(number) ? number.toFixed(decimals === undefined ? 0 : decimals) : "—";
}

function healthTimestamp(value) {
  if (!value) return "—";
  let date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString();
}

function healthShortTime(value) {
  if (!value) return "—";
  let date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleDateString() + " " + date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function healthCard(label, value, note, iconName) {
  return '<div class="tile health-summary-card"><div class="k"><span>' + esc(label) + '</span><span class="tile-icon">' + icon(iconName, 17) + '</span></div>' +
    '<div class="v">' + esc(String(value)) + '</div><div class="n">' + esc(note) + '</div></div>';
}

function healthFilterPlant(records, plantId, allowMissingId) {
  return (records || []).filter(function (row) {
    let rowId = healthPlantId(row);
    // Combined ML reports must be filtered by their real PLANT_ID.
    // Only trust rows without an ID when they came from a plant-specific request.
    if (rowId === null) return allowMissingId === true;
    return Number(rowId) === Number(plantId);
  });
}

function healthRenderGraph(records) {
  let rows = (records || []).filter(healthIsUnusual).slice();
  rows.sort(function (a, b) {
    return String(healthValue(a, ["target_time", "timestamp", "DATE_TIME"]) || "").localeCompare(
      String(healthValue(b, ["target_time", "timestamp", "DATE_TIME"]) || "")
    );
  });

  let chartData = rows.map(function (row) {
    let timestamp = healthValue(row, ["target_time", "timestamp", "DATE_TIME"]);
    let actual = Number(healthValue(row, ["actual_generation", "actual_ac_power", "actual", "target"]));
    let predicted = Number(healthValue(row, ["predicted_generation", "predicted_ac_power", "predicted", "prediction"]));
    let deviation = Number(healthValue(row, ["deviation", "DEVIATION"]));
    return {
      time: healthShortTime(timestamp),
      fullTime: healthTimestamp(timestamp),
      actual: actual,
      predicted: predicted,
      deviation: deviation,
      reviewStatus: healthValue(row, ["review_status", "REVIEW_STATUS"]) || "Not supplied by ML report"
    };
  }).filter(function (row) {
    return Number.isFinite(row.actual) && Number.isFinite(row.predicted);
  });

  return chartData;
}

function renderHealth(root) {
  let plant = getSelectedPlant();
  if (!plant) return renderNoPlantState(root, "Plant Health", "Select a plant to view its ML health report.");

  let backendId = getBackendPlantId(plant);
  let source = healthScanState.records;
  if (source === null && apiData.anomalies && Array.isArray(apiData.anomalies.records)) {
    source = healthFilterPlant(apiData.anomalies.records, backendId);
  }
  let plantRecords = healthFilterPlant(source || [], backendId, healthScanState.records !== null);
  let unusualRecords = plantRecords.filter(healthIsUnusual);
  let summary = healthScanState.summary;

  let overallCount = summary && summary.unusual_deviation_count !== undefined
    ? healthNumber(summary.unusual_deviation_count, 0) : "—";
  let overallRate = summary && summary.unusual_deviation_rate_percent !== undefined
    ? healthNumber(summary.unusual_deviation_rate_percent, 2) + "%" : "—";

  let scanCards = '<div class="grid cols-3 health-summary-grid">' +
    healthCard("Scan status", healthScanState.status, "Historical ML evaluation scan", "activity") +
    healthCard("Anomalies detected", healthScanState.status === "Not scanned" ? "—" : unusualRecords.length, "ML-flagged records for " + plant.name, "scan-search") +
    healthCard("Last scan", healthScanState.lastScan, "Local scan time", "clock") +
    '</div>';

  let healthCards = '<div class="grid cols-3 health-summary-grid">' +
    healthCard("Historical unusual deviations", unusualRecords.length, "Selected plant · ML-flagged records", "scan-search") +
    healthCard("Overall unusual deviations", overallCount, "Both plants · backend test-period summary", "activity") +
    healthCard("Overall deviation rate", overallRate, "Both plants · backend test-period summary", "chart-line") +
    '</div>';

  let chartData = healthRenderGraph(plantRecords);
  let graph = chartData.length
    ? '<div id="health-anomaly-chart" class="chart-wrap health-anomaly-chart"></div>'
    : '<div class="health-empty"><b>No ML anomaly records available for ' + esc(plant.name) + '</b><span>Run the scan. If the API returns no flagged records, the graph will remain empty rather than showing invented values.</span></div>';

  root.innerHTML =
    '<div class="page-content health-page">' +
      '<div class="page-title"><h1>Plant Health &amp; Predictive Maintenance</h1><p>Historical Random Forest deviation analysis for ' + esc(plant.name) + '.</p></div>' +
      '<section class="panel health-summary-panel">' +
        '<div class="health-section-heading"><div><h2>Anomaly Scan</h2><p class="muted small">Scan the selected plant’s historical ML evaluation records.</p></div>' +
          '<button class="button button-primary" id="run-health-scan">' + (healthScanState.status === "Scanning..." ? "Scanning..." : "Run anomaly scan") + '</button></div>' +
        '<p class="health-scan-message" id="health-scan-message">' + esc(healthScanState.message) + '</p>' +
        scanCards +
      '</section>' +
      '<section class="panel health-summary-panel">' +
        '<div class="health-section-heading"><div><h2>Plant Health Summary</h2><p class="muted small">Selected-plant and overall ML evaluation statistics.</p></div></div>' +
        healthCards +
      '</section>' +
      '<section class="panel health-anomaly-panel">' +
        '<div class="health-section-heading"><div><h2>Expected vs Actual AC Power</h2><p class="muted small">Random Forest predictions compared with observed test-period output.</p></div></div>' +
        graph +
        '<div class="health-chart-caption"><span>Source: SolarIQ ML anomaly report</span><span>Hover over a point for timestamp, deviation and review status.</span></div>' +
      '</section>' +
    '</div>';

  if (chartData.length && typeof drawChart === "function") {
    drawChart(root.querySelector("#health-anomaly-chart"), {
      type: "line",
      data: chartData,
      xKey: "time",
      yUnit: " kW",
      legend: true,
      tooltipFields: [
        { key: "fullTime", label: "Timestamp" },
        { key: "deviation", label: "Deviation", suffix: " kW" },
        { key: "reviewStatus", label: "Review status" }
      ],
      series: [
        { key: "predicted", name: "Predicted AC power (Random Forest)", kind: "line", color: "#252b28", dashed: "5 4", width: 2 },
        { key: "actual", name: "Actual AC power", kind: "line", color: "#e45b4f", width: 2 }
      ]
    });
  }

  let button = root.querySelector("#run-health-scan");
  button.addEventListener("click", async function () {
    button.disabled = true;
    button.textContent = "Scanning...";
    healthScanState.status = "Scanning...";
    healthScanState.message = "Requesting ML anomaly records for " + plant.name + " (plant ID " + backendId + ")...";
    root.querySelector("#health-scan-message").textContent = healthScanState.message;

    try {
      if (!backendId || (Number(backendId) !== 4135001 && Number(backendId) !== 4136001)) {
        throw new Error("This plant is not linked to a supported ML plant ID.");
      }

      // Ask the API for this plant directly. The API filters the saved ML
      // evaluation report by its numeric PLANT_ID, so records cannot mix plants.
      let response = await apiGet(
        "/anomalies?plant_id=" + encodeURIComponent(backendId) + "&unusual_only=false&limit=5000"
      );
      if (!response || !Array.isArray(response.records)) {
        throw new Error("The ML API responded, but did not return a records array.");
      }

      healthScanState.records = healthFilterPlant(response.records, backendId, true);
      healthScanState.summary = null;
      try {
        healthScanState.summary = await apiGet("/analysis/deviations");
      } catch (summaryError) {
        console.warn("Overall deviation summary is unavailable:", summaryError.message);
      }

      healthScanState.status = "Scan completed";
      healthScanState.lastScan = new Date().toLocaleString();
      let count = healthScanState.records.filter(healthIsUnusual).length;
      healthScanState.message = count > 0
        ? "Scan completed for " + plant.name + ". Found " + count + " ML-flagged historical deviations."
        : "Scan completed for " + plant.name + ". The ML report contains no flagged anomalies for this plant.";
    } catch (error) {
      healthScanState.status = "Scan failed";
      let diagnosticMessage = "";
      // If a plant-specific request fails, retrieve the shared report diagnostics
      // so the UI can distinguish a missing Plant 1 dataset from an API crash.
      try {
        let diagnostic = await apiGet("/diagnostics/anomalies");
        let plantDiagnostic = diagnostic && diagnostic.plants
          ? diagnostic.plants[String(backendId)] : null;
        if (plantDiagnostic) {
          diagnosticMessage = " Diagnostics: " + plantDiagnostic.records +
            " report records and " + plantDiagnostic.unusual_deviations +
            " unusual deviations are present for this plant.";
        }
      } catch (diagnosticError) {
        diagnosticMessage = " Diagnostics request also failed: " +
          (diagnosticError.message || "unknown error");
      }
      healthScanState.message = "ML scan failed for " + plant.name + " (" + backendId + "): " +
        (error.message || "Unknown API error") + diagnosticMessage +
        " Check the Render logs for the backend traceback.";
    }
    renderHealth(root);
  });
}
