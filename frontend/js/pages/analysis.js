// Analysis page: real held-out Random Forest test records for both plants.
let analysisRange = "Day";
let analysisMetric = "Solar generation";
let analysisFromDate = "";
let analysisToDate = "";
let analysisFromTime = "00:00";
let analysisToTime = "23:59";
let analysisRecords = [];
let analysisLoaded = false;
let analysisError = "";
let analysisUploaded = null;
let analysisRoot = null;

function initAnalysis() {
  analysisRange = "Day";
  analysisMetric = "Solar generation";
  analysisFromDate = "";
  analysisToDate = "";
  analysisFromTime = "00:00";
  analysisToTime = "23:59";
  analysisRecords = [];
  analysisLoaded = false;
  analysisError = "";
  analysisUploaded = null;
}

function analysisDate(value) {
  return String(value || "").slice(0, 10);
}
function analysisNumber(value) {
  let n = Number(value);
  return Number.isFinite(n) ? n : 0;
}
function analysisMean(rows, key) {
  if (!rows.length) return 0;
  return rows.reduce(function (sum, row) { return sum + analysisNumber(row[key]); }, 0) / rows.length;
}
function analysisMetrics(rows) {
  let count = rows.length;
  if (!count) return { count: 0, mae: null, rmse: null, r2: null, unusual: 0, rate: null, environmental: 0 };
  let actual = rows.map(function (r) { return analysisNumber(r.actual_generation) / 1000; });
  let predicted = rows.map(function (r) { return analysisNumber(r.predicted_generation) / 1000; });
  let errors = actual.map(function (v, i) { return v - predicted[i]; });
  let mae = errors.reduce(function (s, v) { return s + Math.abs(v); }, 0) / count;
  let rmse = Math.sqrt(errors.reduce(function (s, v) { return s + v * v; }, 0) / count);
  let mean = actual.reduce(function (s, v) { return s + v; }, 0) / count;
  let total = actual.reduce(function (s, v) { return s + Math.pow(v - mean, 2); }, 0);
  let residual = errors.reduce(function (s, v) { return s + v * v; }, 0);
  let r2 = total === 0 ? null : 1 - residual / total;
  let unusual = rows.filter(function (r) { return r.is_unusual_deviation === true; }).length;
  let environmental = rows.filter(function (r) { return r.any_environmental_outlier === true; }).length;
  return { count: count, mae: mae, rmse: rmse, r2: r2, unusual: unusual, rate: unusual / count * 100, environmental: environmental };
}

async function analysisLoadRecords() {
  analysisLoaded = false;
  analysisError = "";
  try {
    let result = await apiGet("/anomalies?unusual_only=false&limit=5000");
    analysisRecords = (Array.isArray(result.records) ? result.records : []).map(function (row) {
      return {
        timestamp: row.target_time,
        plant_id: Number(row.PLANT_ID),
        actual_generation: row.actual_generation,
        predicted_generation: row.predicted_generation,
        deviation: row.deviation,
        is_unusual_deviation: row.is_unusual_deviation === true || String(row.is_unusual_deviation).toLowerCase() === "true",
        any_environmental_outlier: row.any_environmental_outlier === true || String(row.any_environmental_outlier).toLowerCase() === "true",
        irradiation: row.IRRADIATION,
        ambient_temperature: row.AMBIENT_TEMPERATURE,
        module_temperature: row.MODULE_TEMPERATURE,
        review_status: row.review_status
      };
    });
    if (!analysisRecords.length) throw new Error("The ML API returned no held-out test readings.");
    analysisRecords.sort(function (a, b) { return String(a.timestamp).localeCompare(String(b.timestamp)); } );
    if (!analysisFromDate) {
      analysisToDate = analysisDate(analysisRecords[analysisRecords.length - 1].timestamp);
      analysisFromDate = analysisToDate;
    }
    analysisLoaded = true;
  } catch (error) {
    analysisError = error.message || "Could not load historical ML test readings.";
  }
}

function analysisAddDays(dateText, amount) {
  let parts = String(dateText || "").split("-").map(Number);
  let date = new Date(parts[0], parts[1] - 1, parts[2], 12, 0, 0);
  date.setDate(date.getDate() + amount);
  return date.getFullYear() + "-" + String(date.getMonth() + 1).padStart(2, "0") + "-" + String(date.getDate()).padStart(2, "0");
}

function analysisRangeInfo() {
  if (!analysisRecords.length) return "";
  let first = analysisDate(analysisRecords[0].timestamp);
  let last = analysisDate(analysisRecords[analysisRecords.length - 1].timestamp);
  let availableDays = Math.round((new Date(last + "T12:00:00") - new Date(first + "T12:00:00")) / 86400000) + 1;
  let requestedDays = analysisRange === "Day" ? 1 : (analysisRange === "Week" ? 7 : 30);
  if (availableDays < requestedDays) {
    return "The ML test dataset contains " + availableDays + " calendar days (" + first + " to " + last + "). " +
      analysisRange + " shows all available records; Week and Month can look identical because older test readings are not available.";
  }
  return analysisRange + " view uses up to " + requestedDays + " days ending on " + analysisToDate + ".";
}

function analysisApplyRange(range) {
  analysisRange = range;
  if (!analysisRecords.length) return;
  let firstAvailable = analysisDate(analysisRecords[0].timestamp);
  let lastAvailable = analysisDate(analysisRecords[analysisRecords.length - 1].timestamp);
  let endDate = analysisToDate || lastAvailable;
  if (endDate > lastAvailable) endDate = lastAvailable;
  if (endDate < firstAvailable) endDate = firstAvailable;
  analysisToDate = endDate;
  let days = range === "Day" ? 1 : (range === "Week" ? 7 : 30);
  let startDate = analysisAddDays(endDate, -(days - 1));
  analysisFromDate = startDate < firstAvailable ? firstAvailable : startDate;
  analysisRenderPage();
}

function analysisFilteredRecords() {
  return analysisRecords.filter(function (row) {
    let date = analysisDate(row.timestamp);
    if (date < analysisFromDate || date > analysisToDate) return false;
    let time = String(row.timestamp || "").slice(11, 16);
    if (analysisRange === "Day" && (time < analysisFromTime || time > analysisToTime)) return false;
    return true;
  });
}

function analysisAggregate(rows) {
  let grouped = {};
  rows.forEach(function (row) {
    let key = String(row.timestamp || "").slice(0, 16);
    if (!grouped[key]) grouped[key] = { label: key.replace("T", " "), actual: 0, predicted: 0, deviation: 0, irradiation: 0, ambient: 0, module: 0, count: 0 };
    let g = grouped[key];
    g.actual += analysisNumber(row.actual_generation) / 1000;
    g.predicted += analysisNumber(row.predicted_generation) / 1000;
    g.deviation += analysisNumber(row.deviation) / 1000;
    g.irradiation += analysisNumber(row.irradiation);
    g.ambient += analysisNumber(row.ambient_temperature);
    g.module += analysisNumber(row.module_temperature);
    g.count++;
  });
  return Object.keys(grouped).sort().map(function (key) {
    let g = grouped[key];
    g.irradiation /= g.count; g.ambient /= g.count; g.module /= g.count;
    g.absDeviation = Math.abs(g.deviation);
    return g;
  });
}

function analysisChartConfig(rows) {
  if (analysisMetric === "Prediction deviation") {
    return { type: "line", data: rows, xKey: "label", xInterval: Math.max(0, Math.floor(rows.length / 12)), yWidth: 58, series: [
      { key: "absDeviation", name: "Absolute deviation (kW)", kind: "line", color: COLORS.hospital, width: 2.3 }
    ] };
  }
  if (analysisMetric === "Environmental readings") {
    return { type: "line", data: rows, xKey: "label", xInterval: Math.max(0, Math.floor(rows.length / 12)), yWidth: 58, series: [
      { key: "irradiation", name: "Irradiation", kind: "line", color: COLORS.gen, width: 2 },
      { key: "ambient", name: "Ambient °C", kind: "line", color: COLORS.school, width: 2 },
      { key: "module", name: "Module °C", kind: "line", color: COLORS.hospital, width: 2 }
    ] };
  }
  return { type: "line", data: rows, xKey: "label", xInterval: Math.max(0, Math.floor(rows.length / 12)), yWidth: 58, series: [
    { key: "actual", name: "Actual generation · both plants", kind: "line", color: COLORS.gen, width: 2.5 },
    { key: "predicted", name: "Random Forest prediction · both plants", kind: "line", color: COLORS.pred, dashed: "5 3", width: 2 }
  ] };
}

function analysisRenderPage() {
  let root = analysisRoot;
  if (!root) return;
  if (!analysisLoaded) {
    root.innerHTML = '<div class="page-content"><h1>Analysis</h1><p>' + esc(analysisError || "Loading historical ML test records...") + '</p><button class="button button-primary" id="analysis-retry">Retry</button></div>';
    let retry = $("#analysis-retry", root);
    if (retry) retry.addEventListener("click", function () { analysisStart(); });
    return;
  }

  let rows = analysisFilteredRecords();
  let totals = analysisMetrics(rows);
  let chartRows = analysisAggregate(rows);
  let rangeButtons = ["Day", "Week", "Month"].map(function (range) {
    return '<button class="button ' + (analysisRange === range ? "button-primary" : "button-outline") + '" data-analysis-range="' + range + '">' + range + '</button>';
  }).join("");
  let metricOptions = ["Solar generation", "Prediction deviation", "Environmental readings"].map(function (name) {
    return '<option ' + (analysisMetric === name ? "selected" : "") + '>' + name + '</option>';
  }).join("");
  let tiles = [
    ["Test readings", totals.count],
    ["MAE", totals.mae == null ? "—" : totals.mae.toFixed(2) + " kW"],
    ["RMSE", totals.rmse == null ? "—" : totals.rmse.toFixed(2) + " kW"],
    ["R² score", totals.r2 == null ? "—" : (totals.r2 * 100).toFixed(2) + "%"],
    ["Unusual deviations", totals.unusual],
    ["Unusual deviation rate", totals.rate == null ? "—" : totals.rate.toFixed(2) + "%"],
    ["Environmental outlier readings", totals.environmental],
    ["Overloaded records", "Not measured"]
  ];
  let tileHtml = tiles.map(function (item) {
    return '<div class="tile"><div class="k">' + esc(item[0]) + '</div><div class="v" style="font-size:21px">' + esc(item[1]) + '</div></div>';
  }).join("");

  root.innerHTML = '<div class="page-content analysis-page">' +
    '<div class="page-title"><h1>Analysis</h1><p>Project-wide Random Forest test analysis for Plant 1 and Plant 2.</p></div>' +
    '<section class="panel"><div class="analysis-filters">' +
      '<div class="field"><span>Range</span><div class="segmented">' + rangeButtons + '</div></div>' +
      '<label class="field">Metric<select id="analysis-metric">' + metricOptions + '</select></label>' +
      '<label class="field">From<input type="date" id="analysis-from" value="' + esc(analysisFromDate) + '" min="' + analysisDate(analysisRecords[0].timestamp) + '" max="' + analysisDate(analysisRecords[analysisRecords.length - 1].timestamp) + '"></label>' +
      '<label class="field">To<input type="date" id="analysis-to" value="' + esc(analysisToDate) + '" min="' + analysisDate(analysisRecords[0].timestamp) + '" max="' + analysisDate(analysisRecords[analysisRecords.length - 1].timestamp) + '"></label>' +
      (analysisRange === "Day" ? '<label class="field">From time<input type="time" id="analysis-from-time" value="' + esc(analysisFromTime) + '"></label><label class="field">To time<input type="time" id="analysis-to-time" value="' + esc(analysisToTime) + '"></label>' : '') +
      '<button class="button button-primary" id="analysis-export-csv">' + icon("download", 14) + ' Export CSV</button>' +
      '<button class="button button-outline" id="analysis-export-pdf">' + icon("file-text", 14) + ' Export PDF</button>' +
    '</div><p class="muted small">Source: held-out historical ML test records · ' + analysisDate(analysisRecords[0].timestamp) + ' to ' + analysisDate(analysisRecords[analysisRecords.length - 1].timestamp) + ' · Both trained plants. These are not live readings.</p><p class="muted small"><b>Selected range:</b> ' + esc(analysisRangeInfo()) + '</p></section>' +
    '<div class="grid cols-4">' + tileHtml + '</div>' +
    '<section class="panel"><h3>' + esc(analysisMetric) + ' · overall project</h3><div class="chart-wrap tall" id="analysis-project-chart"></div><p class="muted small">Generation is summed across both plants at each timestamp. Environmental readings are averaged across available plant records.</p></section>' +
    '<section class="panel"><h3>Historical deviation overview · both plants</h3><div class="grid cols-3">' +
      '<div class="tile"><div class="k">Unusual deviations</div><div class="v">' + totals.unusual + '</div></div>' +
      '<div class="tile"><div class="k">Unusual deviation rate</div><div class="v">' + (totals.rate == null ? "—" : totals.rate.toFixed(2) + "%") + '</div></div>' +
      '<div class="tile"><div class="k">Environmental outlier readings</div><div class="v">' + totals.environmental + '</div></div>' +
    '</div><p class="muted small">Deviation and environmental outlier flags are screening signals, not proof of equipment faults. Demand and overload are not present in the trained ML test dataset.</p></section>' +
    '<section class="panel"><h3>Unusual deviation and environmental outlier records</h3><div class="table-scroll"><table><thead><tr><th>Timestamp</th><th>Plant</th><th>Actual kW</th><th>Predicted kW</th><th>Deviation kW</th><th>Unusual</th><th>Environment outlier</th><th>Review</th></tr></thead><tbody>' +
      (rows.filter(function (r) { return r.is_unusual_deviation || r.any_environmental_outlier; }).slice(0, 100).map(function (r) {
        return '<tr><td>' + esc(String(r.timestamp).replace("T", " ").slice(0, 16)) + '</td><td>' + (Number(r.plant_id) === 4135001 ? "Plant 1" : "Plant 2") + '</td><td>' + (analysisNumber(r.actual_generation) / 1000).toFixed(2) + '</td><td>' + (analysisNumber(r.predicted_generation) / 1000).toFixed(2) + '</td><td>' + (analysisNumber(r.deviation) / 1000).toFixed(2) + '</td><td>' + (r.is_unusual_deviation ? "Yes" : "No") + '</td><td>' + (r.any_environmental_outlier ? "Yes" : "No") + '</td><td>' + esc(r.review_status || "—") + '</td></tr>';
      }).join("") || '<tr><td colspan="8">No flagged records in this selected period.</td></tr>') +
    '</tbody></table></div><p class="muted small">Showing up to 100 flagged records in the selected period.</p></section>' +
    '<section class="panel"><h3>Plant-wise ML evaluation</h3><div class="table-scroll"><table><thead><tr><th>Plant</th><th>Test readings</th><th>MAE (kW)</th><th>RMSE (kW)</th><th>R²</th></tr></thead><tbody>' +
      [4135001, 4136001].map(function (id) {
        let part = rows.filter(function (r) { return Number(r.plant_id) === id; });
        let mm = analysisMetrics(part);
        return '<tr><td>' + (id === 4135001 ? "Plant 1" : "Plant 2") + '</td><td>' + mm.count + '</td><td>' + (mm.mae == null ? "—" : mm.mae.toFixed(2)) + '</td><td>' + (mm.rmse == null ? "—" : mm.rmse.toFixed(2)) + '</td><td>' + (mm.r2 == null ? "—" : (mm.r2 * 100).toFixed(2) + "%") + '</td></tr>';
      }).join("") +
    '</tbody></table></div></section>' +
    '<section class="panel"><div class="panel-head"><h3>CSV upload · analyze your own readings</h3><button class="button button-outline button-small" id="analysis-template">Download template</button></div><div class="dropzone"><p>Upload a CSV with a timestamp column and numeric columns such as actual_generation and predicted_generation.</p><input type="file" id="analysis-file" accept=".csv,text/csv"></div><div id="analysis-upload-result"></div></section>' +
    '</div>';

  let chart = $("#analysis-project-chart", root);
  if (chart && chartRows.length) drawChart(chart, analysisChartConfig(chartRows));
  $$("[data-analysis-range]", root).forEach(function (button) {
    button.addEventListener("click", function () { analysisApplyRange(this.getAttribute("data-analysis-range")); });
  });
  $("#analysis-metric", root).addEventListener("change", function () { analysisMetric = this.value; analysisRenderPage(); });
  $("#analysis-from", root).addEventListener("change", function () { analysisFromDate = this.value; analysisRenderPage(); });
  $("#analysis-to", root).addEventListener("change", function () { analysisToDate = this.value; analysisRenderPage(); });
  let fromTime = $("#analysis-from-time", root), toTime = $("#analysis-to-time", root);
  if (fromTime) fromTime.addEventListener("change", function () { analysisFromTime = this.value; analysisRenderPage(); });
  if (toTime) toTime.addEventListener("change", function () { analysisToTime = this.value; analysisRenderPage(); });
  $("#analysis-export-csv", root).addEventListener("click", analysisExportCsv);
  $("#analysis-export-pdf", root).addEventListener("click", analysisExportPdf);
  $("#analysis-template", root).addEventListener("click", analysisDownloadTemplate);
  $("#analysis-file", root).addEventListener("change", function () { if (this.files && this.files[0]) analysisReadUpload(this.files[0]); });
}

function analysisExportCsv() {
  let rows = analysisFilteredRecords();
  let header = ["timestamp", "plant_id", "actual_generation_w", "predicted_generation_w", "deviation_w", "unusual_deviation", "environmental_outlier", "irradiation", "ambient_temperature", "module_temperature"];
  let values = rows.map(function (r) { return [r.timestamp, r.plant_id, r.actual_generation, r.predicted_generation, r.deviation, r.is_unusual_deviation, r.any_environmental_outlier, r.irradiation, r.ambient_temperature, r.module_temperature]; });
  downloadCsv("SolarIQ_overall_ML_analysis_" + analysisFromDate + "_to_" + analysisToDate + ".csv", toCsv(header, values));
}

function analysisExportPdf() {
  let rows = analysisFilteredRecords();
  if (!rows.length) {
    alert("There are no ML test records in the selected range to include in the report.");
    return;
  }

  let totals = analysisMetrics(rows);
  let chart = $("#analysis-project-chart");
  let svg = chart ? chart.innerHTML : "";
  let plantRows = [4135001, 4136001].map(function (id) {
    let part = rows.filter(function (r) { return Number(r.plant_id) === id; });
    let mm = analysisMetrics(part);
    return '<tr><td>' + (id === 4135001 ? "Plant 1" : "Plant 2") + '</td><td>' + mm.count + '</td><td>' +
      (mm.mae == null ? "—" : mm.mae.toFixed(2)) + '</td><td>' +
      (mm.rmse == null ? "—" : mm.rmse.toFixed(2)) + '</td><td>' +
      (mm.r2 == null ? "—" : mm.r2.toFixed(4)) + '</td><td>' + mm.unusual + '</td><td>' +
      (mm.rate == null ? "—" : mm.rate.toFixed(2) + "%") + '</td></tr>';
  }).join("");

  let flagged = rows.filter(function (r) { return r.is_unusual_deviation || r.any_environmental_outlier; });
  let flaggedRows = flagged.slice(0, 150).map(function (r) {
    return '<tr><td>' + esc(String(r.timestamp).replace("T", " ").slice(0, 16)) + '</td><td>' +
      (Number(r.plant_id) === 4135001 ? "Plant 1" : "Plant 2") + '</td><td>' +
      (analysisNumber(r.actual_generation) / 1000).toFixed(2) + '</td><td>' +
      (analysisNumber(r.predicted_generation) / 1000).toFixed(2) + '</td><td>' +
      (analysisNumber(r.deviation) / 1000).toFixed(2) + '</td><td>' +
      (r.is_unusual_deviation ? "Yes" : "No") + '</td><td>' +
      (r.any_environmental_outlier ? "Yes" : "No") + '</td><td>' + esc(r.review_status || "—") + '</td></tr>';
  }).join("");

  let bestPlant = [4135001, 4136001].map(function (id) {
    let part = rows.filter(function (r) { return Number(r.plant_id) === id; });
    return { id: id, metrics: analysisMetrics(part) };
  }).filter(function (item) { return item.metrics.count > 0; });
  let summary = "The selected period contains " + totals.count + " held-out test readings across " +
    rows.filter(function (r) { return Number(r.plant_id) === 4135001; }).length + " Plant 1 records and " +
    rows.filter(function (r) { return Number(r.plant_id) === 4136001; }).length + " Plant 2 records. " +
    "The combined MAE is " + (totals.mae == null ? "not available" : totals.mae.toFixed(2) + " kW") +
    " and RMSE is " + (totals.rmse == null ? "not available" : totals.rmse.toFixed(2) + " kW") +
    ". " + totals.unusual + " readings (" + (totals.rate == null ? "—" : totals.rate.toFixed(2) + "%") +
    ") were flagged for unusual generation deviation, and " + totals.environmental +
    " readings were flagged for environmental outliers.";
  let rangeInfo = analysisRangeInfo();
  let win = window.open("", "_blank");
  if (!win) { alert("Allow pop-ups to export the PDF report."); return; }

  win.document.write('<!doctype html><html><head><meta charset="utf-8"><title>SolarIQ Detailed Analysis Report</title>' +
    '<style>' +
    'body{font:12px Arial,sans-serif;padding:28px;color:#202820;line-height:1.45}h1{font-size:24px;margin:0 0 6px}h2{font-size:16px;margin:22px 0 8px}h3{font-size:13px;margin:14px 0 6px}.muted{color:#5d6b62}.meta{margin:0 0 18px}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:9px;margin:14px 0}.card{border:1px solid #dfe5df;padding:10px;border-radius:7px;break-inside:avoid}.card b{font-size:10px;color:#607067}.card strong{display:block;font-size:19px;margin-top:5px}table{border-collapse:collapse;width:100%;margin:10px 0 16px;font-size:10px}td,th{border:1px solid #d9dfd9;padding:6px;text-align:left}th{background:#f1f4f0}svg{width:100%;height:auto;max-height:430px}.chart{border:1px solid #e1e6e1;padding:8px;border-radius:7px}.note{background:#f4f6f3;padding:10px;border-left:3px solid #718b70;margin:12px 0}.section{break-inside:avoid}.small{font-size:10px}@media print{body{padding:10mm}.no-break{break-inside:avoid}thead{display:table-header-group}tr{break-inside:avoid}}' +
    '</style></head><body>' +
    '<h1>SolarIQ · Detailed Project Analysis</h1>' +
    '<p class="meta muted">Selected dates: ' + esc(analysisFromDate) + ' to ' + esc(analysisToDate) +
    ' · Range: ' + esc(analysisRange) + ' · Metric view: ' + esc(analysisMetric) +
    '<br>Source: historical held-out Random Forest test records for Plant 1 and Plant 2. These are not live readings.</p>' +
    '<h2>1. Executive summary</h2><p>' + esc(summary) + '</p><p class="muted small">' + esc(rangeInfo) + '</p>' +
    '<h2>2. Overall ML evaluation metrics</h2><div class="cards">' +
    [['Test readings', totals.count], ['MAE', totals.mae == null ? "—" : totals.mae.toFixed(2) + " kW"], ['RMSE', totals.rmse == null ? "—" : totals.rmse.toFixed(2) + " kW"], ['R² score', totals.r2 == null ? "—" : totals.r2.toFixed(4)], ['Unusual deviations', totals.unusual], ['Unusual deviation rate', totals.rate == null ? "—" : totals.rate.toFixed(2) + "%"], ['Environmental outliers', totals.environmental], ['Overloaded records', "Not measured"]].map(function (item) {
      return '<div class="card"><b>' + esc(item[0]) + '</b><strong>' + esc(item[1]) + '</strong></div>';
    }).join("") +
    '</div><p class="muted small">MAE and RMSE are calculated from actual versus predicted solar generation in the selected test records. R² indicates how much of the variation in actual generation is explained by predictions for this selected subset.</p>' +
    '<h2>3. Plant-wise evaluation</h2><table><thead><tr><th>Plant</th><th>Test readings</th><th>MAE (kW)</th><th>RMSE (kW)</th><th>R²</th><th>Unusual deviations</th><th>Deviation rate</th></tr></thead><tbody>' + plantRows + '</tbody></table>' +
    '<h2>4. Overall project trend · ' + esc(analysisMetric) + '</h2><div class="chart">' + svg + '</div>' +
    '<p class="muted small">For solar generation, Plant 1 and Plant 2 actual and Random Forest predicted outputs are combined at each timestamp. Deviation and environmental charts show the selected metric for the same filtered period.</p>' +
    '<h2>5. Deviation and environmental overview</h2><p>' +
    'Unusual generation deviations: <b>' + totals.unusual + '</b>. Unusual deviation rate: <b>' +
    (totals.rate == null ? "—" : totals.rate.toFixed(2) + "%") + '</b>. Environmental outlier readings: <b>' +
    totals.environmental + '</b>.</p><div class="note">These flags identify readings that may deserve investigation. They do not independently prove an inverter fault or equipment failure. Overloaded consumer records and historical house, school or hospital demand are not measured by the current solar ML dataset.</div>' +
    '<h2>6. Flagged historical records</h2><p class="muted small">Showing up to 150 records in the selected period that were flagged for unusual deviation or an environmental outlier.</p>' +
    '<table><thead><tr><th>Timestamp</th><th>Plant</th><th>Actual kW</th><th>Predicted kW</th><th>Deviation kW</th><th>Unusual</th><th>Environment outlier</th><th>Review</th></tr></thead><tbody>' +
    (flaggedRows || '<tr><td colspan="8">No flagged records in this selected period.</td></tr>') + '</tbody></table>' +
    '<h2>7. Data limitations and interpretation</h2><ul>' +
    '<li>The report uses historical held-out test records supplied by the deployed ML API, not live inverter telemetry.</li>' +
    '<li>Only the selected date range and available test records are included. A Week or Month view cannot extend beyond the dates present in the dataset.</li>' +
    '<li>The current Random Forest model predicts solar generation. It does not predict consumer demand or identify overloads.</li>' +
    '<li>Consumer demand, supply-demand balance and overload conclusions require separate measured consumer data and are not inferred in this report.</li>' +
    '</ul><p class="muted small">Generated by SolarIQ Analysis. Use the browser print dialog to save this report as PDF.</p>' +
    '<script>window.onload=function(){setTimeout(function(){window.print()},500)};<\/script></body></html>');
  win.document.close();
}
function analysisDownloadTemplate() {
  downloadCsv("SolarIQ_analysis_upload_template.csv", toCsv(["timestamp", "actual_generation", "predicted_generation", "demand_kw"], []));
}

async function analysisReadUpload(file) {
  let holder = $("#analysis-upload-result");
  try {
    let parsed = parseCsv(await file.text());
    let numeric = parsed.headers.filter(function (name) {
      return parsed.rows.some(function (row) { return typeof row[name] === "number" && Number.isFinite(row[name]); });
    });
    if (!numeric.length) throw new Error("No numeric columns found.");
    let rows = parsed.rows;
    let stats = numeric.map(function (name) {
      let values = rows.map(function (r) { return Number(r[name]); }).filter(Number.isFinite);
      let total = values.reduce(function (a, b) { return a + b; }, 0);
      return { name: name, count: values.length, mean: values.length ? total / values.length : 0, max: values.length ? Math.max.apply(null, values) : 0 };
    });
    holder.innerHTML = '<p><b>' + esc(file.name) + '</b> · ' + rows.length + ' rows · user-uploaded data (separate from ML test results)</p><div class="table-scroll"><table><thead><tr><th>Column</th><th>Readings</th><th>Average</th><th>Peak</th></tr></thead><tbody>' +
      stats.map(function (s) { return '<tr><td>' + esc(s.name) + '</td><td>' + s.count + '</td><td>' + s.mean.toFixed(2) + '</td><td>' + s.max.toFixed(2) + '</td></tr>'; }).join("") +
      '</tbody></table></div><div class="chart-wrap tall" id="analysis-upload-chart"></div>';
    let series = numeric.map(function (name, i) { return { key: name, name: name, kind: "line", color: UPLOAD_PALETTE[i % UPLOAD_PALETTE.length], width: 2 }; });
    drawChart($("#analysis-upload-chart"), { type: "line", data: rows, xKey: parsed.headers[0], xInterval: Math.max(0, Math.floor(rows.length / 12)), series: series });
  } catch (error) {
    holder.innerHTML = '<p class="error-text">Could not analyze CSV: ' + esc(error.message) + '</p>';
  }
}

async function analysisStart() {
  let root = analysisRoot;
  if (root) root.innerHTML = '<div class="page-content"><h1>Analysis</h1><p>Loading real ML test readings for both plants...</p></div>';
  await analysisLoadRecords();
  analysisRenderPage();
}

function renderAnalysis(root) {
  analysisRoot = root;
  analysisStart();
}
