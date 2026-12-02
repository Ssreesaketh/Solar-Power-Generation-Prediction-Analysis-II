// Energy Optimization & Management
// Solar supply comes from the Random Forest API. Consumer demand is estimated
// from the peak kW and units entered in Plant Management plus editable schedules.
// Demand profiles are planning assumptions, not ML predictions or meter readings.

const OPT_SCENARIOS = [
  { id: "normal", name: "Normal day", short: "Normal operating pattern", note: "Usual household, school and hospital demand." },
  { id: "hospital", name: "Case 1 · Hospital surge", short: "Higher hospital demand", note: "Hospital demand is increased by 30% for surge planning." },
  { id: "school", name: "Case 2 · School holiday", short: "Reduced school demand", note: "School demand is reduced to 12% of its normal active-day level." },
  { id: "combined", name: "Case 3 · Combined", short: "Hospital surge + school holiday", note: "Hospital surge and school holiday occur on the same day." }
];

const OPT_TYPES = ["house", "school", "hospital"];
const OPT_LABELS = { house: "Houses", school: "School", hospital: "Hospital" };
const OPT_ICONS = { house: "house", school: "graduation-cap", hospital: "hospital" };

let optimizationState = {
  scenario: "normal",
  minutes: 0,
  date: "",
  calendarType: "house",
  eventStart: "",
  eventEnd: "",
  eventName: "",
  prediction: null,
  predictionError: "",
  loading: false,
  loadedFor: ""
};

function initOptimization() {
  const now = new Date();
  optimizationState.scenario = "normal";
  optimizationState.minutes = now.getHours() * 60 + Math.floor(now.getMinutes() / 15) * 15;
  optimizationState.date = optToday();
  optimizationState.calendarType = "house";
  optimizationState.eventStart = optToday();
  optimizationState.eventEnd = optToday();
  optimizationState.eventName = "";
  optimizationState.prediction = null;
  optimizationState.predictionError = "";
  optimizationState.loading = false;
  optimizationState.loadedFor = "";
  loadOptimizationPrediction();
}

function optToday() {
  const d = new Date();
  return d.getFullYear() + "-" + String(d.getMonth() + 1).padStart(2, "0") + "-" + String(d.getDate()).padStart(2, "0");
}

function optReadPlans() {
  try {
    const all = JSON.parse(localStorage.getItem("solariq_energy_calendars") || "{}");
    return all && typeof all === "object" ? all : {};
  } catch (error) {
    return {};
  }
}

function optWritePlans(all) {
  try { localStorage.setItem("solariq_energy_calendars", JSON.stringify(all)); }
  catch (error) { console.warn("Could not save energy calendars", error); }
}

function optPlantPlans(plant) {
  const all = optReadPlans();
  return all[plant.id] || [];
}

function optSavePlantPlans(plant, events) {
  const all = optReadPlans();
  all[plant.id] = events;
  optWritePlans(all);
}

function optFormatTime(minutes) {
  return String(Math.floor(minutes / 60)).padStart(2, "0") + ":" +
    String(minutes % 60).padStart(2, "0");
}

function optNumber(value) {
  const n = Number(value);
  return Number.isFinite(n) ? n : 0;
}

function optConsumers(plant) {
  const totals = { house: 0, school: 0, hospital: 0 };
  const counts = { house: 0, school: 0, hospital: 0 };
  const list = plant && Array.isArray(plant.consumers) ? plant.consumers : [];
  for (let i = 0; i < list.length; i++) {
    const c = list[i];
    if (totals[c.type] === undefined) continue;
    totals[c.type] += Math.max(0, optNumber(c.peakKw)) * Math.max(1, optNumber(c.units) || 1);
    counts[c.type] += 1;
  }
  return { totals: totals, counts: counts, total: totals.house + totals.school + totals.hospital };
}

function optEventsFor(events, type, date) {
  return events.filter(function (event) {
    return event.type === type && event.start <= date && date <= (event.end || event.start);
  });
}

function optDemandFactor(type, minutes, date, scenario, events) {
  const hour = minutes / 60;
  let factor = 0;

  if (type === "house") {
    if (hour >= 5 && hour < 9) factor = 0.78;
    else if (hour >= 9 && hour < 16) factor = 0.48;
    else if (hour >= 16 && hour < 22) factor = 0.92;
    else factor = 0.58;
  } else if (type === "school") {
    const day = new Date(date + "T12:00:00").getDay();
    const weekday = day >= 1 && day <= 5;
    factor = weekday && hour >= 8 && hour < 16 ? 0.88 : 0.12;
    const holidays = optEventsFor(events, "school", date);
    if (holidays.length) factor = 0.12;
    if (scenario === "school" || scenario === "combined") factor = Math.min(factor, 0.12);
  } else {
    factor = hour >= 7 && hour < 22 ? 0.78 : 0.88;
    if (scenario === "hospital" || scenario === "combined") factor *= 1.30;
  }

  if (type === "house" && optEventsFor(events, "house", date).length) factor *= 1.10;
  if (type === "hospital" && optEventsFor(events, "hospital", date).length) factor *= 1.15;
  return factor;
}

function optDemandBreakdown(plant, events, scenario, minutes, date) {
  const consumers = optConsumers(plant);
  const result = {};
  let total = 0;
  for (let i = 0; i < OPT_TYPES.length; i++) {
    const type = OPT_TYPES[i];
    const factor = optDemandFactor(type, minutes, date, scenario, events);
    const demand = consumers.totals[type] * factor;
    result[type] = { peak: consumers.totals[type], factor: factor, demand: demand, count: consumers.counts[type] };
    total += demand;
  }
  result.total = total;
  result.peakTotal = consumers.total;
  return result;
}

function optPredictionValue() {
  if (!optimizationState.prediction) return null;
  // Solar dataset AC_POWER is recorded in watts; consumer peak loads are entered in kW.
  const value = Number(optimizationState.prediction.predicted_ac_power);
  return Number.isFinite(value) ? Math.max(0, value) : null;
}

async function loadOptimizationPrediction() {
  const plant = getSelectedPlant();
  if (!plant || typeof getBackendPlantId !== "function" || !getBackendPlantId(plant)) {
    optimizationState.prediction = null;
    optimizationState.predictionError = "This plant is not connected to a trained ML model.";
    return;
  }
  const key = String(plant.id);
  optimizationState.loadedFor = key;
  optimizationState.loading = true;
  optimizationState.predictionError = "";
  if (typeof renderApp === "function" && location.hash.indexOf("/optimization") >= 0) renderApp();
  try {
    optimizationState.prediction = await getSamplePrediction(plant);
    optimizationState.predictionError = "";
  } catch (error) {
    optimizationState.prediction = null;
    optimizationState.predictionError = error.message || "ML forecast unavailable.";
  }
  optimizationState.loading = false;
  if (typeof renderApp === "function" && location.hash.indexOf("/optimization") >= 0 && getSelectedPlant() && String(getSelectedPlant().id) === key) renderApp();
}

function optSvgBars(demand, supply) {
  const types = ["house", "school", "hospital"];
  const colors = { house: "#6d9fca", school: "#e4b34f", hospital: "#d97870" };
  const max = Math.max(1, demand.total, supply || 0);
  const width = 520;
  const baseY = 118;
  let bars = "";
  for (let i = 0; i < types.length; i++) {
    const type = types[i];
    const value = demand[type].demand;
    const h = value / max * 88;
    const x = 36 + i * 166;
    bars += '<rect x="' + x + '" y="' + (baseY - h) + '" width="82" height="' + h + '" rx="5" fill="' + colors[type] + '"/>' +
      '<text x="' + (x + 41) + '" y="139" text-anchor="middle" font-size="11" fill="currentColor">' + OPT_LABELS[type] + '</text>' +
      '<text x="' + (x + 41) + '" y="' + Math.max(12, baseY - h - 7) + '" text-anchor="middle" font-size="11" font-weight="700" fill="currentColor">' + value.toFixed(1) + '</text>';
  }
  const supplyY = supply === null ? null : baseY - supply / max * 88;
  const supplyLine = supplyY === null ? "" :
    '<line x1="18" y1="' + supplyY + '" x2="500" y2="' + supplyY + '" stroke="#5c963b" stroke-width="2" stroke-dasharray="6 4"/>' +
    '<text x="500" y="' + Math.max(11, supplyY - 5) + '" text-anchor="end" font-size="10" fill="#47772f">ML supply ' + supply.toFixed(1) + ' kW</text>';
  return '<svg viewBox="0 0 ' + width + ' 150" role="img" aria-label="Estimated demand by consumer type and ML supply forecast" style="width:100%;height:auto;display:block">' +
    '<line x1="18" y1="' + baseY + '" x2="502" y2="' + baseY + '" stroke="currentColor" opacity=".25"/>' +
    supplyLine + bars + '</svg>';
}

function optCalendarPanel(plant, events, type) {
  const rows = events.filter(function (event) { return event.type === type; })
    .sort(function (a, b) { return a.start.localeCompare(b.start); });
  const typeOptions = type === "school"
    ? ["Holiday", "Festival", "Vacation", "Exam"]
    : type === "hospital"
      ? ["Holiday", "Festival", "Surge", "Staffing change"]
      : ["Holiday", "Festival", "Vacation", "High occupancy"];
  const optionsHtml = typeOptions.map(function (label) {
    return '<option value="' + esc(label) + '">' + esc(label) + '</option>';
  }).join("");
  let rowsHtml = rows.length ? rows.map(function (event) {
    return '<tr><td>' + esc(event.start) + (event.end && event.end !== event.start ? ' → ' + esc(event.end) : '') +
      '</td><td><span class="opt-tag">' + esc(event.eventType || "Event") + '</span></td><td>' + esc(event.name) + '</td>' +
      '<td><button class="icon-btn" type="button" data-opt-delete="' + esc(event.id) + '" aria-label="Delete calendar event">' + icon("trash-2", 13) + '</button></td></tr>';
  }).join("") : '<tr><td colspan="4" class="muted small">No calendar entries yet.</td></tr>';
  return '<section class="opt-calendar-card">' +
    '<div class="opt-calendar-title"><h3>' + OPT_LABELS[type] + ' calendar (consumer_schedules)</h3>' + icon("calendar-days", 18) + '</div>' +
    '<form class="opt-calendar-form" data-opt-calendar-form="' + type + '">' +
      '<label>From<input type="date" name="start" required></label>' +
      '<label>To<input type="date" name="end"></label>' +
      '<label>Type<select name="eventType">' + optionsHtml + '</select></label>' +
      '<label>Name<input name="name" placeholder="e.g. ' + (type === "school" ? "Diwali" : type === "hospital" ? "Emergency surge" : "Family event") + '" required></label>' +
      '<button class="button button-primary button-small" type="submit">' + icon("plus", 13) + ' Add</button>' +
    '</form>' +
    '<div class="table-scroll"><table class="opt-calendar-table"><thead><tr><th>Dates</th><th>Type</th><th>Name</th><th></th></tr></thead><tbody>' + rowsHtml + '</tbody></table></div>' +
    '<p class="opt-note">' + (type === "school"
      ? "A holiday or vacation covering the selected day reduces estimated school demand."
      : type === "hospital"
        ? "A surge or staffing event covering the selected day adjusts estimated hospital demand."
        : "A house event covering the selected day adjusts estimated household demand.") + '</p>' +
    '</section>';
}
function renderOptimization(root) {
  const plant = getSelectedPlant();
  if (!plant) return renderNoPlantState(root);
  const events = optPlantPlans(plant);
  const consumers = optConsumers(plant);
  const scenario = optimizationState.scenario;
  const selectedScenario = OPT_SCENARIOS.find(function (item) { return item.id === scenario; }) || OPT_SCENARIOS[0];
  const minutes = optimizationState.minutes;
  const date = optimizationState.date || optToday();
  const demand = optDemandBreakdown(plant, events, scenario, minutes, date);
  const supply = optPredictionValue();
  const balance = supply === null ? null : supply - demand.total;
  const supplyLabel = supply === null ? "Not available" : supply.toFixed(1) + " kW";
  const demandLabel = demand.total.toFixed(1) + " kW";
  const balanceLabel = balance === null ? "Not available" : Math.abs(balance).toFixed(1) + " kW " + (balance >= 0 ? "surplus" : "deficit");
  const scenarioButtons = OPT_SCENARIOS.map(function (item) {
    return '<button type="button" class="opt-scenario ' + (item.id === scenario ? "active" : "") + '" data-opt-scenario="' + item.id + '">' +
      '<b>' + esc(item.name) + '</b><small>' + esc(item.short) + '</small></button>';
  }).join("");
  const consumerCards = OPT_TYPES.map(function (type) {
    return '<div class="opt-consumer"><div><span class="opt-dot ' + type + '"></span><b>' + OPT_LABELS[type] + '</b></div>' +
      '<strong>' + demand[type].demand.toFixed(1) + ' <small>kW</small></strong>' +
      '<small>' + demand[type].peak.toFixed(1) + ' kW peak · ' + demand[type].count + ' entries · ' + Math.round(demand[type].factor * 100) + '% profile</small></div>';
  }).join("");
  const timeValue = optFormatTime(minutes);
  const predictionNote = optimizationState.loading
    ? "Requesting the Random Forest sample forecast…"
    : optimizationState.prediction
      ? "Random Forest · converted from dataset W to kW · " + (optimizationState.prediction.forecast_timestamp || "forecast time not supplied") + " · " + (optimizationState.prediction.data_source || "historical dataset sample")
      : optimizationState.predictionError || "No ML forecast returned.";
  const demandMessage = consumers.total > 0
    ? "Demand is estimated from consumer peak kW × units, adjusted by the selected time profile and calendar."
    : "No connected consumers are configured. Add Houses, Schools and Hospitals in Plant Management to calculate demand.";
  const balanceClass = balance === null ? "" : balance >= 0 ? "surplus" : "deficit";


  root.innerHTML = '<div class="page-content opt-page">' +
    '<style>' +
      '.opt-page .opt-scenarios{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px}.opt-page .opt-scenario{border:1px solid var(--border,#e5e9e3);border-radius:9px;padding:12px;text-align:left;background:var(--surface,#fff);color:inherit;cursor:pointer;min-height:70px}.opt-page .opt-scenario.active{border:2px solid var(--primary,#5b8d43);background:var(--surface-soft,#f2f7ee)}.opt-page .opt-scenario small,.opt-page .opt-consumer small,.opt-page .opt-event small{display:block;color:var(--muted,#718078);font-size:11px;margin-top:5px}.opt-page .opt-time-row{display:flex;align-items:center;gap:12px}.opt-page .opt-time-row input{flex:1}.opt-page .opt-time-value{font-size:19px;font-weight:800;min-width:58px}.opt-page .opt-metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}.opt-page .opt-metric,.opt-page .opt-consumer,.opt-page .opt-calendar-card{border:1px solid var(--border,#e5e9e3);border-radius:10px;padding:13px;background:var(--surface,#fff)}.opt-page .opt-metric span{display:block;color:var(--muted,#718078);font-size:12px}.opt-page .opt-metric strong{display:block;font-size:24px;margin:7px 0 2px}.opt-page .opt-metric small{color:var(--muted,#718078)}.opt-page .opt-metric.balance{background:#fff8f5}.opt-page .opt-metric.balance.surplus{background:#f3f8f0}.opt-page .opt-consumers{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}.opt-page .opt-consumer strong{display:block;font-size:23px;margin:10px 0 4px}.opt-page .opt-dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px}.opt-page .opt-dot.house{background:#6d9fca}.opt-page .opt-dot.school{background:#e4b34f}.opt-page .opt-dot.hospital{background:#d97870}.opt-page .opt-charts{display:grid;grid-template-columns:1fr 1fr;gap:14px}.opt-page .opt-note{font-size:12px;color:var(--muted,#718078);line-height:1.55}.opt-page .opt-calendar-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}.opt-page .opt-calendar-card{grid-column:1/-1}.opt-page .opt-calendar-title{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}.opt-page .opt-calendar-card h3{font-size:15px;margin:0}.opt-page .opt-calendar-form{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px 14px;align-items:end;margin-bottom:12px}.opt-page .opt-calendar-form label{font-size:12px;color:var(--muted,#718078);font-weight:600}.opt-page .opt-calendar-form input,.opt-page .opt-calendar-form select{display:block;width:100%;margin-top:5px;min-width:0;min-height:42px}.opt-page .opt-calendar-form button{min-height:38px}.opt-page .opt-calendar-table{width:100%;border-collapse:collapse;font-size:13px}.opt-page .opt-calendar-table th,.opt-page .opt-calendar-table td{padding:10px 8px;text-align:left;border-bottom:1px solid var(--border,#edf0ec)}.opt-page .opt-calendar-table th{font-size:11px;color:var(--muted,#718078);text-transform:uppercase}.opt-page .opt-calendar-table td:last-child{text-align:right}.opt-page .opt-calendar-card .opt-note{margin-top:10px}.opt-page .opt-tag{display:inline-block;border-radius:20px;padding:4px 8px;font-size:11px;background:#edf5e9;color:#426b37}.opt-page .opt-warning{padding:10px 12px;border-radius:8px;background:#fff7e8;color:#76551d;font-size:12px;line-height:1.5}.opt-page .opt-actions{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.opt-page .opt-chart-panel{min-width:0}@media(max-width:850px){.opt-page .opt-scenarios{grid-template-columns:repeat(2,minmax(0,1fr))}.opt-page .opt-metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.opt-page .opt-calendar-form{grid-template-columns:1fr 1fr}.opt-page .opt-calendar-grid{grid-template-columns:1fr}.opt-page .opt-charts{grid-template-columns:1fr}}@media(max-width:560px){.opt-page .opt-consumers{grid-template-columns:1fr}.opt-page .opt-time-row{flex-wrap:wrap}}' +
    '</style>' +
    '<div class="page-title"><h1>Energy Optimization</h1><p>Plan solar supply against house, school and hospital demand for ' + esc(plant.name) + '.</p></div>' +

    '<section class="panel"><div class="panel-head"><div><h2>Day scenarios</h2><p class="muted small">Choose a planning case for the selected day.</p></div><span class="opt-tag">Selected: ' + esc(selectedScenario.name) + '</span></div>' +
      '<div class="opt-scenarios">' + scenarioButtons + '</div>' +
      '<p class="opt-note" style="margin-top:10px">' + esc(selectedScenario.note) + '</p>' +
      '<div class="opt-time-row" style="margin-top:12px"><label for="opt-date">Date</label><input id="opt-date" type="date" value="' + esc(date) + '" style="max-width:160px"><label for="opt-time">Time of day</label><input id="opt-time" type="range" min="0" max="1425" step="15" value="' + minutes + '"><strong class="opt-time-value" id="opt-time-value">' + timeValue + '</strong><button type="button" class="button button-outline button-small" id="opt-now">Now</button></div>' +
    '</section>' +

    '<section class="opt-metrics">' +
      '<div class="opt-metric"><span>Solar generation · ML forecast</span><strong>' + supplyLabel + '</strong><small>' + (supply === null ? "Unavailable" : "15-minute Random Forest prediction") + '</small></div>' +
      '<div class="opt-metric"><span>Total consumer demand</span><strong>' + demandLabel + '</strong><small>Estimated from registered consumer loads</small></div>' +
      '<div class="opt-metric"><span>Demand forecast</span><strong>' + demandLabel + '</strong><small>For ' + timeValue + ' · scenario-adjusted</small></div>' +
      '<div class="opt-metric balance ' + balanceClass + '"><span>Supply-demand balance</span><strong>' + balanceLabel + '</strong><small>' + (balance === null ? "Needs an ML forecast" : balance >= 0 ? "Estimated supply exceeds demand" : "Estimated demand exceeds supply") + '</small></div>' +
    '</section>' +

    '<section class="panel"><div class="panel-head"><div><h2>Consumer demand</h2><p class="muted small">Demand split at ' + timeValue + '</p></div></div>' +
      '<div class="opt-consumers">' + consumerCards + '</div><p class="opt-note" style="margin-top:10px">' + esc(demandMessage) + '</p></section>' +

    '<div class="opt-charts">' +
      '<section class="panel opt-chart-panel"><h2>Generation vs demand</h2><p class="muted small">One ML forecast point compared with scenario-based consumer demand.</p>' +
        optSvgBars(demand, supply) +
        '<p class="opt-note">' + esc(predictionNote) + '</p></section>' +
      '<section class="panel opt-chart-panel"><h2>Predicted conditions</h2><div class="cond"><span class="note-icon ok">' + icon("sun", 15) + '</span><div><b>Solar generation</b><small>' + esc(supplyLabel) + ' · Random Forest</small></div></div>' +
        '<div class="cond"><span class="note-icon info">' + icon("users", 15) + '</span><div><b>Consumer demand</b><small>' + esc(demandLabel) + ' · schedule-adjusted estimate</small></div></div>' +
        '<div class="cond"><span class="note-icon ' + (balance !== null && balance < 0 ? "warn" : "ok") + '">' + icon(balance !== null && balance < 0 ? "alert-triangle" : "activity", 15) + '</span><div><b>' + (balance !== null && balance < 0 ? "Potential deficit" : "Supply position") + '</b><small>' + esc(balanceLabel) + '</small></div></div>' +
        '<p class="opt-note">The ML model forecasts plant AC power only. Consumer demand is calculated from the peak kW and unit counts entered in Plant Management; it is not an ML demand forecast.</p>' +
      '</section>' +
    '</div>' +

    '<section class="panel"><div class="panel-head"><div><h2>Case comparison at ' + timeValue + '</h2><p class="muted small">All four scenarios use the same registered consumer loads and selected time.</p></div></div>' +
      '<div class="table-scroll"><table><thead><tr><th>Scenario</th><th class="num">House kW</th><th class="num">School kW</th><th class="num">Hospital kW</th><th class="num">Total demand</th><th class="num">Balance vs ML supply</th></tr></thead><tbody>' +
      OPT_SCENARIOS.map(function (item) {
        const row = optDemandBreakdown(plant, events, item.id, minutes, date);
        const bal = supply === null ? null : supply - row.total;
        return '<tr' + (item.id === scenario ? ' class="selected-model-row"' : '') + '><td><b>' + esc(item.name) + '</b></td>' +
          '<td class="num">' + row.house.demand.toFixed(1) + '</td><td class="num">' + row.school.demand.toFixed(1) + '</td><td class="num">' + row.hospital.demand.toFixed(1) + '</td>' +
          '<td class="num"><b>' + row.total.toFixed(1) + '</b></td><td class="num">' + (bal === null ? "—" : (bal >= 0 ? "+" : "") + bal.toFixed(1) + " kW") + '</td></tr>';
      }).join("") +
      '</tbody></table></div><p class="opt-note">Scenario comparisons are planning estimates. Only the solar supply value is returned by the connected Random Forest API.</p></section>' +

    '<section class="panel"><div class="panel-head"><div><h2>Consumer calendars & schedules</h2><p class="muted small">Manage events separately for houses, schools and hospitals.</p></div></div>' +
      '<div class="opt-calendar-grid">' +
        optCalendarPanel(plant, events, "house") +
        optCalendarPanel(plant, events, "school") +
        optCalendarPanel(plant, events, "hospital") +
      '</div></section>' +

    '<p class="opt-warning">Data honesty: the connected Random Forest API currently returns a single 15-minute forecast based on the latest bundled historical sample, not a live full-day forecast. This page does not invent a 24-hour ML curve. Demand profiles are transparent planning assumptions and can be revised as real consumer meter data becomes available.</p>' +
  '</div>';

  const timeSlider = root.querySelector("#opt-time");
  const timeValueEl = root.querySelector("#opt-time-value");
  timeSlider.addEventListener("input", function () {
    optimizationState.minutes = Number(this.value);
    timeValueEl.textContent = optFormatTime(optimizationState.minutes);
  });
  timeSlider.addEventListener("change", function () { renderOptimization(root); });
  root.querySelector("#opt-date").addEventListener("change", function () {
    optimizationState.date = this.value || optToday();
    renderOptimization(root);
  });
  root.querySelector("#opt-now").addEventListener("click", function () {
    const now = new Date();
    optimizationState.minutes = now.getHours() * 60 + Math.floor(now.getMinutes() / 15) * 15;
    optimizationState.date = optToday();
    renderOptimization(root);
  });
  root.querySelectorAll("[data-opt-scenario]").forEach(function (button) {
    button.addEventListener("click", function () {
      optimizationState.scenario = this.getAttribute("data-opt-scenario");
      renderOptimization(root);
    });
  });

  root.querySelectorAll("[data-opt-calendar-form]").forEach(function (form) {
    form.addEventListener("submit", function (event) {
      event.preventDefault();
      const values = new FormData(form);
      const type = form.getAttribute("data-opt-calendar-form");
      const start = String(values.get("start") || "");
      const end = String(values.get("end") || start);
      const name = String(values.get("name") || "").trim();
      const eventType = String(values.get("eventType") || "Event");
      if (!start || !name || end < start) {
        alert("Enter an event name and a valid date range.");
        return;
      }
      const next = optPlantPlans(plant);
      next.push({ id: "opt-" + Date.now(), type: type, start: start, end: end, name: name, eventType: eventType });
      optSavePlantPlans(plant, next);
      renderOptimization(root);
    });
  });
  root.querySelectorAll("[data-opt-delete]").forEach(function (button) {
    button.addEventListener("click", function () {
      const id = this.getAttribute("data-opt-delete");
      optSavePlantPlans(plant, optPlantPlans(plant).filter(function (event) { return event.id !== id; }));
      renderOptimization(root);
    });
  });
}
