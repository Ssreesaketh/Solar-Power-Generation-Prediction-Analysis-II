// Application state.
// One plain object holds everything. When something changes we call a setter
// below, which updates state and redraws the page.
let state = {
  // the lists (they start with the values from data.js)
  plants: starterPlants,
  inspections: starterInspections,
  alerts: starterAlerts,
  schedules: starterSchedules,
  // only kept while the page is open
  scenarios: {},              // plantId -> scenario id
  slot: currentSlot(),        // current local 15-minute slot (0..95)
  selectedPlantId: "",
  sidebarOpen: false,
  // calculated from the values above (see recompute)
  calendarHoliday: "",
  model: {},                  // plantId -> { flags, day }
  analysis: {}                // plantId -> result of analyse()
};
if (state.plants.length > 0) { state.selectedPlantId = state.plants[0].id; }

// Name of the school holiday covering today (calendar entry or weekend), or "".
function holidayToday(schedules) {
  let now = new Date();
  let iso = todayLocalIso();
  for (let i = 0; i < schedules.length; i++) {
    let s = schedules[i];
    let last = s.end || s.start;
    if (s.start <= iso && iso <= last) { return s.kind + ": " + s.name; }
  }
  if (now.getDay() === 0 || now.getDay() === 6) { return "Weekend"; }
  return "";
}

function getSelectedPlant() {
  let plant = findById(state.plants, state.selectedPlantId);
  return plant || null;
}

function openAlertCount() {
  let count = 0;
  for (let i = 0; i < state.alerts.length; i++) {
    if (state.alerts[i].status === "Open") { count++; }
  }
  return count;
}

// CALLBACK: forEachPlant gets a function and calls it once for every plant.
const forEachPlant = (callback) => {
  for (let i = 0; i < state.plants.length; i++) {
    callback(state.plants[i]);
  }
};

// The first plant in the list that is not 'plant' (or null when there is only one plant).
const findOtherPlant = (plant) => {
  for (let i = 0; i < state.plants.length; i++) {
    if (state.plants[i].id !== plant.id) { return state.plants[i]; }
  }
  return null;
};

// Recompute only derived calendar state; measurement data comes from the API.
function recompute() {
  state.calendarHoliday = holidayToday(state.schedules);
  state.model = {};
  state.analysis = {};
  // No client-side simulation: only API responses may populate measured or
  // predicted generation values. Until then, pages render explicit empty states.
}


// ---- setters ---------------------------------------------------------------
// 'key' is a string (call by value). 'newList' is an array (call by reference):
// the page builds or changes the array, then hands it over to be saved.
function setSaved(key, newList, rerender) {
  state[key] = newList;
  recompute();
  if (rerender !== false) { renderApp(); }
}
function setPlants(list, rerender) { setSaved("plants", list, rerender); }
function setInspections(list, rerender) { setSaved("inspections", list, rerender); }
function setAlerts(list, rerender) { setSaved("alerts", list, rerender); }
function setSchedules(list, rerender) { setSaved("schedules", list, rerender); }

function setScenarios(newScenarios) {
  state.scenarios = newScenarios;
  recompute();
  renderApp();
}

// 'value' is a number: passed BY VALUE.
function setSlot(value, rerender) {
  state.slot = value;
  recompute();
  if (rerender !== false) { renderApp(); }
}

function setSelectedPlantId(id) {
  state.selectedPlantId = id;
  renderApp();
}

function navigate(path) {
  location.hash = "#" + path;
}

// Called by the plant form: edit an existing plant or register a new one.
// 'data' is an object (call by reference) - we read it and copy its fields.

function savePlant(data) {
  let list = [];

  if (data.id) {
    // Editing an existing plant: preserve its existing backend mapping.
    for (let i = 0; i < state.plants.length; i++) {
      let p = state.plants[i];

      if (p.id === data.id) {
        let updated = mergeInto(copyObject(p), data);
        list.push(updated);
      } else {
        list.push(p);
      }
    }

    setPlants(list, false);

  } else {
    // Registering a new plant: do not assign a trained backend ID.
    let created = mergeInto({}, data);

    created.id = "plant-" + Date.now();

    // Explicitly remove any accidental backend mapping.
    delete created.backendId;
    delete created.plantId;

    for (let i = 0; i < state.plants.length; i++) {
      list.push(state.plants[i]);
    }

    list.push(created);

    setPlants(list, false);
    state.selectedPlantId = created.id;
  }

  navigate("/plants");

  if (typeof loadForecasts === "function") {
    loadForecasts();
  }
}


recompute();
