# SolarIQ – quick live-coding guide

## 1. Change the API URL

Open `frontend/js/api.js`. Edit the `API_URL` constant at the top. No other file needs the backend address changed.

## 2. Add a button

In the relevant page's render function, add a button to the HTML string:

```js
'<button id="my-button">Click me</button>'
```

After assigning the HTML to `root.innerHTML`, attach its event:

```js
const button = root.querySelector("#my-button");
button.addEventListener("click", function () {
  alert("Button clicked");
});
```

## 3. Call an API endpoint

```js
async function loadModelInfo() {
  try {
    const response = await fetch(API_URL + "/model-info");
    if (!response.ok) throw new Error("Request failed");
    const data = await response.json();
    console.log(data);
  } catch (error) {
    console.error(error.message);
  }
}
```

## 4. Explain async/await

`fetch()` starts a request and returns a Promise. `await` pauses this async function until the response arrives. `response.json()` reads the JSON body. `try/catch` handles network or server errors.

## 5. Explain the prediction flow

The Forecasting page calls `getSamplePrediction(plant)`. That function requests `/predict/sample/{plant_id}`. The backend uses bundled historical readings and its trained Random Forest model to return a sample result. It is not a live sensor forecast.

For a live one-step prediction, the API's `predictFromHistory(history)` helper sends 97 consecutive 15-minute readings to `POST /predict`. A sensor/data-feed integration is still needed to collect and supply those readings.

## 6. Run prediction from a CSV

The Forecasting page reads 97 rows from a selected CSV, checks required columns and 15-minute spacing, then calls `predictFromHistory(history)`. The helper sends the readings as JSON to `POST /predict`. The result is a one-interval-ahead model prediction.
