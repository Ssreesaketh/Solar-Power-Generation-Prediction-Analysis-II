# SolarIQ ML Dashboard Edition

This package contains the SolarIQ frontend and an optional local proxy for the deployed Random Forest API.

Start here:
- `frontend/README.md` – run the website and understand its data sources.
- `frontend/EXPLAIN.md` – simple code and viva explanation.
- `LIVE_CODING.md` – common changes you can demonstrate during evaluation.
- `HOW_TO_CONNECT.md` – API verification and setup.

The dashboard now requests a sample 15-minute prediction for each supported plant and displays the prediction timestamp, model name and data source. These are actual model inference requests using bundled historical data, not live sensor measurements. The frontend defaults to `https://solariq-ml-api.onrender.com`. It does not contain trained model binaries or plant sensor telemetry. To make the dashboard genuinely live, connect a plant inverter/IoT gateway or a regularly updated telemetry API.


## Dashboard inverter count

The Dashboard displays **22 unique inverter IDs** for each supported plant. This count is based on distinct `SOURCE_KEY` values in the supplied Plant 1 and Plant 2 datasets. It describes dataset coverage only; it does not indicate how many inverters are currently online, connected, or healthy. If the datasets change, update `getDatasetInverterCount()` in `frontend/js/pages/dashboard.js`.

Dashboard timestamp note: the sample prediction's input and forecast timestamps belong to the historical dataset. The Dashboard separately displays the current local time when the sample prediction request was made. This keeps the demonstration timestamp honest and avoids presenting historical data as live telemetry.


## Plant Health graph update
See `HEALTH_GRAPH_ML_NOTES.md` for the data sources, calculations, and limitations of the Plant Health chart and anomaly scan.
