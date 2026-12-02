# Analysis page update (v14)

## What the Analysis page uses
- The page reads `/anomalies?unusual_only=false&limit=5000` from the existing SolarIQ ML API.
- This endpoint returns the held-out Random Forest test report for both supported plants.
- The chart combines Plant 1 and Plant 2 by timestamp. Generation is summed across plants.
- MAE, RMSE and R² are calculated from actual and Random Forest predicted generation in the selected test records. Values are converted from watts to kW for display.
- Deviation flags, environmental outlier flags and review status come from the saved ML deviation report.
- CSV export downloads only the selected historical test records.
- CSV upload analyzes the user's own file separately; it does not merge uploaded data into the ML results.
- PDF export opens the browser print dialog. Choose "Save as PDF" to save the report with its chart and summary.

## Important source limitations
- The bundled ML dataset contains solar generation and environmental measurements, not historical house, school or hospital demand.
- The model does not contain a consumer-load or overload label. The page therefore shows overload records as "Not measured" instead of inventing a number.
- The test report currently spans 2020-06-13 through 2020-06-17. Date filters cannot create ML records outside that historical test period.
- These are held-out historical test readings, not live inverter telemetry.

## Code locations
- `frontend/js/pages/analysis.js`: page layout, filters, chart, calculations, CSV/PDF export and upload analysis.
- `frontend/css/style.css`: responsive Analysis page styling.
- No backend or Render deployment change is required; the page uses the existing `/anomalies` endpoint.
