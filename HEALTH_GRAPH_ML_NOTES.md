# Plant Health page update

## What changed
- Replaced the historical anomaly detail table with an Expected vs Observed line graph.
- The Expected line uses `predicted_generation` from the deployed Random Forest evaluation report.
- The Observed line uses `actual_generation` from the same held-out test report.
- The Anomaly Scanner refreshes `/anomalies` for the selected plant and counts rows where `is_unusual_deviation` is true.
- Inspection form and inspection records were removed from this page.

## Summary cards and data honesty
- **Inverters in source data**: displays `inverter_count` only if that field is returned in the ML anomaly records; otherwise displays `—`.
- **Anomalies detected**: count of ML rows flagged by `is_unusual_deviation`.
- **Estimated energy shortfall**: sum of positive `(predicted_generation - actual_generation)` differences multiplied by 0.25 hours for 15-minute samples. It is a historical test-period estimate, not today's energy loss.
- **Open alerts**: displays `—` because the current ML API does not provide a live alert count.

The API's `/anomalies` endpoint explicitly returns held-out historical test-period deviation flags. Therefore, this page is an ML historical-evaluation view, not a live telemetry scan and not a fault diagnosis.

## Simple code flow
1. `api.js` requests `/anomalies?unusual_only=false&limit=5000`.
2. `health.js` filters records for the selected plant.
3. It sorts the rows by `target_time`.
4. It draws the two series with the existing `drawChart()` helper in `charts.js`.
5. The scan button refreshes the same API data and rerenders the page.
