# Plant 1 anomaly scan fix

The Health page now loads the combined ML anomaly report first and filters records using the actual `PLANT_ID` returned by the ML API. If the combined report cannot be loaded or contains no records for the selected plant, it tries the plant-specific `/anomalies?plant_id=...` endpoint.

This avoids depending exclusively on the server-side Plant 1 filter. It does not create anomaly values: all records still come from the deployed ML API's historical deviation report.

The graph and scan cards continue to use the selected plant's filtered records. The overall deviation summary remains sourced from `/analysis/deviations`.
