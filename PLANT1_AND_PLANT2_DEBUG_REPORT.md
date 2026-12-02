# Plant 1 / Plant 2 scan debugging

- The configured frontend IDs are Plant 1 = 4135001 and Plant 2 = 4136001.
- The supplied model source declares both IDs as supported.
- The supplied held-out prediction CSV contains 474 Plant 1 rows and 476 Plant 2 rows.
- The browser `Failed to fetch` message is a network/CORS-level symptom; `/health` only proves the health route responds.
- The backend source used `add_middleware(CORSMiddleware)`. An unhandled server exception may be returned without CORS headers, causing the browser to hide the underlying HTTP 500 as `Failed to fetch`.
- This version adds an outer CORS wrapper, numeric PLANT_ID normalization, and `/diagnostics/anomalies` to inspect the deployed deviation report.
- This environment could not resolve/reach the live Render host during testing, so live deployment behavior cannot be certified until the backend patch is deployed.
