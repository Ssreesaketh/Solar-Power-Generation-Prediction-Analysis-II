# Required backend deployment fix for Plant 1 and Plant 2

The frontend ZIP alone cannot repair a deployed API response. The current browser message `Failed to fetch` can happen when the API throws an unhandled server error without CORS headers. The existing API used `app.add_middleware(CORSMiddleware, ...)`; this patch wraps the complete ASGI app so CORS headers are also attached to error responses.

## Apply this patch to the Render ML API service

1. Open the GitHub repository connected to `solariq-ml-api.onrender.com`.
2. Replace the deployed ML API entry file with this patched `ml_api.py` (or copy its changes into the actual module used by your Render start command).
3. Keep the existing `model.py`, `ml_models/model.pkl`, `ml_models/deviation_analysis_test.csv`, and other report files in their existing locations. Do not replace or delete the trained model.
4. Confirm the Render start command points to the module containing this app, for example `uvicorn ml_api:app --host 0.0.0.0 --port $PORT` if the file is named `ml_api.py`.
5. Deploy and wait until Render reports Live.

## Verify both plants

Open these URLs:

- `/diagnostics/anomalies` — must show record counts for both `4135001` and `4136001`.
- `/anomalies?plant_id=4135001&unusual_only=false&limit=5000`
- `/anomalies?plant_id=4136001&unusual_only=false&limit=5000`

Both anomaly endpoints should return JSON with a `records` array. If Plant 1 reports zero records, check that `deviation_analysis_test.csv` contains PLANT_ID 4135001. The source training predictions include both plant IDs, but the deployed deviation report must also contain both.

## Important

The frontend now calls the plant-specific endpoint directly and displays the exact HTTP/API error. The backend patch must be deployed to Render before the browser can be guaranteed to receive the real error response. A frontend-only ZIP cannot change the already deployed Render service.
