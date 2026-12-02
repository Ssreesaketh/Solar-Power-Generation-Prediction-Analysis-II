# Plant 1 anomaly scan network/fallback fix

The scan now reuses the combined anomaly report already fetched during app startup. It filters that report by the selected plant's backend ID (Plant 1: 4135001; Plant 2: 4136001). A valid combined report with zero Plant 1 records is treated as a completed zero-record scan rather than triggering a second request.

If no cached report exists, the page requests the combined report once. It only tries the plant-specific endpoint if the combined request itself failed. Network/CORS failures now show a clearer message.

All anomaly data still comes from the ML API. This frontend change cannot repair an unavailable Render deployment or a backend CORS/network outage.
