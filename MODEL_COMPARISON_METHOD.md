# SolarIQ model comparison benchmark

## Data used
The benchmark was run on the two uploaded merged inverter datasets:
- Plant 1 (PLANT_ID 4135001)
- Plant 2 (PLANT_ID 4136001)

The CSV files contained each full CSV row enclosed in quotation marks; the rows were parsed accordingly.

## Prediction task
Predict the next 15-minute plant-level AC_POWER from the current plant-level measurements and recent AC_POWER history.

Rows were aggregated by plant and timestamp:
- AC_POWER and DC_POWER: sum across inverters
- Ambient temperature, module temperature and irradiation: mean across inverters
- Inverter count: distinct SOURCE_KEY count

Only consecutive observations exactly 15 minutes apart were retained. Features included current AC/DC power, environmental measurements, inverter count, AC_POWER lags (1, 2 and 4 observations), and cyclical hour/day-of-year features.

## Evaluation
For each plant independently, observations were kept in chronological order. The first 80% trained each model and the final 20% were held out for testing. Predictions from both plants were combined for the reported metrics (1,279 test samples). Every model used the same features and split.

Models:
- Linear Regression
- Ridge Regression (alpha=1)
- Decision Tree Regressor (max_depth=12, min_samples_leaf=5)
- Random Forest Regressor (250 trees, max_depth=18, min_samples_leaf=3)

## Results
| Model | MAE (kW) | RMSE (kW) | R² |
|---|---:|---:|---:|
| Linear Regression | 1320.18 | 2138.43 | 0.9039 |
| Ridge Regression | 1327.90 | 2137.62 | 0.9040 |
| Decision Tree | 1289.01 | 2508.39 | 0.8678 |
| Random Forest | 1051.48 | 2115.54 | 0.9059 |

Lower MAE and RMSE are better; higher R² is better. In this benchmark, Random Forest is best on all three metrics.

## Important scope note
These are newly calculated offline comparison benchmark scores using the two uploaded CSV datasets and the methodology above. They are not the same as the pre-existing per-plant evaluation metrics returned by the deployed Render API. The Forecasting page labels the comparison accordingly so the two evaluations are not confused.
