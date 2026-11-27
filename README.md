# Food Delivery Analytics Pipeline

One command turns raw order logs into a clean dataset, an ML-ready matrix, a reusable preprocessor, tracked experiments and a dashboard.

    pip install -r requirements.txt
    python pipeline.py                      # synthetic data
    python pipeline.py --input orders.csv   # your own data

Expected columns: order_id, order_timestamp, restaurant_name, cuisine, zone, order_value,
distance_km, items_count, delivery_time_min, rating, payment_method, weather.

## Stages (all in pipeline.py)
| Stage | Function | What it does |
|---|---|---|
| Acquire | acquire | Reads a CSV or generates a messy synthetic log (missing times, duplicates, bad ratings) |
| Clean | clean | Dedupes, standardises text, nulls impossible values, imputes delivery time from distance band x peak/off-peak median, keeps an `is_delivery_imputed` flag |
| Validate | validate | 8 rule checks, saved to artifacts/validation_report.json |
| Features | add_features | order_hour, weekday, is_weekend, daypart, delivery_category (fast <=25, normal 25-40, slow 40-55, very_slow >55), speed_kmh, value_per_item |
| EDA | make_figures, make_insights | 7 charts and auto-written findings |
| ML-ready | build_preprocessor, train_models | Imputer + scaler + one-hot ColumnTransformer; time-based split; Ridge and gradient boosting vs median baseline |
| Tracking | Tracker | Append-only runs/experiments.jsonl with params, metrics, dataset hash |

## Outputs (output/)
data/raw_orders.csv, data/clean_orders.csv, data/ml_ready.csv, artifacts/preprocessor.joblib,
artifacts/validation_report.json, runs/experiments.jsonl, reports/dashboard.html

## Design choices
- Speed statistics and models use only orders with an observed delivery time; imputed rows stay in volume and rating analysis.
- Rating is not a model feature: it exists only after delivery (leakage).
- Reuse the preprocessor on new orders: `joblib.load("artifacts/preprocessor.joblib").transform(df[NUM + CAT])`.
