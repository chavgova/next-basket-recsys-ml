# Data preparation architecture

- The CLI validates and cleans both dataset workbook sheets, then builds invoices, shopping events, and chronological contexts with Polars.
- Each prepared run publishes versioned Parquet data, audit reports, and clustering transforms fitted on the initial 90 days by default. `current.json` points to the latest prepared version. 
- The supervised exporter builds candidate sets and labels (label 1 for products that appear in the next basket and 0 otherwise), adds checkout-time customer and interaction features, and uses the product snapshot available before that day's midnight.
- The exporter writes one Parquet file per anchor month
- The Airflow DAG calls the CLI to prepare a run and export its training and validation data. Dagster is planned for production training and batch inference.
- The FastAPI route and batch CLI share the frequency predictor and prepared shopping events. The supervised models will add shared feature extraction, category-based retrieval and scoring for both serving paths.
- FastAPI loads the selected dataset version at startup
