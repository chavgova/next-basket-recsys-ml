# Data preparation architecture

- The CLI validates and cleans both dataset workbook sheets, then builds invoices, shopping events, and chronological contexts with Polars.
- Each prepared run publishes versioned Parquet data, audit reports, and clustering transforms fitted on the initial 90 days by default. `current.json` points to the latest prepared version. 
- The supervised exporter builds candidate sets and labels (label 1 for products that appear in the next basket and 0 otherwise), adds checkout-time customer and interaction features, and uses the product snapshot available before that day's midnight.
- The exporter writes one Parquet file per anchor month
- The Airflow DAG calls the CLI to prepare a run and export its training and validation data. Dagster is planned for production training and batch inference.
- FastAPI and batch prediction share a predictor that validates the checkout timestamp and returns the products selected by a supplied classifier. The classifier will be connected in the modeling stage.
