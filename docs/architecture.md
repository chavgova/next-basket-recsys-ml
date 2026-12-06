# Data and prediction architecture

- The CLI validates and cleans both dataset workbook sheets, then builds invoices, shopping events, and chronological contexts with Polars.
- Each prepared run publishes versioned Parquet data, audit reports, and clustering transforms fitted on the initial 90 days by default. `current.json` points to the latest prepared version. 
- The supervised exporter builds candidate sets and labels (label 1 for products that appear in the next basket and 0 otherwise), adds checkout-time customer and interaction features, and uses the product snapshot available before that day's midnight.
- The exporter writes one Parquet file per anchor month. XGBoost reads the training shards in manifest feature order and saves its model and settings under the dataset run ID.
- The Airflow DAG calls the CLI to prepare a run and export train and validation data. XGBoost training depends on the train export.
- FastAPI and batch load an explicit model bundle and its prepared dataset. They share candidate generation and point-in-time features with the exporter, then select the highest-scoring SKUs for each checkout.
