# Data and prediction architecture

- The CLI validates and cleans both dataset workbook sheets, then builds invoices, shopping events, and chronological contexts with Polars.
- Each prepared run publishes versioned Parquet data, audit reports, and clustering transforms fitted on the initial 90 days by default. `current.json` points to the latest prepared version. 
- The supervised exporter builds candidate sets and labels (label 1 for products that appear in the next basket and 0 otherwise), adds checkout-time customer and interaction features, and uses the product snapshot available before that day's midnight.
- The exporter writes one Parquet file per anchor month. Both models train on every feature in the export schema. XGBoost reads the features in export order. The two-tower model groups checkout and customer features on the customer side, with product features and customer–SKU history on the candidate side. The two-tower model therefore scores the same SKU with different candidate inputs for different customers.
- The Airflow DAG calls the CLI to prepare a run, export train and validation data, train the configured model, and evaluate it on validation.
- FastAPI and batch load an explicit model bundle and its prepared dataset. They share candidate generation and point-in-time features with the exporter, then select the highest-scoring SKUs for each checkout.
