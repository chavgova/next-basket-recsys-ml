# Initial architecture

- The CLI reads both workbook sheets, validates and cleans lines, then builds invoices, events and contexts with Polars.
- Each prepared run publishes Parquet and audit files together. `current.json` points to the latest completed version. Smoke runs retain the full ingestion and cleaning audits and sample complete customer histories downstream.
- Feature snapshots cover customer activity, product popularity and canonical descriptions, and customer–product recency and frequency. The configurable reference window starts at midnight on the first observed day and ends before model release. The default is 90 days with an exclusive end. Anchor-level customer features include only history through the checkout.
- Validation, batch scoring and FastAPI share the time-indexed history, candidates and ranking code. For a customer without known history, use recent popularity. The readiness route checks whether artifacts loaded at startup. Restart HTTP serving to switch dataset versions.
- Airflow calls the installed CLI in a separate environment. Its manual DAG prepares data and evaluates validation for the exact published run ID.

