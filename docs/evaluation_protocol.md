# Evaluation protocol

Predict at checkout using that customer's current and earlier completed events. Catalog eligibility and candidate popularity include all events completed by checkout, including events at the same timestamp. Exported product features use the snapshot from the start of the anchor day. The immediate next event (basket) is the target. Its distinct products are positive labels. Other eligible candidates are implicit negatives. Predictions are conditional on a later observed event.

| Target period (workbook wall time) | Anchor required for deployment comparison | Original contexts / customers | Deployment-valid contexts / customers | Median gap, original / deployment |
| --- | --- | ---: | ---: | ---: |
| Before 2011-08-01 | Prior checkout | 23,037 / 3,563 | 23,037 / 3,563 | 24.8 / 24.8 days |
| [2011-08-01, 2011-10-01) | At or after 2011-08-01 | 2,682 / 1,527 | 1,208 / 582 | 33.0 / 11.8 days |
| [2011-10-01, onward) | At or after 2011-10-01 | 4,844 / 2,265 | 2,725 / 1,110 | 24.3 / 10.0 days |

## Supervised datasets

Each row labels one candidate SKU for a checkout. All previously purchased SKUs are eligible. By default, add up to 25 unseen SKUs from each of the customer's three favourite categories and fill the remaining slots from recent popularity, up to 100 unseen SKUs total. The validation manifest reports candidate coverage before classification, including repeat and new-to-customer items.

Training retains every retrieved positive and samples popularity-weighted negatives. Validation and test keep the complete candidate pool and the full target basket for each checkout, including products that retrieval missed. Export the test split explicitly after model selection.

## Model evaluation

