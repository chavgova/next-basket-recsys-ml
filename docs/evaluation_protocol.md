# Evaluation protocol

Predict at checkout using that customer's current and earlier completed events. Catalog eligibility and candidate popularity include all events completed by checkout, including events at the same timestamp. Exported product features use the snapshot from the start of the anchor day. The immediate next event (basket) is the target. Its distinct products are positive labels. Other eligible candidates are implicit negatives. Predictions are conditional on a later observed event.

| Target period (workbook wall time) | Anchor required for deployment comparison | Original contexts / customers | Deployment-valid contexts / customers | Median gap, original / deployment |
| --- | --- | ---: | ---: | ---: |
| Before 2011-08-01 | Prior checkout | 23,037 / 3,563 | 23,037 / 3,563 | 24.8 / 24.8 days |
| [2011-08-01, 2011-10-01) | At or after 2011-08-01 | 2,682 / 1,527 | 1,208 / 582 | 33.0 / 11.8 days |
| [2011-10-01, onward) | At or after 2011-10-01 | 4,844 / 2,265 | 2,725 / 1,110 | 24.3 / 10.0 days |

## Supervised datasets

Each row labels one candidate SKU for a checkout. All previously purchased SKUs are eligible. By default, add up to 10 unseen SKUs from the customer's favourite category and fill the remaining slots using popularity over the previous 30 days, up to 150 unseen SKUs total. The validation manifest reports candidate coverage before classification, including repeat and new-to-customer items.

Training retains every retrieved positive and samples popularity-weighted negatives. Validation and test keep the complete candidate pool and the full target basket for each checkout, including products that retrieval missed. Export the test split explicitly after model selection.

## Model evaluation

Each model bundle records its own cutoff K. Each checkout's unordered prediction of up to K distinct SKUs is compared with its full target basket from `contexts.parquet`, including SKUs the candidate generator missed. Use the same K when comparing models.

TwoTowerNN uses K=15, the median number of distinct products across 23,037 training baskets. The training mean was 19.6. Serving scores the candidate pool before applying K, so K controls how many products it returns. On 42 warmed local validation checkouts, median predictor latency was 137 ms at K=10 and 135 ms at K=15 with the selected model and candidate pool.

| Metric | Per-checkout calculation |
| --- | --- |
| Precision@K | Distinct target SKUs in the predicted basket divided by K (empty slots count as misses) |
| Recall@K | Distinct target SKUs in the predicted basket divided by the number of distinct SKUs in the full target basket |
| Hit Rate@K | 1 when the predicted basket contains any target SKU; 0 otherwise |
| Exact Match@K | 1 when both baskets contain exactly the same SKUs;  0 otherwise (target basket larger than K scores 0) |
| Jaccard@K | Number of shared SKUs divided by the number of distinct SKUs across both baskets |


Two-tower training gives positive and negative pairs equal total weight in its squared cosine-margin loss. The training curves show balanced pair accuracy, which gives each class equal weight. The epoch history also records raw accuracy and recall on positive pairs. These pair metrics use the midpoint between the negative margin and 1 as the classification threshold. Basket metrics in the evaluation report measure the selected top-K products.

After every epoch, the trainer measures checkout-averaged Recall@K against the full validation baskets. Each strict improvement replaces the staged `model.pt`. The first epoch wins a tie. The finished bundle records `best_epoch` in `manifest.json` and `validation_recall_at_k` for every epoch in `training_history.json`. Evaluation and serving both load the selected weights from `model.pt`.

## Candidate generation evaluation

The export manifest reports `target_recall` as total target SKU hits divided by total target SKUs across checkouts. It also reports repeat and discovery recall, mean candidates per checkout, and the number of checkouts with zero candidate hits.


## Selected two-tower settings

The selected configuration uses batch size 128, a 12-epoch cosine schedule, and a maximum learning rate of 0.0005. At K=15, the saved epoch-3 checkpoint reached 9.34% recall, 7.97% precision, and a 50.66% hit rate. The final epoch reached 8.56% recall. 