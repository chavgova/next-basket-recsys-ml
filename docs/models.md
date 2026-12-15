## Data

Predict at checkout using that customer's current and earlier completed events. Exported product features use the snapshot from the start of the anchor day. The immediate next event (basket) is the target. Its distinct products are positive labels. Other eligible candidates are implicit negatives. Predictions are conditional on a later observed event.

| Target period (workbook wall time) | Anchor required for deployment comparison | Original contexts / customers | Deployment-valid contexts / customers |
| --- | --- | ---: | ---: | 
| Before 2011-08-01 | Prior checkout | 23,037 / 3,563 | 23,037 / 3,563 |
| [2011-08-01, 2011-10-01) | At or after 2011-08-01 | 2,682 / 1,527 | 1,208 / 582 |
| [2011-10-01, onward) | At or after 2011-10-01 | 4,844 / 2,265 | 2,725 / 1,110  |


## Model evaluation metrics

| Metric | Per-checkout calculation |
| --- | --- |
| Precision@K | Distinct target SKUs in the predicted basket divided by K (empty slots count as misses) |
| Recall@K | Distinct target SKUs in the predicted basket divided by the number of distinct SKUs in the full target basket |
| Hit Rate@K | 1 when the predicted basket contains any target SKU; 0 otherwise |
| Exact Match@K | 1 when both baskets contain exactly the same SKUs;  0 otherwise (target basket larger than K scores 0) |
| Jaccard@K | Number of shared SKUs divided by the number of distinct SKUs across both baskets |


Two-tower training gives positive and negative pairs equal total weight in its squared cosine-margin loss. The training curves show balanced pair accuracy, which gives each class equal weight.


## XGBoost model

The gradient-boosted decision tree model uses all features in the supervised export (71 in the full-data comparison) and a binary logistic objective. It uses 100 estimators, a maximum depth of 7, a learning rate of 0.2, and the histogram tree method. The default is 10 products per basket. The comparison below used 15.

## Two-tower model

The customer tower receives customer and checkout-time features. The candidate tower receives product and customer–SKU interaction features. The towers have separate weights and different input widths. Both use hidden layers of 64, 64, and 32 units with ReLU and a final linear layer that outputs a 32-dimensional vector. Cosine similarity between the vectors gives the score for each customer–SKU pair.


The default margin is `m = 0.2`. For cosine score `s`, the positive loss is `(1 − s)²` and the negative loss is `max(0, s − m)²`. Pair accuracy uses a similarity threshold of 0.6 at this margin. Basket prediction selects the K highest-scoring candidates.
The selected configuration uses batch size 128, a 12-epoch cosine schedule, max learning rate of 0.0005, and top 15 products.

## XGBoost and two-tower validation comparison

Both models trained on the same data exports with 71 features and used the same candidate pool for all 1208 validation baskets. Both predicted up to 15 products per basket. The candidate pool contained 67.40% of actual next-basket items for both models.

| Validation metric | XGBoost | Two-tower |
| --- | ---: | ---: |
| Recall@15 | 21.96% | **23.58%** |
| Precision@15 | 17.11% | **17.81%** |
| Hit rate@15 | 71.19% | **71.77%** |
| Jaccard@15 | 9.07% | **9.62%** |
| Exact match@15 | 0.00% | 0.00% |
