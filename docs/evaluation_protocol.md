# Evaluation protocol

Predict at checkout using that customer's current and earlier completed events. Across customers, every event completed at exactly the anchor timestamp is available for catalog and popularity features. The immediate next event is the target. Its distinct products are positive labels. Other eligible candidates are implicit negatives. Predictions are conditional on a later observed event.

| Target period (workbook wall time) | Anchor required for deployment comparison | Original contexts / customers | Deployment-valid contexts / customers | Median gap, original / deployment |
| --- | --- | ---: | ---: | ---: |
| Before 2011-08-01 | Prior checkout | 23,037 / 3,563 | 23,037 / 3,563 | 24.8 / 24.8 days |
| [2011-08-01, 2011-10-01) | At or after 2011-08-01 | 2,682 / 1,527 | 1,208 / 582 | 33.0 / 11.8 days |
| [2011-10-01, onward) | At or after 2011-10-01 | 4,844 / 2,265 | 2,725 / 1,110 | 24.3 / 10.0 days |



The five rules use lifetime popularity, trailing popularity, the previous basket, personal frequency, and a repeat-first alternation of personal and recent global items. The recent window includes both the lower time bound and the anchor. The default candidate set unions personal history and the 100 most popular products over the last 90 days. The report measures item-weighted candidate recall and context-averaged Recall@K, Precision@K, NDCG@K, AP@K, repeat recall and discovery recall. All positives remain in the recall denominator. Precision counts empty slots as misses; AP@K divides by the smaller of K or target size. Repeat and discovery recall each average only over contexts with that label type.

## Metrics 