# Point-in-time features

| Group | Feature | Definition |
| --- | --- | --- |
| Customer | `history_event_count` | Completed shopping events through the anchor, counting merged invoices as one event. |
| Customer | `customer_tenure_days` | Fractional days from the first observed event to the latest event through the anchor. |
| Customer | `customer_total_spend` | Historical purchase value |
| Customer | `customer_mean_event_value` | Average event value |
| Customer | `customer_mean_basket_size` | Average distinct products per event |
| Customer | `customer_unique_skus` | Number of historically purchased SKUs |
| Customer | `customer_repeat_ratio` | Repeat SKU incidences divided by all SKU incidences across events. Each SKU counts at most once per event. |
| Customer | `customer_mean_gap_days` | Mean fractional days between consecutive events. Null before a second event. |
| Customer | `customer_median_gap_days` | Median fractional days between consecutive events. Null before a second event. |
| Customer | `cadence_available` | Whether an inter-event gap exists |
| Product | `product_event_count` | Historical number of events containing SKU |
| Product | `product_event_count_90d` | Events containing the SKU in the 90-day window ending at the product feature's as-of timestamp. |
| Product | `product_unique_customers` | Historical distinct purchasers |
| Product | `product_age_days` | Time since first observed sale |
| Product | `product_last_price` | Latest observed unit price from completed invoice lines. Ties use line timestamp, then highest invoice ID and unit price. |
| Interaction | `purchased_before` | Whether the customer has purchased the SKU by the anchor, including the anchor basket. |
| Interaction | `customer_product_event_count` | Historical events containing SKU |
| Interaction | `customer_product_frequency` | SKU event count divided by customer event count |
| Interaction | `customer_product_recency_days` | Fractional days from the most recent purchase of the SKU to the anchor. Null for unseen pairs. |
| Interaction | `product_in_last_event` | Whether the SKU appears in the latest observed event through the anchor. |
| Interaction | `customer_product_count_last_3` | Number of the customer’s last three shopping events containing the SKU, including the anchor. |
| Interaction | `customer_product_mean_reorder_days` | Mean fractional days between consecutive purchases of the SKU. Null before a second purchase. |
| Interaction | `reorder_interval_available` | At least two observed purchases of SKU |
| Temporal | `anchor_month` | Month of anchor event |
| Temporal | `anchor_weekday` | ISO day of week of the anchor event, with Monday = 1 and Sunday = 7. |
| Temporal | `anchor_hour` | Hour of anchor event |


## Customer and product clustering

| Feature function | Model input | Output |
| --- | --- | --- |
| `feature_customer_type_clustering` | Rolling reference-length histories, with five `log1p` transforms, median imputation, and standardization | 5 centroid distances by default |
| `feature_product_semantic_clustering` | Unique canonical product names encoded by the frozen original MiniLM checkpoint | 40 centroid distances by default |

