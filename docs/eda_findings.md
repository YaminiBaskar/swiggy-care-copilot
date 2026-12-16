# EDA findings (Part A)

All numbers are computed on the 4000 unique raw orders (duplicates removed, missing values not filled).

## (a) Five-number summary
|                      |   min |    Q1 |   median |    Q3 |   max |   skew |
|:---------------------|------:|------:|---------:|------:|------:|-------:|
| order_value_inr      |  95   | 245   |    311   | 429   |  8874 |  12.59 |
| delivery_distance_km |   0.4 |   2.4 |      3.7 |   5.4 |    14 |   1.06 |
| actual_delivery_min  |  13   |  39   |     49   |  59   |   290 |   2.6  |
| restaurant_rating    |   2.5 |   3.7 |      4.1 |   4.4 |     5 |  -0.14 |

**Most skewed: `order_value_inr`** (skew 12.59). Most orders sit in a narrow band, but a long right tail of premium orders and the injected 4,500 to 9,000 INR extremes pull the maximum far above Q3.

## (b) Outliers by the 1.5 x IQR rule
| column               |   lower fence |   upper fence |   outliers |
|:---------------------|--------------:|--------------:|-----------:|
| order_value_inr      |        -31    |        705    |        410 |
| delivery_distance_km |         -2.1  |          9.9  |        105 |
| actual_delivery_min  |          9    |         89    |        105 |
| restaurant_rating    |          2.65 |          5.45 |         12 |

## (c) Correlation of numeric columns with refund_requested (sorted by absolute value)
|                      |    corr |
|:---------------------|--------:|
| actual_delivery_min  |  0.3323 |
| restaurant_rating    | -0.1226 |
| order_hour           |  0.0784 |
| items_count          |  0.0503 |
| avg_order_value_inr  |  0.0366 |
| orders_last_90d      | -0.0364 |
| customer_tenure_days | -0.0175 |
| delivery_distance_km |  0.0161 |
| promised_eta_min     |  0.0143 |
| customer_age         | -0.0074 |
| order_value_inr      |  0.0032 |

Delivery time and restaurant rating carry the strongest linear signal; most customer attributes are close to zero.

## (d) Refund rate by group
### By city_tier
| city_tier   |   count |   refund_rate_pct |
|:------------|--------:|------------------:|
| Metro       |    3183 |             10.05 |
| Tier-2      |     817 |             13.1  |
### By payment_mode
| payment_mode     |   count |   refund_rate_pct |
|:-----------------|--------:|------------------:|
| Card             |     743 |             10.77 |
| Cash on Delivery |     694 |             12.1  |
| UPI              |    2157 |             10.06 |
| Wallet           |     406 |             11.33 |
### By weather
| weather   |   count |   refund_rate_pct |
|:----------|--------:|------------------:|
| Clear     |    3230 |              9.72 |
| Rain      |     770 |             14.68 |
