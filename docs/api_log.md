# API log (Part F)

Server started locally with:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Requests were sent by `python -m src.report_part_f` to the running server; each response is pasted as returned, with the response time measured around the HTTP call. The first `/triage` call (which loads the embedding model) was a warm-up and is not logged.

## GET /health → HTTP 200 (1.5 ms)

Response:

```json
{
  "status": "ok",
  "model_version": "v2",
  "model": "Tuned random forest",
  "risk_threshold": 0.2
}
```

## POST /predict-risk → HTTP 200 (85.7 ms)

Request:

```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

Response:

```json
{
  "order_id": "ORD000266",
  "risk_probability": 0.878679,
  "risk_threshold": 0.2,
  "high_risk": true,
  "model_version": "v2"
}
```

## POST /predict-risk → HTTP 200 (42.7 ms)

Request:

```json
{
  "order_id": "ORD000047",
  "customer_id": "C0536",
  "order_date": "2026-04-27",
  "order_hour": 20,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 5,
  "order_value_inr": 751,
  "delivery_distance_km": 4.8,
  "promised_eta_min": 41,
  "actual_delivery_min": 99,
  "restaurant_rating": 4.2,
  "customer_age": 27.0,
  "customer_tenure_days": 431,
  "orders_last_90d": 7,
  "avg_order_value_inr": 746,
  "is_high_value_order": true
}
```

Response:

```json
{
  "order_id": "ORD000047",
  "risk_probability": 0.379533,
  "risk_threshold": 0.2,
  "high_risk": true,
  "model_version": "v2"
}
```

## POST /predict-risk → HTTP 422 (1.7 ms)

Request:

```json
{
  "order_id": "ORD000047",
  "order_date": "2026-04-27",
  "order_hour": 20,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 5,
  "order_value_inr": -250,
  "delivery_distance_km": 4.8,
  "promised_eta_min": 41,
  "actual_delivery_min": 99,
  "restaurant_rating": 4.2,
  "customer_age": 27.0,
  "customer_tenure_days": 431,
  "orders_last_90d": 7,
  "avg_order_value_inr": 746,
  "is_high_value_order": true
}
```

Response:

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_id"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000047",
        "order_date": "2026-04-27",
        "order_hour": 20,
        "city": "Bengaluru",
        "city_tier": "Metro",
        "cuisine_category": "North Indian",
        "membership_level": "Silver",
        "payment_mode": "UPI",
        "weather": "Clear",
        "items_count": 5,
        "order_value_inr": -250,
        "delivery_distance_km": 4.8,
        "promised_eta_min": 41,
        "actual_delivery_min": 99,
        "restaurant_rating": 4.2,
        "customer_age": 27.0,
        "customer_tenure_days": 431,
        "orders_last_90d": 7,
        "avg_order_value_inr": 746,
        "is_high_value_order": true
      }
    },
    {
      "type": "greater_than",
      "loc": [
        "body",
        "order_value_inr"
      ],
      "msg": "Input should be greater than 0",
      "input": -250,
      "ctx": {
        "gt": 0.0
      }
    }
  ]
}
```

## POST /triage → HTTP 200 (15.7 ms)

Request:

```json
{
  "text": "My biryani came 50 minutes late and the rider was not answering"
}
```

Response:

```json
{
  "category": "late_delivery",
  "confidence": 0.8325
}
```

## POST /triage → HTTP 200 (24.3 ms)

Request:

```json
{
  "text": "Money got debited twice from my card but the order is not confirmed"
}
```

Response:

```json
{
  "category": "payment_failure",
  "confidence": 0.9942
}
```

## POST /triage → HTTP 422 (1.4 ms)

Request:

```json
{
  "text": "   "
}
```

Response:

```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "text"
      ],
      "msg": "Value error, text must not be empty",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

## POST /ask → HTTP 200 (113.9 ms)

Request:

```json
{
  "session_id": "demo-1",
  "message": "Hi, I am Meera. My order ORD000009 was late, what do I get?"
}
```

Response:

```json
{
  "session_id": "demo-1",
  "turn": 1,
  "answer": "Order ORD000009 was delivered 30 minutes after the promised time (37 promised, 67 actual), so under policy P01 you get an INR 50 wallet credit, added automatically within 24 hours. [P01]",
  "tools_called": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ],
  "trace": [
    {
      "thought": "The message has a well-formed order ID ORD000009 (category late_delivery), so I look the order up and check delay compensation under P01 (R5).",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000009"
      },
      "observation": {
        "order_id": "ORD000009",
        "city": "Coimbatore",
        "payment_mode": "Card",
        "promised_eta_min": 37,
        "actual_delivery_min": 67,
        "delay_min": 30,
        "order_value_inr": 204,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "The order exists; apply P01 to its delay.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000009"
      },
      "observation": {
        "order_id": "ORD000009",
        "promised_eta_min": 37,
        "actual_delivery_min": 67,
        "delay_min": 30,
        "compensation_inr": 50,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Score the refund risk so care can act proactively.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000009"
      },
      "observation": {
        "order_id": "ORD000009",
        "risk_probability": 0.2453,
        "risk_threshold": 0.2,
        "high_risk": true,
        "model_version": "v2"
      }
    },
    {
      "thought": "Answer from the first Context chunk and cite its source.",
      "action": "respond",
      "action_input": {
        "context_sources": [
          "P01",
          "MEMORY"
        ]
      },
      "observation": "Order ORD000009 was delivered 30 minutes after the promised time (37 promised, 67 actual), so under policy P01 you get an INR 50 wallet credit, added automatically within 24 hours. [P01]"
    }
  ]
}
```

## POST /ask → HTTP 200 (60.2 ms)

Request:

```json
{
  "session_id": "demo-1",
  "message": "How long does a UPI refund take?"
}
```

Response:

```json
{
  "session_id": "demo-1",
  "turn": 2,
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02]",
  "tools_called": [
    "search_policy"
  ],
  "trace": [
    {
      "thought": "No order to check; this is a policy question (category refund_status), so I search the handbook (R8).",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a UPI refund take?"
      },
      "observation": {
        "query": "How long does a UPI refund take?",
        "results": [
          {
            "policy_id": "P02",
            "score": 0.6685,
            "text": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed."
          },
          {
            "policy_id": "P12",
            "score": 0.3956,
            "text": "A ticket that stays unresolved for 48 hours is escalated to a senior care executive, who must respond within 24 hours. Orders flagged as high refund risk are reviewed by a human before any automatic rejection."
          },
          {
            "policy_id": "P05",
            "score": 0.3631,
            "text": "If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference."
          }
        ]
      }
    },
    {
      "thought": "Answer from the first Context chunk and cite its source.",
      "action": "respond",
      "action_input": {
        "context_sources": [
          "P02",
          "P12",
          "P05",
          "MEMORY",
          "MEMORY"
        ]
      },
      "observation": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02]"
    }
  ]
}
```

## POST /ask → HTTP 422 (1.1 ms)

Request:

```json
{
  "message": "Where is my order?"
}
```

Response:

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "Field required",
      "input": {
        "message": "Where is my order?"
      }
    }
  ]
}
```

## Batch versus real-time prediction (`src/predict.py`)

| Mode | Orders | Total time | Time per order |
|---|---|---|---|
| Real-time: `predict_one` × 100 | 100 | 3.746 s (average 37.46 ms per call) | 37.46 ms |
| Batch: one `predict_batch` call | 4,000 | 0.078 s | 0.020 ms |

Agreement on the first 20 orders: largest difference between `predict_batch` (in memory) and `predict_one` = 5.6e-17 (required ≤ 1e-9); after writing and re-reading `data/processed/risk_scores.csv` = 1.2e-16 (required ≤ 1e-6). The batch run flags 476 of 4,000 orders at RISK_THRESHOLD 0.2.

**Which mode for which care use case.** Batch suits the nightly list of yesterday's and today's orders to check proactively: thousands of orders are scored in one pass at a fraction of the per-order cost, and nobody is waiting for the answer. Real-time suits the live chat and the `/ask` and `/predict-risk` endpoints: a customer is waiting, only one order matters, and the answer must reflect that order right now. Batch is cheaper per order because the model, features and segment lookup are prepared once for the whole file instead of once per call.
