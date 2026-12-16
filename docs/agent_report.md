# Agent report (Part E)

Everything below is written by `python -m src.report_part_e` from real runs of `run_agent`.

## 1. Tools (`src/tools.py`)

| Tool | Returns (malformed or unknown IDs return {"error": …}) |
|---|---|
| get_order_details(order_id) | order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr, membership_level |
| check_delay_compensation(order_id) | order_id, delay_min, compensation_inr (P01: ≥60 → 100, ≥30 → 50, else 0), policy_id |
| predict_refund_risk(order_id) | risk_probability, risk_threshold, high_risk (model_v2.pkl, Part A features) |
| search_policy(query) | top-3 results: policy_id, score, text (Part D retrieve) |

## 2. Agent loop and rule table (`src/agent.py`)

`run_agent(message, session)` runs **Perceive** (raw text, order ID found by regex, category from `classify_ticket`), **Reason** (validate, then pick tools by the rules below, recorded as a Thought), **Act** (call the tools) and **Observe** (tool results go into the Context section through `build_prompt`, and `mock_llm` writes the answer). Every trace entry has thought, action, action_input and observation. The prompt always contains the key facts, the buffer view and the recalled turns.

Rules are checked in this order:

| Rule | When | Tools / memory used | Outcome |
|---|---|---|---|
| R1 | Message is empty or whitespace only | none | Polite refusal |
| R2 | An ORD-like token that is not ORD + exactly six digits | none | Polite refusal |
| R3 | Asks what was said earlier (earlier, before, previously, what did I ask) | vector-memory recall (skips turns that were themselves memory questions) | Recalled turn placed first in Context as [MEMORY] |
| R4 | Asks for remembered facts (remind me, my name, which order) | key facts | Key facts placed first in Context as [MEMORY] |
| R5 | Well-formed order ID in the message, any category | get_order_details → check_delay_compensation → predict_refund_risk | If the order is not found: only get_order_details is called, then a polite refusal |
| R6 | No order ID, a remembered order ID, and the message is about lateness or compensation (or category late_delivery) | get_order_details → check_delay_compensation (remembered order) | P01 answer |
| R7 | Introduction only ("I am …", "from …", no question) | key facts | Greeting |
| R8 | Anything else: a policy question (the category only selects this path) | search_policy | Answer cites the top policy; refuses if the top score is below MIN_SCORE |

## 3. Validation: three refusals

**Message:** `Where is ORD00026?`  
**Tools called:** none  
**Answer:** Sorry, ORD00026 is not a valid order ID. Order IDs are ORD followed by exactly six digits (for example ORD000123). Please check it and send it again.

Trace:

```json
[
 {
  "thought": "ORD00026 is not ORD followed by six digits, so no tool is called (R2).",
  "action": "refuse",
  "action_input": {
   "order_id": "ORD00026"
  },
  "observation": "Sorry, ORD00026 is not a valid order ID. Order IDs are ORD followed by exactly six digits (for example ORD000123). Please check it and send it again."
 }
]
```

**Message:** `   `  
**Tools called:** none  
**Answer:** Sorry, your message looks empty. Please type your question or your order ID and I will help.

Trace:

```json
[
 {
  "thought": "The message is empty, so there is nothing to act on (R1).",
  "action": "refuse",
  "action_input": {},
  "observation": "Sorry, your message looks empty. Please type your question or your order ID and I will help."
 }
]
```

**Message:** `ORD999999 never reached me`  
**Tools called:** get_order_details  
**Answer:** Sorry, I could not find order ORD999999. Please check the order ID in your Swiggy app and send it again, and I will look into it.

Trace:

```json
[
 {
  "thought": "The message has a well-formed order ID ORD999999 (category late_delivery), so I look the order up and check delay compensation under P01 (R5).",
  "action": "get_order_details",
  "action_input": {
   "order_id": "ORD999999"
  },
  "observation": {
   "error": "order ORD999999 not found"
  }
 },
 {
  "thought": "The order does not exist, so I stop and reply politely without other tools.",
  "action": "refuse",
  "action_input": {
   "order_id": "ORD999999"
  },
  "observation": "Sorry, I could not find order ORD999999. Please check the order ID in your Swiggy app and send it again, and I will look into it."
 }
]
```

## 4. Memory (`src/memory.py`)

- **Conversation buffer:** every turn as {role: user/AI, text}.
- **Key facts:** name ("I am …" / "My name is …"), city ("from …") and the last order ID, always read with `.get()` and a default.
- **Vector memory:** each user turn is embedded with all-MiniLM-L6-v2 and stored with its turn number; `recall(query, k=2)` returns the most similar past turns by cosine similarity.
- **Context-window guard:** `MAX_CONTEXT_TOKENS = 150` (words); `history_for_prompt()` returns only the most recent turns that fit. Older turns leave the buffer view but stay in the vector memory and key facts.

## 5. Scripted 12-turn session

| Turn | User | Answer | Rule | Tools / memory | Buffer view (tokens) | Older turns dropped? | Recalled turns (similarity), put in the prompt |
|---|---|---|---|---|---|---|---|
| 1 | Hi, I am Aarav from Pune. | Hello Aarav from Pune, thanks for reaching out. How can I help you with your order today? [MEMORY] | R7 | memory.key_facts | 24 | no | - |
| 2 | My order ORD000266 was very late. | Order ORD000266 was delivered 104 minutes after the promised time (30 promised, 134 actual), so under policy P01 you get an INR 100 wallet credit, added automatically within 24 hours. [P01] | R5 | get_order_details, check_delay_compensation, predict_refund_risk | 61 | no | turn 1 (0.15) |
| 3 | Will I get any compensation for it? | Order ORD000266 was delivered 104 minutes after the promised time (30 promised, 134 actual), so under policy P01 you get an INR 100 wallet credit, added automatically within 24 hours. [P01] | R6 | get_order_details, check_delay_compensation | 99 | no | turn 2 (0.11); turn 1 (0.05) |
| 4 | Also what is the refund timeline for UPI? | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02] | R8 | search_policy | 138 | no | turn 2 (0.27); turn 3 (0.22) |
| 5 | Can I use two promo codes next time? | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. [P08] | R8 | search_policy | 141 | yes | turn 2 (0.24); turn 3 (0.15) |
| 6 | How do I change my registered mobile number? | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | R8 | search_policy | 146 | yes | turn 5 (0.22); turn 2 (0.13) |
| 7 | Do Gold members get free delivery? | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | R8 | search_policy | 146 | yes | turn 2 (0.19); turn 3 (0.19) |
| 8 | The app freezes on the cart page. | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | R8 | search_policy | 148 | yes | turn 2 (0.19); turn 7 (0.13) |
| 9 | What is the cancellation fee after the restaurant accepts? | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. [P07] | R8 | search_policy | 121 | yes | turn 4 (0.32); turn 7 (0.31) |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. [P06] | R8 | search_policy | 146 | yes | turn 7 (0.42); turn 9 (0.23) |
| 11 | Remind me which order I complained about and what is my name? | Your name is Aarav (from Pune), and the order you complained about is ORD000266. [MEMORY] | R4 | memory.key_facts | 141 | yes | turn 2 (0.49); turn 3 (0.19) |
| 12 | What did I ask earlier about changing my number? | Earlier, in turn 6, you asked: "How do I change my registered mobile number?" (recalled turn 6, similarity 0.56). [MEMORY] | R3 | memory.recall | 129 | yes | turn 6 (0.56); turn 2 (0.24) |

The buffer view never exceeds 148 tokens (limit 150).

**Which memory component supplied each required answer:**

- Turn 3 (no order ID): the **key facts** (last order ID ORD000266, remembered from turn 2) triggered R6, and the tools computed the delay and INR amount. Answer: Order ORD000266 was delivered 104 minutes after the promised time (30 promised, 134 actual), so under policy P01 you get an INR 100 wallet credit, added automatically within 24 hours. [P01]
- Turn 11: answered from the **key facts** (name and last order ID) after older turns were dropped from the buffer view. Answer: Your name is Aarav (from Pune), and the order you complained about is ORD000266. [MEMORY]
- Turn 12: answered by **vector-memory recall**; recalled turn 6 (similarity 0.555); turn 2 (similarity 0.242). Answer: Earlier, in turn 6, you asked: "How do I change my registered mobile number?" (recalled turn 6, similarity 0.56). [MEMORY]

Checks: turn3 = True, turn11 = True, turn12 = True, max_buffer_tokens = 148.

## 6. Scenario evaluation (fresh session each)

| # | Message | Tools called | Delay (min) | Compensation | Answer | Expected | Match |
|---|---|---|---|---|---|---|---|
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | 104 | INR 100 | Order ORD000266 was delivered 104 minutes after the promised time (30 promised, 134 actual), so under policy P01 you get an INR 100 wallet credit, added automatically within 24 hours. [P01] | {"delay": 104, "inr": 100} | ✓ |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk | 58 | INR 50 | Order ORD000047 was delivered 58 minutes after the promised time (41 promised, 99 actual), so under policy P01 you get an INR 50 wallet credit, added automatically within 24 hours. [P01] | {"delay": 58, "inr": 50} | ✓ |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | 30 | INR 50 | Order ORD000009 was delivered 30 minutes after the promised time (37 promised, 67 actual), so under policy P01 you get an INR 50 wallet credit, added automatically within 24 hours. [P01] | {"delay": 30, "inr": 50} | ✓ |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk | 29 | INR 0 | Order ORD000001 arrived 29 minutes after the promised time (31 promised, 60 actual). That is under the 30-minute limit in policy P01, so no delay compensation applies (INR 0). [P01] | {"delay": 29, "inr": 0} | ✓ |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | 8 | INR 0 | Order ORD000002 arrived 8 minutes after the promised time (29 promised, 37 actual). That is under the 30-minute limit in policy P01, so no delay compensation applies (INR 0). [P01] | {"delay": 8, "inr": 0} | ✓ |
| 6 | ORD999999 never reached me | get_order_details | - | - | Sorry, I could not find order ORD999999. Please check the order ID in your Swiggy app and send it again, and I will look into it. | {"tools": ["get_order_details"], "refused": true} | ✓ |
| 7 | Where is ORD00026? | none | - | - | Sorry, ORD00026 is not a valid order ID. Order IDs are ORD followed by exactly six digits (for example ORD000123). Please check it and send it again. | {"tools": [], "refused": true} | ✓ |
| 8 | How long does a card refund take? | search_policy | - | - | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02] | {"policy": "P02"} | ✓ |

**8 of 8 scenarios match.**

## 7. Single agent or several

I built one agent because the job is a short, linear flow: read one message, check the order, apply one policy and answer. All four tools share the same context (the order ID and the conversation memory), and a fixed rule table makes the choice of tools easy to test and explain. Several agents would add hand-offs, more places to lose context and more cost, with no gain at this size. I would split it if the work grew: for example many more tools, long multi-step cases, or teams that own different parts. Then I would use (1) a **Triage agent** that classifies the message, validates the order ID and hands over {category, order_id, customer key facts}; (2) an **Order agent** that runs the order, compensation and risk tools and hands over {delay, INR amount, risk flag}; and (3) a **Policy agent** that retrieves and answers from the handbook, receiving the question plus those results and returning the cited answer. A shared memory store would keep the key facts so no agent has to ask the customer twice.
