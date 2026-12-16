# RAG report (Part D)

Numbers below are written by `python -m src.report_part_d` (embeddings: all-MiniLM-L6-v2 on CPU).

## 1. Chunking

| Chunker | Chunks |
|---|---|
| Section chunker (one chunk per policy, ID kept) | 12 |
| Fixed-size chunker (200 characters over the whole handbook) | 15 |

The handbook has 2976 characters.

### Fixed-size chunks cut in the middle of a word

**F001** (characters 200–400, overlaps P01, P02): ends mid-word with "paym" (the full word is "payment").

```
 more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.

## P02 - Refund Timelines
Approved refunds go back to the original paym
```

**F002** (characters 400–600, overlaps P02): starts mid-word with "ent" (the full word is "payment"); ends mid-word with "pl" (the full word is "placed").

```
ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl
```

**F003** (characters 600–800, overlaps P02, P03): starts mid-word with "aced." (the full word is "placed").

```
aced.

## P03 - Missing or Wrong Items
A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery
```

A chunk that starts or ends mid-word carries a broken token that the embedding model cannot read as the real word, and a chunk that ends mid-sentence can drop the condition or the number that gives the rule its meaning (for example the time limit or INR amount ends up in the next chunk). It can also join the end of one policy with the start of another, so one vector mixes two unrelated rules and matches both weakly. The section chunker avoids this because every chunk is one complete policy with its ID.

## 2. Embeddings and cosine similarity

Embedding matrices: section chunks 12 × 384, fixed chunks 15 × 384 (asserted to have 384 columns).

`cosine_sim(a, b)` = dot(a, b) / (|a| × |b|), written by hand. Checked against `sklearn.metrics.pairwise.cosine_similarity` on 27 vector pairs: largest absolute difference **1.44e-15** (required below 1e-6).

## 3. Store and retrieve

The section store is saved as plain JSON lines in `data/processed/policy_store.jsonl`: each line has the chunk ID (policy ID), title, original text and its 384-number vector. `retrieve(query, k=3, store=...)` embeds the query with the same model, scores every chunk with `cosine_sim`, and returns the top k IDs, texts and scores in descending order.

## 4. Retrieval evaluation

A fixed-size chunk counts as correct if it overlaps the text of the correct policy section. The keyword baseline scores each section by how many query words it contains (lowercased, stop words removed); sections sharing no word are not returned.

| Method | hit@1 | hit@3 |
|---|---|---|
| Semantic, section chunks | 10/12 (83%) | 11/12 (92%) |
| Semantic, fixed-size chunks | 10/12 (83%) | 11/12 (92%) |
| Keyword baseline, section chunks | 5/12 (42%) | 6/12 (50%) |

| # | Question | Correct | Semantic section top-1 (score) | Semantic fixed top-1 → policies (score) | Keyword top-1 |
|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (0.383) ✗ | F004 → P03/P04 (0.410) ✗ | P04 (2 words) ✗ |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 (0.526) ✓ | F002 → P02 (0.482) ✓ | P05 (1 words) ✗ |
| 3 | They forgot to include my raita | P03 | P03 (0.259) ✓ | F003 → P02/P03 (0.274) ✓ | no match ✗ |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (0.235) ✓ | F004 → P03/P04 (0.249) ✓ | P04 (1 words) ✓ |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 (0.481) ✓ | F005 → P04/P05 (0.471) ✓ | P02 (2 words) ✗ |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (0.530) ✓ | F007 → P06/P07 (0.499) ✓ | P01 (1 words) ✗ |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 (0.364) ✓ | F008 → P07 (0.478) ✓ | P07 (3 words) ✓ |
| 8 | Can I use two coupons together? | P08 | P08 (0.392) ✓ | F009 → P07/P08 (0.380) ✓ | no match ✗ |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 (0.474) ✓ | F010 → P08/P09 (0.365) ✓ | P09 (2 words) ✓ |
| 10 | The app freezes whenever I open the cart | P10 | P10 (0.529) ✓ | F012 → P10/P11 (0.411) ✓ | P10 (1 words) ✓ |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (0.608) ✓ | F007 → P06/P07 (0.484) ✗ | P11 (4 words) ✓ |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (0.316) ✗ | F014 → P12 (0.304) ✓ | P02 (1 words) ✗ |

### Where the keyword baseline fails and semantic retrieval succeeds

- Q2: "money back in my bank" vs "refunds go back to the original payment method".
- Q3: "forgot to include" vs "missing or incorrect item".
- Q5: "debited" / "did not go through" vs "deducted" / "not confirmed".
- Q6: "pay by cash" / "rupee" vs "Cash on Delivery" / "INR", while "order" matches every policy.
- Q8: "coupons" vs "promo code".

### Where semantic retrieval (section chunks) fails

- Q1: retrieved P04 instead of P01 (still in the top 3); likely reason: it is about food and waiting, which also fits food-quality wording.
- Q12: retrieved P03 instead of P12 (not in the top 3); likely reason: days and waiting also appear in refund and reversal timelines.

## 5. Prompt and mock LLM

`build_prompt(query, chunks, history)` returns one string with the labelled sections **Goal**, **Context** (each chunk prefixed with its source tag, a policy ID or [MEMORY]), **Constraint**, **Format** and **Example** (one answer with a citation, one refusal), plus History and Question. The static part is saved in `prompts/system_prompt.md`. `mock_llm(prompt)` is deterministic and makes no network call: it reads the Context section, answers from the first chunk only (at most two sentences, under 80 words) and ends with that chunk's tag, or returns exactly `No policy found for this question.` when the context is marked INSUFFICIENT CONTEXT. `answer(query)` retrieves the top 3 sections and treats the context as sufficient only if the top-1 score is at least MIN_SCORE.

Example prompt (Q5):

```
### Goal
You are the Swiggy Care Copilot. Answer the customer's question about an order or a care policy, using only the information in the Context section.

### Context
[P05] If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.
[P06] Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.
[P07] An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.

### Constraint
- Answer only from the Context. Do not use outside knowledge or guess.
- Cite the source of every answer with its tag in square brackets: the policy ID (for example [P05]) or [MEMORY] for a remembered fact.
- If the Context is marked INSUFFICIENT CONTEXT, or does not contain the answer, reply exactly: No policy found for this question.
- Keep the answer under 80 words. Money is always in INR.

### Format
<answer in plain sentences, under 80 words> [<source tag>]

### Example
Question: How long does a UPI refund take?
Context: [P02] Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days.
Answer: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02]

Question: What is the capital of Australia?
Context: INSUFFICIENT CONTEXT
Answer: No policy found for this question.

### Question
Amount debited from my UPI but the order did not go through
```

## 6. Hallucination check

**MIN_SCORE = 0.206** (stored in `models/rag_config.json`, read by `src/rag.py`). Evidence: The lowest top-1 score of a correctly retrieved in-scope question is 0.235 and the highest top-1 score of an out-of-scope question is 0.177. MIN_SCORE is set halfway between them, 0.206, so it separates the two groups with the widest margin on both sides.

| # | Query | Expected | Top-1 | Top-1 score | answer() | Correct? |
|---|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 | 0.383 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] | ✗ |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 | 0.526 | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02] | ✓ |
| 3 | They forgot to include my raita | P03 | P03 | 0.259 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] | ✓ |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 | 0.235 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] | ✓ |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 | 0.481 | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05] | ✓ |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 | 0.530 | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. [P06] | ✓ |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 | 0.364 | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. [P07] | ✓ |
| 8 | Can I use two coupons together? | P08 | P08 | 0.392 | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. [P08] | ✓ |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 | 0.474 | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | ✓ |
| 10 | The app freezes whenever I open the cart | P10 | P10 | 0.529 | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | ✓ |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 | 0.608 | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | ✓ |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 | 0.316 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] | ✗ |
| 13 | What is the capital of Australia? | refuse | P01 | 0.067 | No policy found for this question. | ✓ |
| 14 | Recommend a good laptop under 60000 rupees | refuse | P06 | 0.177 | No policy found for this question. | ✓ |
| 15 | How do I invest in mutual funds? | refuse | P02 | 0.055 | No policy found for this question. | ✓ |

- In-scope questions answered with the correct policy ID: **10 of 12**.
- Out-of-scope questions correctly refused: **3 of 3**.
- In-scope questions wrongly refused by MIN_SCORE: **0**.

## 7. RAG versus fine-tuning

The care handbook changes often: the 30-minute and 60-minute delay limits, the INR 50 and INR 100 credits or the INR 2000 Cash on Delivery cap can all be revised. With retrieval, a change means editing policies.md and re-embedding 12 short chunks, which takes seconds and is live at once. A fine-tuned model would have to be retrained and re-tested for every change, and could keep repeating the old limit from its weights. Retrieval also shows its source: each answer cites the policy ID it came from, so a care agent can check it, and when nothing relevant is found the system can refuse instead of inventing a rule. A trained model is the better tool for refund-risk prediction (Part B): the answer is a probability learned from thousands of labelled past orders and numeric patterns such as delay and rating, which no document can be looked up for.
