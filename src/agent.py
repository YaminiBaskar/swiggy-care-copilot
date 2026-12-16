"""Part E: the care agent. run_agent(message, session) runs Perceive -> Reason -> Act -> Observe
and returns the answer with a Thought/Action/Observation trace.

Rule table (checked in this order; documented in docs/agent_report.md):
  R1  empty or whitespace-only message            -> refuse politely, no tool
  R2  an ORD-like token that is not ORD + 6 digits -> refuse politely, no tool
  R3  asks what was said earlier                  -> vector-memory recall over earlier content turns (turns that
                                                     were themselves memory questions are skipped), [MEMORY] first
  R4  asks for remembered facts (name, order)     -> key facts, [MEMORY] first in Context, no tool
  R5  well-formed order ID in the message (any category)
        -> get_order_details; if not found: polite refusal, no other tool
        -> else check_delay_compensation, then predict_refund_risk
  R6  no order ID, a remembered order ID, and the message is about lateness or compensation
        -> get_order_details and check_delay_compensation on the remembered order
  R7  introduction only (name or city, no question) -> acknowledge from key facts, no tool
  R8  anything else is a policy question           -> search_policy (refuse if top score < MIN_SCORE)
The ticket category from classify_ticket only picks the policy-question path (R6 also accepts late_delivery).
"""
import re

from src.llm import NO_ANSWER, build_prompt, mock_llm
from src.memory import CITY_RE, NAME_RE, Memory
from src.rag import min_score
from src.text import classify_ticket
from src.tools import check_delay_compensation, get_order_details, predict_refund_risk, search_policy

ORD_LIKE_RE = re.compile(r"\b[Oo][Rr][Dd]#?\d\w*")
VALID_ID_RE = re.compile(r"^ORD\d{6}$")
LATE_RE = re.compile(r"\b(late|delay\w*|compensat\w*|wait\w*|credit|on time)\b", re.I)
RECALL_RE = re.compile(r"\b(earlier|before|previously|what did i (ask|say))\b", re.I)
FACTS_RE = re.compile(r"\b(remind me|my name|which order|who am i)\b", re.I)
TOOLS = {"get_order_details", "check_delay_compensation", "predict_refund_risk", "search_policy"}


def _step(trace, thought, action, action_input, observation):
    trace.append({"thought": thought, "action": action, "action_input": action_input, "observation": observation})
    return observation


def _compensation_text(c):
    if c["delay_min"] >= 30:
        return (f"Order {c['order_id']} was delivered {c['delay_min']} minutes after the promised time "
                f"({c['promised_eta_min']} promised, {c['actual_delivery_min']} actual), so under policy P01 you get "
                f"an INR {c['compensation_inr']} wallet credit, added automatically within 24 hours.")
    if c["delay_min"] > 0:
        return (f"Order {c['order_id']} arrived {c['delay_min']} minutes after the promised time "
                f"({c['promised_eta_min']} promised, {c['actual_delivery_min']} actual). That is under the 30-minute "
                f"limit in policy P01, so no delay compensation applies (INR 0).")
    return (f"Order {c['order_id']} arrived on time ({c['promised_eta_min']} promised, {c['actual_delivery_min']} "
            f"actual), so no delay compensation applies under policy P01 (INR 0).")


def perceive(message):
    text = "" if message is None else str(message)
    ord_tokens = ORD_LIKE_RE.findall(text)
    return {"text": text, "order_id": ord_tokens[0] if ord_tokens else None,
            "category": classify_ticket(text)[0] if text.strip() else None}


def run_agent(message, session=None):
    """Answer one customer message. session is a Memory (a new one is created if None).
    Returns {"answer", "trace", "tools_called", "category", "order_id", "rule"}."""
    mem = session if session is not None else Memory()
    trace, recalled = [], []
    inp = perceive(message)                                            # Perceive
    text, oid, cat = inp["text"], inp["order_id"], inp["category"]
    turn = mem.add_user(text)

    def finish(answer, rule):
        mem.add_ai(answer)
        return {"answer": answer, "trace": trace, "tools_called": [t["action"] for t in trace if t["action"] in TOOLS],
                "category": cat, "order_id": oid, "rule": rule, "turn": turn, "recalled": recalled}

    # Reason: validate before acting
    if not text.strip():
        msg = "Sorry, your message looks empty. Please type your question or your order ID and I will help."
        _step(trace, "The message is empty, so there is nothing to act on (R1).", "refuse", {}, msg)
        return finish(msg, "R1")
    if oid is not None and not VALID_ID_RE.match(oid):
        msg = (f"Sorry, {oid} is not a valid order ID. Order IDs are ORD followed by exactly six digits "
               "(for example ORD000123). Please check it and send it again.")
        _step(trace, f"{oid} is not ORD followed by six digits, so no tool is called (R2).", "refuse", {"order_id": oid}, msg)
        return finish(msg, "R2")

    key_facts_chunk = {"source": "MEMORY", "text": mem.facts_text()}
    recalled = mem.recall(text, k=2, before_turn=turn) if turn > 1 else []
    recall_chunks = [{"source": "MEMORY", "text": f"Turn {r['turn']} (similarity {r['score']:.2f}): {r['text']}"}
                     for r in recalled]
    history = ([{"role": "key facts", "text": mem.facts_text()}] +
               [{"role": f"recalled turn {r['turn']}", "text": r["text"]} for r in recalled] +
               mem.history_for_prompt()[:-1])
    chunks = []

    content_recall = ([r for r in mem.recall(text, k=len(mem.vectors), before_turn=turn)
                       if r["turn"] not in mem.meta_turns][:2] if RECALL_RE.search(text) else [])
    if content_recall:                                                 # R3
        mem.meta_turns.add(turn)
        recalled = content_recall
        top = recalled[0]
        _step(trace, "The customer asks what they said earlier, so I use vector-memory recall (R3).",
              "memory.recall", {"query": text, "k": 2}, recalled)
        chunks = [{"source": "MEMORY", "text": f"Earlier, in turn {top['turn']}, you asked: \"{top['text']}\" "
                                                f"(recalled turn {top['turn']}, similarity {top['score']:.2f})."}]
        rule = "R3"
    elif FACTS_RE.search(text):                                        # R4
        mem.meta_turns.add(turn)
        facts = mem.key_facts
        _step(trace, "The customer asks for remembered details, so I read the key facts (R4).",
              "memory.key_facts", {}, dict(facts))
        name, order = facts.get("name"), facts.get("last_order_id")
        parts = [f"Your name is {name}" if name else "I do not have your name yet",
                 f"the order you complained about is {order}" if order else "you have not mentioned an order yet"]
        city = f" (from {facts.get('city')})" if facts.get("city") else ""
        chunks = [{"source": "MEMORY", "text": f"{parts[0]}{city}, and {parts[1]}."}]
        rule = "R4"
    else:
        use_id, rule = None, None
        if oid is not None:                                            # R5
            use_id, rule = oid, "R5"
            thought = (f"The message has a well-formed order ID {oid} (category {cat}), so I look the order up and "
                       "check delay compensation under P01 (R5).")
        elif mem.key_facts.get("last_order_id") and (LATE_RE.search(text) or cat == "late_delivery"):  # R6
            use_id, rule = mem.key_facts.get("last_order_id"), "R6"
            thought = (f"No order ID in this message, but it is about lateness or compensation and I remember order "
                       f"{use_id}, so I check that order (R6).")
        if use_id:
            d = _step(trace, thought, "get_order_details", {"order_id": use_id}, get_order_details(use_id))
            if "error" in d:
                msg = (f"Sorry, I could not find order {use_id}. Please check the order ID in your Swiggy app and "
                       "send it again, and I will look into it.")
                _step(trace, "The order does not exist, so I stop and reply politely without other tools.",
                      "refuse", {"order_id": use_id}, msg)
                return finish(msg, rule)
            c = _step(trace, "The order exists; apply P01 to its delay.", "check_delay_compensation",
                      {"order_id": use_id}, check_delay_compensation(use_id))
            if rule == "R5":
                _step(trace, "Score the refund risk so care can act proactively.", "predict_refund_risk",
                      {"order_id": use_id}, predict_refund_risk(use_id))
            chunks = [{"source": "P01", "text": _compensation_text(c)}, key_facts_chunk] + recall_chunks
        elif (NAME_RE.search(text) or CITY_RE.search(text)) and "?" not in text:   # R7
            rule = "R7"
            _step(trace, "The customer is introducing themselves; I note the key facts and greet them (R7).",
                  "memory.key_facts", {}, dict(mem.key_facts))
            name = mem.key_facts.get("name", "there")
            city = f" from {mem.key_facts['city']}" if mem.key_facts.get("city") else ""
            chunks = [{"source": "MEMORY", "text": f"Hello {name}{city}, thanks for reaching out. How can I help you "
                                                    "with your order today?"}]
        else:                                                          # R8
            rule = "R8"
            res = _step(trace, f"No order to check; this is a policy question (category {cat}), so I search the "
                               "handbook (R8).", "search_policy", {"query": text}, search_policy(text))
            hits = res.get("results", [])
            if hits and hits[0]["score"] >= min_score():
                chunks = [{"source": h["policy_id"], "text": h["text"]} for h in hits] + [key_facts_chunk] + recall_chunks
            else:
                chunks = []   # insufficient context -> mock_llm refuses

    prompt = build_prompt(text, chunks, history)                       # Observe
    answer = mock_llm(prompt)
    _step(trace, "Answer from the first Context chunk and cite its source." if answer != NO_ANSWER else
          "The context is insufficient, so I say no policy applies.", "respond",
          {"context_sources": [c["source"] for c in chunks]}, answer)
    return finish(answer, rule)
