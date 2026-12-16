"""Part E: run the scripted 12-turn session, the three invalid-input cases and the eight scenarios,
check them against the brief, and write docs/agent_report.md.

Run: python -m src.report_part_e
"""
import json

from src.agent import run_agent
from src.memory import MAX_CONTEXT_TOKENS, Memory

RESULTS = "models/part_e_results.json"
SCRIPT = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]
SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", {"delay": 104, "inr": 100}),
    ("Order ORD000047 arrived late", {"delay": 58, "inr": 50}),
    ("ORD000009 reached after a long wait", {"delay": 30, "inr": 50}),
    ("ORD000001 was a bit late", {"delay": 29, "inr": 0}),
    ("ORD000002 was fine, just checking the status", {"delay": 8, "inr": 0}),
    ("ORD999999 never reached me", {"tools": ["get_order_details"], "refused": True}),
    ("Where is ORD00026?", {"tools": [], "refused": True}),
    ("How long does a card refund take?", {"policy": "P02"}),
]
RULES = [
    ("R1", "Message is empty or whitespace only", "none", "Polite refusal"),
    ("R2", "An ORD-like token that is not ORD + exactly six digits", "none", "Polite refusal"),
    ("R3", "Asks what was said earlier (earlier, before, previously, what did I ask)", "vector-memory recall "
     "(skips turns that were themselves memory questions)",
     "Recalled turn placed first in Context as [MEMORY]"),
    ("R4", "Asks for remembered facts (remind me, my name, which order)", "key facts",
     "Key facts placed first in Context as [MEMORY]"),
    ("R5", "Well-formed order ID in the message, any category", "get_order_details → check_delay_compensation → "
     "predict_refund_risk", "If the order is not found: only get_order_details is called, then a polite refusal"),
    ("R6", "No order ID, a remembered order ID, and the message is about lateness or compensation (or category "
     "late_delivery)", "get_order_details → check_delay_compensation (remembered order)", "P01 answer"),
    ("R7", "Introduction only (\"I am …\", \"from …\", no question)", "key facts", "Greeting"),
    ("R8", "Anything else: a policy question (the category only selects this path)", "search_policy",
     "Answer cites the top policy; refuses if the top score is below MIN_SCORE"),
]


def table(rows, headers):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]
    return "\n".join(out)


def comp(result):
    for t in result["trace"]:
        if t["action"] == "check_delay_compensation" and "error" not in t["observation"]:
            return t["observation"]
    return None


def main():
    R = {}
    # scripted session
    mem = Memory()
    transcript = []
    for msg in SCRIPT:
        r = run_agent(msg, mem)
        stats = mem.buffer_view_stats()
        recalled = r["recalled"]
        transcript.append({"turn": r["turn"], "user": msg, "answer": r["answer"], "rule": r["rule"],
                           "tools": r["tools_called"], "memory_used": [t["action"] for t in r["trace"]
                                                                       if t["action"].startswith("memory.")],
                           "buffer_tokens": stats["tokens"], "dropped": stats["dropped"],
                           "recalled": recalled, "trace": r["trace"]})
    R["transcript"] = transcript
    t3, t11, t12 = transcript[2], transcript[10], transcript[11]
    R["session_checks"] = {
        "turn3": "104 minutes" in t3["answer"] and "INR 100" in t3["answer"] and "ORD000266" in t3["answer"],
        "turn11": "ORD000266" in t11["answer"] and "Aarav" in t11["answer"] and t11["dropped"],
        "turn12": "turn 6" in t12["answer"] and "mobile number" in t12["answer"],
        "max_buffer_tokens": max(t["buffer_tokens"] for t in transcript),
    }

    # invalid inputs
    R["invalid"] = []
    for msg in ["Where is ORD00026?", "   ", "ORD999999 never reached me"]:
        r = run_agent(msg, Memory())
        R["invalid"].append({"message": msg, "answer": r["answer"], "tools": r["tools_called"], "trace": r["trace"]})

    # scenarios
    R["scenarios"] = []
    for i, (msg, exp) in enumerate(SCENARIOS, 1):
        r = run_agent(msg, Memory())
        c = comp(r)
        if "delay" in exp:
            ok = c is not None and c["delay_min"] == exp["delay"] and c["compensation_inr"] == exp["inr"] \
                 and r["answer"].endswith("[P01]")
        elif "policy" in exp:
            ok = r["tools_called"] == ["search_policy"] and r["answer"].endswith(f"[{exp['policy']}]")
        else:
            ok = r["tools_called"] == exp["tools"] and r["trace"][-1]["action"] == "refuse"
        R["scenarios"].append({"n": i, "message": msg, "tools": r["tools_called"],
                               "delay": c["delay_min"] if c else None, "inr": c["compensation_inr"] if c else None,
                               "answer": r["answer"], "expected": exp, "ok": ok})
    with open(RESULTS, "w") as f:
        json.dump(R, f, indent=2, default=str)
    write_report(R)
    print(f"scenarios passed {sum(s['ok'] for s in R['scenarios'])}/8 | session checks {R['session_checks']}")


def write_report(R):
    L = ["# Agent report (Part E)", "",
         "Everything below is written by `python -m src.report_part_e` from real runs of `run_agent`.", ""]
    L += ["## 1. Tools (`src/tools.py`)", "",
          table([["get_order_details(order_id)", "order_id, city, payment_mode, promised_eta_min, actual_delivery_min, "
                  "delay_min, order_value_inr, membership_level"],
                 ["check_delay_compensation(order_id)", "order_id, delay_min, compensation_inr (P01: ≥60 → 100, ≥30 → 50, "
                  "else 0), policy_id"],
                 ["predict_refund_risk(order_id)", "risk_probability, risk_threshold, high_risk (model_v2.pkl, Part A "
                  "features)"],
                 ["search_policy(query)", "top-3 results: policy_id, score, text (Part D retrieve)"]],
                ["Tool", "Returns (malformed or unknown IDs return {\"error\": …})"]), ""]
    L += ["## 2. Agent loop and rule table (`src/agent.py`)", "",
          "`run_agent(message, session)` runs **Perceive** (raw text, order ID found by regex, category from "
          "`classify_ticket`), **Reason** (validate, then pick tools by the rules below, recorded as a Thought), "
          "**Act** (call the tools) and **Observe** (tool results go into the Context section through `build_prompt`, "
          "and `mock_llm` writes the answer). Every trace entry has thought, action, action_input and observation. "
          "The prompt always contains the key facts, the buffer view and the recalled turns.", "",
          "Rules are checked in this order:", "",
          table(RULES, ["Rule", "When", "Tools / memory used", "Outcome"]), ""]

    L += ["## 3. Validation: three refusals", ""]
    for v in R["invalid"]:
        L += [f"**Message:** `{v['message']}`  ", f"**Tools called:** {', '.join(v['tools']) or 'none'}  ",
              f"**Answer:** {v['answer']}", "", "Trace:", "", "```json",
              json.dumps(v["trace"], indent=1, default=str), "```", ""]

    tr = R["transcript"]
    L += ["## 4. Memory (`src/memory.py`)", "",
          "- **Conversation buffer:** every turn as {role: user/AI, text}.",
          "- **Key facts:** name (\"I am …\" / \"My name is …\"), city (\"from …\") and the last order ID, always read "
          "with `.get()` and a default.",
          "- **Vector memory:** each user turn is embedded with all-MiniLM-L6-v2 and stored with its turn number; "
          "`recall(query, k=2)` returns the most similar past turns by cosine similarity.",
          f"- **Context-window guard:** `MAX_CONTEXT_TOKENS = {MAX_CONTEXT_TOKENS}` (words); `history_for_prompt()` "
          "returns only the most recent turns that fit. Older turns leave the buffer view but stay in the vector "
          "memory and key facts.", "",
          "## 5. Scripted 12-turn session", "",
          table([[t["turn"], t["user"], t["answer"], t["rule"], ", ".join(t["tools"] + t["memory_used"]) or "none",
                  t["buffer_tokens"], "yes" if t["dropped"] else "no",
                  "; ".join(f"turn {r['turn']} ({r['score']:.2f})" for r in (t["recalled"] or [])) or "-"]
                 for t in tr],
                ["Turn", "User", "Answer", "Rule", "Tools / memory", "Buffer view (tokens)", "Older turns dropped?",
                 "Recalled turns (similarity), put in the prompt"]), "",
          f"The buffer view never exceeds {R['session_checks']['max_buffer_tokens']} tokens (limit {MAX_CONTEXT_TOKENS}).", "",
          "**Which memory component supplied each required answer:**", "",
          f"- Turn 3 (no order ID): the **key facts** (last order ID ORD000266, remembered from turn 2) triggered R6, "
          f"and the tools computed the delay and INR amount. Answer: {tr[2]['answer']}",
          f"- Turn 11: answered from the **key facts** (name and last order ID) after older turns were "
          f"{'dropped' if tr[10]['dropped'] else 'NOT dropped'} from the buffer view. Answer: {tr[10]['answer']}",
          f"- Turn 12: answered by **vector-memory recall**; recalled "
          + "; ".join(f"turn {r['turn']} (similarity {r['score']:.3f})" for r in (tr[11]["recalled"] or []))
          + f". Answer: {tr[11]['answer']}", "",
          "Checks: " + ", ".join(f"{k} = {v}" for k, v in R["session_checks"].items()) + ".", ""]

    L += ["## 6. Scenario evaluation (fresh session each)", "",
          table([[s["n"], s["message"], ", ".join(s["tools"]) or "none", s["delay"] if s["delay"] is not None else "-",
                  f"INR {s['inr']}" if s["inr"] is not None else "-", s["answer"],
                  json.dumps(s["expected"]), "✓" if s["ok"] else "✗"] for s in R["scenarios"]],
                ["#", "Message", "Tools called", "Delay (min)", "Compensation", "Answer", "Expected", "Match"]), "",
          f"**{sum(s['ok'] for s in R['scenarios'])} of 8 scenarios match.**", ""]

    L += ["## 7. Single agent or several", "",
          "I built one agent because the job is a short, linear flow: read one message, check the order, apply one "
          "policy and answer. All four tools share the same context (the order ID and the conversation memory), and "
          "a fixed rule table makes the choice of tools easy to test and explain. Several agents would add hand-offs, "
          "more places to lose context and more cost, with no gain at this size. I would split it if the work grew: "
          "for example many more tools, long multi-step cases, or teams that own different parts. Then I would use "
          "(1) a **Triage agent** that classifies the message, validates the order ID and hands over "
          "{category, order_id, customer key facts}; (2) an **Order agent** that runs the order, compensation and risk "
          "tools and hands over {delay, INR amount, risk flag}; and (3) a **Policy agent** that retrieves and "
          "answers from the handbook, receiving the question plus those results and returning the cited answer. "
          "A shared memory store would keep the key facts so no agent has to ask the customer twice.", ""]
    open("docs/agent_report.md", "w").write("\n".join(L))


if __name__ == "__main__":
    main()
