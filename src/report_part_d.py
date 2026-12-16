"""Part D: build the policy store, evaluate retrieval, choose MIN_SCORE from evidence,
run the hallucination check and write docs/rag_report.md.

Run: python -m src.report_part_d
Writes data/processed/policy_store.jsonl, models/rag_config.json, models/part_d_results.json, docs/rag_report.md.
"""
import json

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src import rag
from src.llm import NO_ANSWER, answer, build_prompt
from src.rag import (CHUNK_SIZE, RAG_CONFIG, STORE, build_store, cosine_sim, fixed_chunks, keyword_retrieve,
                     load_handbook, overlapping_policies, retrieve, section_chunks)

RESULTS = "models/part_d_results.json"
QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]
# the vocabulary gap behind each question where plain keyword matching can miss the policy
VOCAB_GAP = {
    1: "\"reached after an hour\" / \"wait\" vs the policy's \"arrives 60 minutes or more after the promised ETA\"",
    2: "\"money back in my bank\" vs \"refunds go back to the original payment method\"",
    3: "\"forgot to include\" vs \"missing or incorrect item\"",
    4: "\"stone cold and soggy\" vs \"cold, stale, spilled\" (only \"cold\" is shared)",
    5: "\"debited\" / \"did not go through\" vs \"deducted\" / \"not confirmed\"",
    6: "\"pay by cash\" / \"rupee\" vs \"Cash on Delivery\" / \"INR\", while \"order\" matches every policy",
    7: "\"changed my mind\" / \"charge\" vs \"cancelled free of charge\"",
    8: "\"coupons\" vs \"promo code\"",
    9: "\"new SIM\" / \"update\" vs \"mobile number can be changed\"",
    10: "\"freezes\" vs \"freezing\" (no stemming in the baseline)",
    11: "\"small orders\" / \"pay delivery fee\" vs \"free delivery on orders above 199 INR\"",
    12: "\"nobody solved my issue for three days\" vs \"unresolved for 48 hours ... escalated\"",
}
# what each question could be confused with, used to explain a semantic miss
CONFUSION = {
    1: "it is about food and waiting, which also fits food-quality wording",
    2: "it mentions cancelling (P07) as well as getting money back (P02)",
    3: "a short message with one rare word (raita) gives the embedding little to work with",
    4: "cold food after delivery is close to late-delivery wording",
    5: "money and UPI also appear in the refund-timeline policy (P02)",
    6: "paying and order value also appear in other money policies",
    7: "a charge after ordering is close to payment and refund wording",
    8: "two coupons together is close to discounts and wallet cashback wording",
    9: "account and number wording overlaps with app and sign-in problems",
    10: "app wording overlaps with account problems (P09)",
    11: "delivery fee and order value also appear in the Cash on Delivery policy (P06)",
    12: "days and waiting also appear in refund and reversal timelines",
}


def table(rows, headers):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def word_cut(text, chunk):
    """Describe where a fixed-size chunk boundary splits a word, or None."""
    s, e = chunk["start"], chunk["end"]
    cuts = []
    if s > 0 and text[s - 1].isalnum() and text[s].isalnum():
        frag = text[s:].split()[0]
        cuts.append(f"starts mid-word with \"{frag}\" (the full word is \"{(text[:s].split()[-1] + frag).strip('.,;:')}\")")
    if e < len(text) and text[e - 1].isalnum() and text[e].isalnum():
        frag = text[:e].split()[-1]
        cuts.append(f"ends mid-word with \"{frag}\" (the full word is \"{(frag + text[e:].split()[0]).strip('.,;:')}\")")
    return "; ".join(cuts) or None


def main():
    text = load_handbook()
    sections, fixed = section_chunks(text), fixed_chunks(text)
    assert len(sections) == 12 and all(c["id"] == f"P{i + 1:02d}" for i, c in enumerate(sections))
    for c in fixed:
        c["policies"] = overlapping_policies(c, sections)
    R = {"n_section": len(sections), "n_fixed": len(fixed), "chars": len(text)}

    # embeddings, persisted section store, in-memory fixed store
    sec_store = build_store(sections, STORE)
    rag._cache.pop(STORE, None)
    fix_store = build_store(fixed)
    for e, c in zip(fix_store, fixed):
        e["policies"] = c["policies"]
    S = np.array([e["vector"] for e in sec_store])
    F = np.array([e["vector"] for e in fix_store])
    assert S.shape[1] == 384 and F.shape[1] == 384
    R["shapes"] = {"section": list(S.shape), "fixed": list(F.shape)}

    # cosine_sim versus scikit-learn on 27 pairs
    pairs = [(F[i], S[i % 12]) for i in range(len(F))] + [(S[i], S[(i + 1) % 12]) for i in range(12)]
    diffs = [abs(cosine_sim(a, b) - cosine_similarity([a], [b])[0, 0]) for a, b in pairs]
    assert max(diffs) < 1e-6
    R["cosine"] = {"pairs": len(pairs), "max_diff": max(diffs)}

    # retrieval evaluation
    fixed_by_id = {c["id"]: c for c in fixed}
    rows = []
    for i, (q, gold) in enumerate(QUESTIONS, 1):
        sec = retrieve(q, k=3)
        fix = retrieve(q, k=3, store=fix_store)
        kw = keyword_retrieve(q, sections, k=3)
        rows.append({
            "n": i, "q": q, "gold": gold,
            "sec_top": [r["id"] for r in sec], "sec_score": sec[0]["score"],
            "fix_top": [r["id"] for r in fix], "fix_score": fix[0]["score"],
            "fix_top_policies": [fixed_by_id[r["id"]]["policies"] for r in fix],
            "kw_top": [r["id"] for r in kw], "kw_score": kw[0]["score"] if kw else 0,
        })
    for r in rows:
        r["sec_hit1"] = r["sec_top"][0] == r["gold"]
        r["sec_hit3"] = r["gold"] in r["sec_top"]
        r["fix_hit1"] = r["gold"] in r["fix_top_policies"][0]
        r["fix_hit3"] = any(r["gold"] in p for p in r["fix_top_policies"])
        r["kw_hit1"] = bool(r["kw_top"]) and r["kw_top"][0] == r["gold"]
        r["kw_hit3"] = r["gold"] in r["kw_top"]
    R["eval"] = rows

    # choose MIN_SCORE from evidence: top-1 section scores of correct in-scope answers vs out-of-scope questions
    oos = [{"q": q, "top": retrieve(q, k=1)[0]} for q in OUT_OF_SCOPE]
    oos_max = max(o["top"]["score"] for o in oos)
    correct_scores = [r["sec_score"] for r in rows if r["sec_hit1"]]
    in_min = min(correct_scores) if correct_scores else 1.0
    if in_min > oos_max:
        ms = round((in_min + oos_max) / 2, 3)
        why = (f"The lowest top-1 score of a correctly retrieved in-scope question is {in_min:.3f} and the highest "
               f"top-1 score of an out-of-scope question is {oos_max:.3f}. MIN_SCORE is set halfway between them, "
               f"{ms}, so it separates the two groups with the widest margin on both sides.")
    else:
        ms = round(oos_max + 0.01, 3)
        why = (f"The highest out-of-scope top-1 score ({oos_max:.3f}) is above the lowest correct in-scope score "
               f"({in_min:.3f}), so no threshold separates them perfectly. MIN_SCORE is set just above the "
               f"out-of-scope maximum, {ms}, so all three are refused; the in-scope questions below it are reported "
               "as wrongly refused.")
    with open(RAG_CONFIG, "w") as f:
        json.dump({"MIN_SCORE": ms, "evidence": why}, f, indent=2)
    rag._cache.pop("min_score", None)
    R["min_score"], R["min_score_why"] = ms, why

    # hallucination check with answer()
    checks = []
    for q, gold in QUESTIONS:
        a = answer(q)
        checks.append({"q": q, "expected": gold, "top_id": a["top_id"], "score": a["top_score"],
                       "answer": a["answer"], "ok": a["answer"].endswith(f"[{gold}]")})
    for q in OUT_OF_SCOPE:
        a = answer(q)
        checks.append({"q": q, "expected": "refuse", "top_id": a["top_id"], "score": a["top_score"],
                       "answer": a["answer"], "ok": a["answer"] == NO_ANSWER})
    R["checks"] = checks
    R["example_prompt"] = answer(QUESTIONS[4][0])["prompt"]
    with open(RESULTS, "w") as f:
        json.dump(R, f, indent=2, default=float)
    write_report(R, text, fixed)
    print(f"section hit@1 {sum(r['sec_hit1'] for r in rows)}/12 | fixed hit@1 {sum(r['fix_hit1'] for r in rows)}/12 | "
          f"keyword hit@1 {sum(r['kw_hit1'] for r in rows)}/12 | MIN_SCORE {ms} | "
          f"in-scope correct {sum(c['ok'] for c in checks[:12])}/12 | refused {sum(c['ok'] for c in checks[12:])}/3")


def write_report(R, text, fixed):
    rows = R["eval"]
    L = ["# RAG report (Part D)", "",
         "Numbers below are written by `python -m src.report_part_d` (embeddings: all-MiniLM-L6-v2 on CPU).", ""]

    # 1. chunking
    L += ["## 1. Chunking", "",
          table([["Section chunker (one chunk per policy, ID kept)", R["n_section"]],
                 [f"Fixed-size chunker ({CHUNK_SIZE} characters over the whole handbook)", R["n_fixed"]]],
                ["Chunker", "Chunks"]), "",
          f"The handbook has {R['chars']} characters.", "",
          "### Fixed-size chunks cut in the middle of a word", ""]
    shown = 0
    for c in fixed:
        cut = word_cut(text, c)
        if cut and shown < 3:
            shown += 1
            L += [f"**{c['id']}** (characters {c['start']}–{c['end']}, overlaps {', '.join(c['policies'])}): {cut}.", "",
                  "```", c["text"], "```", ""]
    L += ["A chunk that starts or ends mid-word carries a broken token that the embedding model cannot read as the "
          "real word, and a chunk that ends mid-sentence can drop the condition or the number that gives the rule its "
          "meaning (for example the time limit or INR amount ends up in the next chunk). It can also join the end of "
          "one policy with the start of another, so one vector mixes two unrelated rules and matches both weakly. The "
          "section chunker avoids this because every chunk is one complete policy with its ID.", ""]

    # 2. embeddings and cosine
    L += ["## 2. Embeddings and cosine similarity", "",
          f"Embedding matrices: section chunks {R['shapes']['section'][0]} × {R['shapes']['section'][1]}, fixed chunks "
          f"{R['shapes']['fixed'][0]} × {R['shapes']['fixed'][1]} (asserted to have 384 columns).", "",
          f"`cosine_sim(a, b)` = dot(a, b) / (|a| × |b|), written by hand. Checked against "
          f"`sklearn.metrics.pairwise.cosine_similarity` on {R['cosine']['pairs']} vector pairs: largest absolute "
          f"difference **{R['cosine']['max_diff']:.2e}** (required below 1e-6).", "",
          "## 3. Store and retrieve", "",
          f"The section store is saved as plain JSON lines in `{STORE}`: each line has the chunk ID (policy ID), title, "
          "original text and its 384-number vector. `retrieve(query, k=3, store=...)` embeds the query with the same "
          "model, scores every chunk with `cosine_sim`, and returns the top k IDs, texts and scores in descending order.", ""]

    # 4. evaluation
    def hits(key):
        n = sum(r[key] for r in rows)
        return f"{n}/12 ({n / 12 * 100:.0f}%)"
    L += ["## 4. Retrieval evaluation", "",
          "A fixed-size chunk counts as correct if it overlaps the text of the correct policy section. The keyword "
          "baseline scores each section by how many query words it contains (lowercased, stop words removed); "
          "sections sharing no word are not returned.", "",
          table([["Semantic, section chunks", hits("sec_hit1"), hits("sec_hit3")],
                 ["Semantic, fixed-size chunks", hits("fix_hit1"), hits("fix_hit3")],
                 ["Keyword baseline, section chunks", hits("kw_hit1"), hits("kw_hit3")]],
                ["Method", "hit@1", "hit@3"]), "",
          table([[r["n"], r["q"], r["gold"],
                  f"{r['sec_top'][0]} ({r['sec_score']:.3f}) {'✓' if r['sec_hit1'] else '✗'}",
                  f"{r['fix_top'][0]} → {'/'.join(r['fix_top_policies'][0])} ({r['fix_score']:.3f}) {'✓' if r['fix_hit1'] else '✗'}",
                  (f"{r['kw_top'][0]} ({r['kw_score']} words) " if r["kw_top"] else "no match ") + ("✓" if r["kw_hit1"] else "✗")]
                 for r in rows],
                ["#", "Question", "Correct", "Semantic section top-1 (score)", "Semantic fixed top-1 → policies (score)",
                 "Keyword top-1"]), ""]
    gaps = [r for r in rows if not r["kw_hit1"] and r["sec_hit1"]]
    L += ["### Where the keyword baseline fails and semantic retrieval succeeds", ""]
    L += [f"- Q{r['n']}: {VOCAB_GAP[r['n']]}." for r in gaps] or ["- None."]
    misses = [r for r in rows if not r["sec_hit1"]]
    L += ["", "### Where semantic retrieval (section chunks) fails", ""]
    L += [f"- Q{r['n']}: retrieved {r['sec_top'][0]} instead of {r['gold']} ({'still in the top 3' if r['sec_hit3'] else 'not in the top 3'}); "
          f"likely reason: {CONFUSION[r['n']]}." for r in misses] or ["- None: every question's top-1 section is correct."]
    L += [""]

    # 5. prompt and mock LLM
    L += ["## 5. Prompt and mock LLM", "",
          "`build_prompt(query, chunks, history)` returns one string with the labelled sections **Goal**, **Context** "
          "(each chunk prefixed with its source tag, a policy ID or [MEMORY]), **Constraint**, **Format** and "
          "**Example** (one answer with a citation, one refusal), plus History and Question. The static part is saved "
          "in `prompts/system_prompt.md`. `mock_llm(prompt)` is deterministic and makes no network call: it reads the "
          "Context section, answers from the first chunk only (at most two sentences, under 80 words) and ends with "
          "that chunk's tag, or returns exactly `No policy found for this question.` when the context is marked "
          "INSUFFICIENT CONTEXT. `answer(query)` retrieves the top 3 sections and treats the context as sufficient "
          "only if the top-1 score is at least MIN_SCORE.", "",
          "Example prompt (Q5):", "", "```", R["example_prompt"], "```", ""]

    # 6. hallucination check
    ch = R["checks"]
    wrong_refused = [c for c in ch[:12] if c["answer"] == NO_ANSWER]
    L += ["## 6. Hallucination check", "",
          f"**MIN_SCORE = {R['min_score']}** (stored in `models/rag_config.json`, read by `src/rag.py`). "
          f"Evidence: {R['min_score_why']}", "",
          table([[i + 1, c["q"], c["expected"], c["top_id"], f"{c['score']:.3f}", c["answer"], "✓" if c["ok"] else "✗"]
                 for i, c in enumerate(ch)],
                ["#", "Query", "Expected", "Top-1", "Top-1 score", "answer()", "Correct?"]), "",
          f"- In-scope questions answered with the correct policy ID: **{sum(c['ok'] for c in ch[:12])} of 12**.",
          f"- Out-of-scope questions correctly refused: **{sum(c['ok'] for c in ch[12:])} of 3**.",
          f"- In-scope questions wrongly refused by MIN_SCORE: **{len(wrong_refused)}**"
          + (": " + ", ".join(c["q"] for c in wrong_refused) if wrong_refused else "") + ".", ""]

    # 7. RAG versus fine-tuning
    L += ["## 7. RAG versus fine-tuning", "",
          "The care handbook changes often: the 30-minute and 60-minute delay limits, the INR 50 and INR 100 credits or "
          "the INR 2000 Cash on Delivery cap can all be revised. With retrieval, a change means editing policies.md and "
          "re-embedding 12 short chunks, which takes seconds and is live at once. A fine-tuned model would have to be "
          "retrained and re-tested for every change, and could keep repeating the old limit from its weights. Retrieval "
          "also shows its source: each answer cites the policy ID it came from, so a care agent can check it, and "
          "when nothing relevant is found the system can refuse instead of inventing a rule. A trained model is the "
          "better tool for refund-risk prediction (Part B): the answer is a probability learned from thousands of "
          "labelled past orders and numeric patterns such as delay and rating, which no document can be looked up for.", ""]
    open("docs/rag_report.md", "w").write("\n".join(L))


if __name__ == "__main__":
    main()
