"""Fast smoke tests for the core rules of the project (no model downloads, no network).

Run from the repository root:  python -m tests.test_smoke
(The functions are also named test_* so pytest can collect them if it is installed.)
"""
import numpy as np

from src.llm import NO_ANSWER, build_prompt, mock_llm
from src.rag import cosine_sim
from src.text import clean_text, preprocess
from src.tools import check_delay_compensation, get_order_details


def test_clean_text_removes_noise():
    toks = clean_text("Hey @swiggy my order #ORD000123 is LATE!!! https://x.com/a #fail 2 times")
    assert toks == ["hey", "my", "is", "late", "times"], toks
    assert all(t.isalpha() for t in preprocess("Refunded twice?? Still waiting, ORD000777"))


def test_cosine_sim_matches_numpy():
    rng = np.random.default_rng(42)
    for _ in range(20):
        a, b = rng.normal(size=384), rng.normal(size=384)
        ref = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
        assert abs(cosine_sim(a, b) - ref) < 1e-9


def test_order_id_validation():
    assert "error" in get_order_details("ORD00026")      # five digits
    assert "error" in get_order_details("ORD999999")     # well-formed but unknown
    assert get_order_details("ORD000266")["order_id"] == "ORD000266"


def test_delay_compensation_boundaries():
    expected = {"ORD000266": (104, 100), "ORD000047": (58, 50), "ORD000009": (30, 50),
                "ORD000001": (29, 0), "ORD000002": (8, 0)}
    for oid, (delay, inr) in expected.items():
        c = check_delay_compensation(oid)
        assert (c["delay_min"], c["compensation_inr"], c["policy_id"]) == (delay, inr, "P01"), (oid, c)


def test_mock_llm_cites_or_refuses():
    cited = mock_llm(build_prompt("UPI refund time?", [{"source": "P02", "text": "UPI refunds take 2 to 3 business days."}]))
    assert cited.endswith("[P02]"), cited
    assert mock_llm(build_prompt("Capital of Australia?", [])) == NO_ANSWER


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} smoke tests passed")
