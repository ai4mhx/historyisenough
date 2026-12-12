"""CPU checks of the pipeline on synthetic text (no model, no transcripts).

    python tests/test_pipeline.py        (or: python -m pytest tests -q)
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scoring"))

from chunking import combine, split  # noqa: E402
from instruments import items  # noqa: E402
from make_scores import wide  # noqa: E402
from mask_rule import TOKEN, mask  # noqa: E402
from run import answer_budget, plan  # noqa: E402

words = lambda s: len(s.split())


def test_split_whole_when_it_fits():
    text = "\n".join(f"PATIENT: line {i}" for i in range(10))
    assert split(text, words, 10_000) == [text]


def test_split_covers_every_utterance_within_budget():
    lines = [f"PATIENT: utterance number {i} " + "word " * (i % 7) for i in range(200)]
    parts = split("\n".join(lines), words, 60, overlap=2)
    assert len(parts) > 1
    seen = [l for p in parts for l in p.split("\n")]
    assert set(seen) == set(lines)
    assert all(sum(words(l) + 1 for l in p.split("\n")) <= 60 for p in parts)
    # consecutive parts share the overlap
    assert parts[0].split("\n")[-2:] == parts[1].split("\n")[:2]


def test_split_cuts_an_overlong_utterance():
    parts = split("PATIENT: " + "w " * 500, words, 50)
    assert len(parts) > 1 and all(p.startswith("PATIENT: ") for p in parts)
    assert sum(p.count("w") for p in parts) >= 500


def test_combine_prefers_stated_evidence_then_severity():
    it = lambda s, t, c=0.5: dict(score=s, evidence_tag=t, confidence=c, rationale="")
    parts = [[it(0, "A"), it(3, "I")], None, [it(2, "E"), it(1, "I")], [it(1, "E"), it(4, "A")]]
    out = combine(parts, 2)
    assert (out[0]["score"], out[0]["evidence_tag"], out[0]["part"]) == (2, "E", 3)
    assert (out[1]["score"], out[1]["evidence_tag"], out[1]["part"]) == (3, "I", 1)
    assert combine([None, None], 2) is None
    assert combine([[it(1, "E")]], 1)[0]["part"] == 1


def test_plan_parts_fit_the_window():
    text = "\n".join(("CLINICIAN: how is your sleep?" if i % 2 == 0 else "PATIENT: " + "bad " * 30) for i in range(400))
    inputs = [dict(corpus="AIIMS", transcript_id="T1", condition="full", text=text)]
    for window in (6000, 100_000):
        jobs = plan(inputs, ["HAM-D", "MADRS"], words, words, window, 2)
        for j in jobs:
            assert words(j["prompt"]) + answer_budget(j["instrument"]) <= window
        n = {j["instrument"]: j["n_parts"] for j in jobs}
        assert (n["MADRS"] > 1) == (window == 6000)
    assert "part 1 of" not in jobs[0]["prompt"]  # a transcript that fits is scored whole, with the plain prompt


def test_mask_rule():
    t = "\n".join([
        "CLINICIAN: What brings you here?", "PATIENT: I came with my brother.",
        "CLINICIAN: How is your sleep?", "PATIENT: Not good.", "PATIENT: I lie awake for hours.",
        "CLINICIAN: और मन कैसा रहता है?", "PATIENT: मन उदास रहता है, रोना आता है।",
        "CLINICIAN: Any thoughts of ending your life?", "PATIENT: Sometimes I feel it is not worth living.",
        "CLINICIAN: Do you worry a lot?", "PATIENT: हाँ, बहुत टेंशन रहती है।",
        "CLINICIAN: Where do you work?", "PATIENT: In a shop near the station.",
    ])
    out, log = mask(t)
    lines = out.split("\n")
    assert log["n_items"] == 4 and not log["below_minimum"]
    assert log["domains"].split("; ") == ["suicidal thoughts", "depressed mood", "anxious mood and tension", "sleep"]
    assert lines[3] == lines[4] == lines[6] == lines[8] == lines[10] == f"PATIENT: {TOKEN}"
    assert lines[1] == "PATIENT: I came with my brother." and lines[12].endswith("station.")
    assert [l for l in lines if l.startswith("CLINICIAN:")] == [l for l in t.split("\n") if l.startswith("CLINICIAN:")]
    assert mask(t)[0] == out  # deterministic
    assert mask("CLINICIAN: Hello\nPATIENT: Hello")[1]["below_minimum"]


def test_score_tables_round_trip():
    src = os.path.join(HERE, "..", "scores", "machine-full.csv")
    w = pd.read_csv(src, dtype={"patient_id": str})
    rows = []
    for instr, short in (("HAM-D", "HAMD"), ("MADRS", "MADRS"), ("HAM-A", "HAMA"), ("PHQ-9", "PHQ9")):
        for i in range(1, len(items(instr)) + 1):
            for pid, v in zip(w.patient_id, w[f"{short}_Q{i}"]):
                rows.append(dict(transcript_id=pid, instrument=instr, item=i, pred=v))
    back = wide(pd.DataFrame(rows), "pred")
    assert list(back.columns) == list(w.columns)
    num = [c for c in w.columns if c != "patient_id"]
    assert list(back.patient_id) == list(w.patient_id)
    assert (back[num].astype("Int64").fillna(-1) == w[num].astype("Int64").fillna(-1)).all().all()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
