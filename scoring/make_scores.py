"""Score tables: one row per transcript and one column per item, with the scale totals.

    python scoring/make_scores.py --preds results/study_AIIMS_preds.csv --out scores   # machine-<condition>.csv
    python scoring/make_scores.py --refs data/refs.csv --out scores                    # human.csv

Columns: patient_id, HAMD_Q1..17, HAMD_Total, MADRS_Q1..10, MADRS_Total, HAMA_Q1..14, HAMA_Total, PHQ9_Q1..9,
PHQ9_Total. A cell is blank when the item was not rated (clinician) or the output could not be parsed (model).
A total is the sum of the items and is given only when every item of the scale is present.
These tables are the input of analysis/study_model_agreement.py.
"""
import argparse
import os

import pandas as pd

from instruments import items

SCALES = [("HAM-D", "HAMD"), ("MADRS", "MADRS"), ("HAM-A", "HAMA"), ("PHQ-9", "PHQ9")]


def wide(long, value):
    """long: transcript_id, instrument, item, <value>  ->  wide score table."""
    ids = sorted(long.transcript_id.astype(str).unique())
    out = pd.DataFrame({"patient_id": ids}).set_index("patient_id")
    for instr, short in SCALES:
        n = len(items(instr))
        d = long[long.instrument == instr].dropna(subset=[value])
        t = d.pivot_table(index="transcript_id", columns="item", values=value, aggfunc="first")
        t = t.reindex(index=ids, columns=range(1, n + 1))
        mx = [m for _, _, m, _ in items(instr)]
        t = t.clip(lower=0, upper=pd.Series(mx, index=range(1, n + 1)), axis=1)
        for i in range(1, n + 1):
            out[f"{short}_Q{i}"] = t[i].astype("Int64")
        out[f"{short}_Total"] = t.sum(axis=1, skipna=False).astype("Int64")
    return out.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", help="long prediction table written by run.py")
    ap.add_argument("--refs", help="long clinician reference table written by prepare.py")
    ap.add_argument("--corpus", default="AIIMS")
    ap.add_argument("--out", default="scores")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.refs:
        r = pd.read_csv(a.refs, dtype={"transcript_id": str})
        r = r[r.corpus == a.corpus]
        wide(r, "ref").to_csv(os.path.join(a.out, "human.csv"), index=False)
        print("wrote human.csv:", r.transcript_id.nunique(), "transcripts")
    if a.preds:
        p = pd.read_csv(a.preds, dtype={"transcript_id": str})
        p = p[p.corpus == a.corpus]
        for cond, d in p.groupby("condition"):
            wide(d, "pred").to_csv(os.path.join(a.out, f"machine-{cond}.csv"), index=False)
            print(f"wrote machine-{cond}.csv:", d.transcript_id.nunique(), "transcripts")


if __name__ == "__main__":
    main()
