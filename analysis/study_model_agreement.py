"""Study-model agreement with clinician ratings under full, masked and partial context
(Table 2, Figs 2-3, study-model rows of Table 3, Supplementary Tables 1-6).

Input is a folder of wide score tables, one row per transcript and one column per item
(`HAMD_Q1..17`, `MADRS_Q1..10`, `HAMA_Q1..14`, `PHQ9_Q1..9`, plus `<SCALE>_Total`):

    human.csv            clinician ratings (blank = not rated)
    machine-full.csv     study-model scores, full transcript
    machine-masked.csv   study-model scores, masked transcript
    machine-partial.csv  study-model scores, first 40% of patient utterances

    python analysis/study_model_agreement.py --scores-dir scores --long data/study_item_scores.csv \
        --out results/study_model [--paired results/llama3b_AIIMS_eval.csv ...]

`--long` is the long table (transcript_id, instrument, item, condition, pred, ref) written from the score
folder; it holds patient-level rows, so keep it out of git. With `--long` alone the tables are recomputed
from it.

Rules
* Sample: transcripts with a clinician rating on at least one of the HAM-D, HAM-A and MADRS.
* Item level (kappa, mean item kappa): every item with a clinician rating is used.
* Scale level (totals): only transcripts in which the clinician rated every item of the instrument.
* 95% CIs: Fisher's z for Pearson r and Spearman rho (Fieller-Hartley-Pearson standard error for rho);
  2,000 transcript-level bootstrap resamples for kappa, mean item kappa, MAE, RMSE and ICC(2,1).
* Context: masked and partial context are compared with full context on the same transcripts; the
  differences in r, MAE and mean item kappa carry paired transcript-level bootstrap CIs.
* `--paired` takes one or more comparison-model evaluation files (long format, as read by evaluate.py) and
  repeats the scale-level analysis on exactly the (transcript, instrument) pairs used for the comparison
  models. For each comparison model and condition it also gives the paired difference in Pearson r and
  in MAE (study model minus comparison model) with a transcript-level bootstrap CI.

Outputs (aggregate only, no patient-level rows):
    table2_scale_level.csv              Table 2 (all three conditions)
    supp_table1_item_kappa.csv          Supplementary Table 1, Fig. 2 (full context)
    item_kappa_by_condition.csv         item kappa under every condition
    context_differences.csv             masked and partial minus full, same transcripts (Fig. 3)
    context_score_shift.csv             how much the model's item scores change with context
    supp_table2_coverage.csv            how many transcripts carry each clinician rating
    supp_table3_paired_subset.csv       study model on the comparison-model transcripts (with --paired)
    supp_table3_paired_differences.csv  study model minus each comparison model, same transcripts
    suicide_items.csv                   direction of errors on HAM-D item 3 and MADRS item 10
    reference_summary.csv               clinician total scores, mean (SD) and range (Table 1)
    phq9_single_case.csv                the one clinician-completed PHQ-9
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402
from evaluate import cluster_boot, icc21, item_max, wkappa  # noqa: E402

PREFIX = {"HAM-D": ("HAMD", 17), "HAM-A": ("HAMA", 14), "MADRS": ("MADRS", 10), "PHQ-9": ("PHQ9", 9)}
CONDITIONS = ["full", "masked", "partial"]
ORDER = ["HAM-D", "HAM-A", "MADRS", "PHQ-9"]
ITEM_NAMES = {
    "HAM-D": ["Depressed mood", "Feelings of guilt", "Suicide", "Insomnia: early", "Insomnia: middle",
              "Insomnia: late", "Work and activities", "Retardation", "Agitation", "Anxiety, psychic",
              "Anxiety, somatic", "Somatic symptoms, gastrointestinal", "General somatic symptoms",
              "Genital symptoms", "Hypochondriasis", "Loss of weight", "Insight"],
    "HAM-A": ["Anxious mood", "Tension", "Fears", "Insomnia", "Intellectual", "Depressed mood",
              "Somatic (muscular)", "Somatic (sensory)", "Cardiovascular symptoms", "Respiratory symptoms",
              "Gastrointestinal symptoms", "Genitourinary symptoms", "Autonomic symptoms", "Behaviour at interview"],
    "MADRS": ["Apparent sadness", "Reported sadness", "Inner tension", "Reduced sleep", "Reduced appetite",
              "Concentration difficulties", "Lassitude", "Inability to feel", "Pessimistic thoughts",
              "Suicidal thoughts"],
}


def landis_koch(k):
    if not np.isfinite(k):
        return ""
    for hi, name in ((0.0, "Poor"), (0.20, "Slight"), (0.40, "Fair"), (0.60, "Moderate"), (0.80, "Substantial")):
        if k < hi or (hi > 0 and round(k, 2) <= hi):
            return name
    return "Almost perfect"


def scores_to_long(folder):
    """Long table from human.csv and machine-<condition>.csv: transcript_id, instrument, item, condition, pred, ref."""
    h = pd.read_csv(os.path.join(folder, "human.csv"), dtype={"patient_id": str}).set_index("patient_id")
    rows = []
    for cond in CONDITIONS:
        f = os.path.join(folder, f"machine-{cond}.csv")
        if not os.path.exists(f):
            continue
        m = pd.read_csv(f, dtype={"patient_id": str}).set_index("patient_id")
        for instr, (pre, k) in PREFIX.items():
            q = [f"{pre}_Q{i}" for i in range(1, k + 1)]
            if not m[q].notna().all().all():
                raise ValueError(f"{cond} {instr}: missing model scores")
            if (m[q].sum(axis=1) != m[f"{pre}_Total"]).any():
                raise ValueError(f"{cond} {instr}: model totals do not equal the item sums")
            for pid in m.index:
                for i, c in enumerate(q, 1):
                    ref = h.loc[pid, c] if pid in h.index else np.nan
                    for name, v in (("model", m.loc[pid, c]), ("clinician", ref)):
                        if pd.notna(v) and not (float(v).is_integer() and 0 <= v <= item_max(instr, i)):
                            raise ValueError(f"{instr} item {i} {pid}: {name} score {v} outside the item range")
                    rows.append(dict(transcript_id=str(pid).strip(), instrument=instr, item=i, condition=cond,
                                     pred=int(m.loc[pid, c]), ref=ref))
    return pd.DataFrame(rows)


def fisher_ci(r, n, rho=False):
    """95% CI by Fisher's z; for Spearman's rho the Fieller-Hartley-Pearson standard error sqrt(1.06/(n-3))."""
    se = np.sqrt((1.06 if rho else 1.0) / (n - 3))
    z = np.arctanh(r)
    return np.tanh(z - 1.959964 * se), np.tanh(z + 1.959964 * se)


def complete(df):
    """Rows of (transcript, instrument) pairs in which the clinician rated every item."""
    n = df.groupby(["transcript_id", "instrument"]).ref.transform(lambda s: s.notna().all())
    out = df[n].copy()
    out["ref"] = out.ref.astype(int)
    return out


def loo_mean_mae(t):
    """Mean predictor: every transcript is assigned the mean clinician total of the other transcripts."""
    ref = t.ref.values.astype(float)
    return float(np.mean(np.abs(ref - (ref.sum() - ref) / (len(ref) - 1))))


def scale_row(g, instr, weights, items=None):
    """g: complete-rating rows (totals). items: rows used for item kappa (default g)."""
    items = g if items is None else items
    t = g.groupby("transcript_id")[["pred", "ref"]].sum()
    n = len(t)
    r, p = stats.pearsonr(t.pred, t.ref)
    rho, p_rho = stats.spearmanr(t.pred, t.ref)
    d = t.pred - t.ref
    tot = lambda s: s.groupby("transcript_id")[["pred", "ref"]].sum()
    boot = {
        "icc21": lambda s: icc21(tot(s).pred.values, tot(s).ref.values),
        "mae": lambda s: float(np.mean(np.abs(tot(s).pred - tot(s).ref))),
        "rmse": lambda s: float(np.sqrt(np.mean((tot(s).pred - tot(s).ref) ** 2))),
    }
    kappa = lambda s: float(np.nanmean([
        wkappa(h.ref, h.pred, list(range(item_max(instr, it) + 1)), weights) for it, h in s.groupby("item")]))
    row = dict(instrument=instr, n=n, pearson_r=r, r_lo=fisher_ci(r, n)[0], r_hi=fisher_ci(r, n)[1],
               t=r * np.sqrt((n - 2) / (1 - r ** 2)), df=n - 2, p=p,
               spearman_rho=rho, rho_lo=fisher_ci(rho, n, True)[0], rho_hi=fisher_ci(rho, n, True)[1], p_rho=p_rho)
    for name, fn in boot.items():
        e, lo, hi, _ = cluster_boot(g, fn)
        row.update({name: e, f"{name}_lo": lo, f"{name}_hi": hi})
    e, lo, hi, _ = cluster_boot(items, kappa)
    row.update(mean_item_kappa=e, mean_item_kappa_lo=lo, mean_item_kappa_hi=hi,
               n_item_ratings=len(items), n_transcripts_item_level=items.transcript_id.nunique())
    row.update(bias=d.mean(), loa_lo=d.mean() - 1.96 * d.std(ddof=1), loa_hi=d.mean() + 1.96 * d.std(ddof=1),
               mean_predictor_mae=loo_mean_mae(t), ref_mean=t.ref.mean(), ref_sd=t.ref.std(ddof=1),
               ref_min=t.ref.min(), ref_max=t.ref.max(), pred_mean=t.pred.mean(), pred_sd=t.pred.std(ddof=1))
    return row


def item_rows(df, weights):
    rows = []
    for (instr, item), g in df.dropna(subset=["ref"]).groupby(["instrument", "item"]):
        if instr not in ITEM_NAMES:
            continue
        g = g.assign(ref=g.ref.astype(int))
        labels = list(range(item_max(instr, item) + 1))
        k, lo, hi, _ = cluster_boot(g, lambda s: wkappa(s.ref, s.pred, labels, weights))
        rows.append(dict(instrument=instr, item=item, item_name=ITEM_NAMES[instr][item - 1], n=len(g), kappa=k,
                         ci_lo=lo, ci_hi=hi, agreement=landis_koch(k), exact_agreement=(g.pred == g.ref).mean(),
                         within_one=((g.pred - g.ref).abs() <= 1).mean(),
                         mean_clinician=g.ref.mean(), mean_model=g.pred.mean()))
    out = pd.DataFrame(rows)
    out["k"] = out.instrument.map(ORDER.index)
    return out.sort_values(["k", "item"]).drop(columns="k")


def paired_differences(sub, files):
    """Study model minus comparison model on the same transcripts and condition: Pearson r and MAE of totals."""
    rows = []
    for f, cond in [(f, c) for f in files for c in sorted(sub.condition.unique(), key=CONDITIONS.index)]:
        s = sub[sub.condition == cond].groupby(["instrument", "transcript_id"])[["pred", "ref"]].sum()
        e = pd.read_csv(f, dtype={"transcript_id": str})
        name = e.model.iloc[0] if "model" in e else os.path.basename(f).split("_")[0]
        e = e[e.condition == cond]
        c = e.groupby(["instrument", "transcript_id"]).pred.sum().rename("cmp")
        for instr in ITEM_NAMES:
            t = s.loc[instr].join(c.loc[instr], how="inner")
            dr = lambda x: stats.pearsonr(x.pred, x.ref)[0] - stats.pearsonr(x.cmp, x.ref)[0]
            dm = lambda x: float(np.mean(np.abs(x.pred - x.ref)) - np.mean(np.abs(x.cmp - x.ref)))
            row = dict(instrument=instr, condition=cond, comparison_model=name, n=len(t),
                       r_study=stats.pearsonr(t.pred, t.ref)[0], r_comparison=stats.pearsonr(t.cmp, t.ref)[0],
                       mae_study=np.mean(np.abs(t.pred - t.ref)), mae_comparison=np.mean(np.abs(t.cmp - t.ref)))
            for key, fn in (("delta_r", dr), ("delta_mae", dm)):
                reps = []
                for _ in range(ev.B):
                    x = t.iloc[ev.RNG.integers(0, len(t), len(t))]
                    if x.ref.nunique() > 1 and x.pred.nunique() > 1 and x.cmp.nunique() > 1:
                        reps.append(fn(x))
                reps = np.array(reps)
                lo, hi = np.percentile(reps, [2.5, 97.5])
                p = 2 * min((reps <= 0).mean(), (reps >= 0).mean())
                row.update({key: fn(t), f"{key}_lo": lo, f"{key}_hi": hi, f"{key}_p": max(p, 1 / ev.B)})
            rows.append(row)
    return pd.DataFrame(rows)


def context_differences(comp, items, weights):
    """Masked and partial context minus full context on the same transcripts, with paired bootstrap CIs."""
    rows = []
    for instr in ITEM_NAMES:
        tot = comp[comp.instrument == instr].groupby(["transcript_id", "condition"])[["pred", "ref"]].sum().unstack()
        it = items[items.instrument == instr]
        ids = np.array(sorted(tot.index))
        by_id = {c: {t: g for t, g in it[it.condition == c].groupby("transcript_id")} for c in it.condition.unique()}
        kap = lambda pick, c: float(np.nanmean([
            wkappa(h.ref, h.pred, list(range(item_max(instr, i) + 1)), weights)
            for i, h in pd.concat([by_id[c][t] for t in pick]).groupby("item")]))
        r_ = lambda x, c: stats.pearsonr(x["pred"][c], x["ref"][c])[0]
        mae = lambda x, c: float(np.mean(np.abs(x["pred"][c] - x["ref"][c])))
        item_ids = np.array(sorted(by_id["full"]))
        for cond in [c for c in CONDITIONS[1:] if c in by_id]:
            fns = {"delta_r": (ids, lambda pick: r_(tot.loc[pick], cond) - r_(tot.loc[pick], "full")),
                   "delta_mae": (ids, lambda pick: mae(tot.loc[pick], cond) - mae(tot.loc[pick], "full")),
                   "delta_mean_item_kappa": (item_ids, lambda pick: kap(pick, cond) - kap(pick, "full"))}
            row = dict(instrument=instr, condition=cond, n=len(ids), n_transcripts_item_level=len(item_ids))
            for key, (pool, fn) in fns.items():
                reps = []
                for _ in range(ev.B):
                    try:
                        v = fn(pool[ev.RNG.integers(0, len(pool), len(pool))])
                    except ValueError:
                        continue
                    if np.isfinite(v):
                        reps.append(v)
                reps = np.array(reps)
                lo, hi = np.percentile(reps, [2.5, 97.5])
                p = 2 * min((reps <= 0).mean(), (reps >= 0).mean())
                row.update({key: fn(pool), f"{key}_lo": lo, f"{key}_hi": hi, f"{key}_p": min(max(p, 1 / ev.B), 1.0)})
            rows.append(row)
    return pd.DataFrame(rows)


def score_shift(df):
    """How far the model's own scores move when context is removed (all scored transcripts in the sample)."""
    rows = []
    w = df.pivot_table(index=["instrument", "transcript_id", "item"], columns="condition", values="pred")
    for instr in ITEM_NAMES:
        x = w.loc[instr]
        t = x.groupby("transcript_id").sum()
        for cond in [c for c in CONDITIONS[1:] if c in x]:
            d = t[cond] - t.full
            rows.append(dict(instrument=instr, condition=cond, n_transcripts=len(t), n_items=len(x),
                             items_identical=(x[cond] == x.full).mean(), items_lower=(x[cond] < x.full).mean(),
                             items_higher=(x[cond] > x.full).mean(), mean_total_full=t.full.mean(),
                             mean_total=t[cond].mean(), mean_change_total=d.mean(), sd_change_total=d.std(ddof=1),
                             totals_identical=int((d == 0).sum()), totals_lower=int((d < 0).sum()),
                             totals_higher=int((d > 0).sum())))
    return pd.DataFrame(rows)


def suicide_items(df):
    rows = []
    for instr, item in (("HAM-D", 3), ("MADRS", 10)):
        g = df[(df.instrument == instr) & (df.item == item)].dropna(subset=["ref"])
        pos = g[g.ref > 0]
        rows.append(dict(instrument=instr, item=item, n=len(g), clinician_positive=len(pos),
                         model_zero_when_clinician_positive=int((pos.pred == 0).sum()),
                         clinician_zero=int((g.ref == 0).sum()),
                         model_positive_when_clinician_zero=int(((g.ref == 0) & (g.pred > 0)).sum()),
                         under_scored=int((g.pred < g.ref).sum()), exact=int((g.pred == g.ref).sum()),
                         over_scored=int((g.pred > g.ref).sum())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores-dir", help="folder with human.csv and machine-<condition>.csv; written to --long")
    ap.add_argument("--long", required=True, help="long table (read, or written with --scores-dir)")
    ap.add_argument("--out", help="directory for the aggregate tables")
    ap.add_argument("--paired", nargs="+", help="comparison-model *_eval.csv file(s), analysed on the same transcripts")
    ap.add_argument("--weights", default="quadratic", choices=["linear", "quadratic"])
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    ev.B = a.boot

    if a.scores_dir:
        os.makedirs(os.path.dirname(os.path.abspath(a.long)), exist_ok=True)
        scores_to_long(a.scores_dir).to_csv(a.long, index=False)
        print(f"Wrote {a.long}")
    if not a.out:
        return
    df = pd.read_csv(a.long, dtype={"transcript_id": str})
    os.makedirs(a.out, exist_ok=True)
    w = lambda name, x: x.to_csv(os.path.join(a.out, name), index=False, float_format="%.6g")
    conds = [c for c in CONDITIONS if c in set(df.condition)]
    n_scored = df.transcript_id.nunique()
    rated_ids = set(df[df.instrument.isin(ITEM_NAMES)].dropna(subset=["ref"]).transcript_id)
    df = df[df.transcript_id.isin(rated_ids)]          # sample: at least one clinician rating
    main_df = df[df.instrument.isin(ITEM_NAMES)]
    comp = complete(main_df)
    full, comp_full = main_df[main_df.condition == "full"], comp[comp.condition == "full"]

    # coverage: who was rated on what
    rated = full.dropna(subset=["ref"]).groupby("instrument").transcript_id.unique().map(set)
    done = comp_full.groupby("instrument").transcript_id.unique().map(set)
    cov = [dict(group="Transcripts scored by the model", n=n_scored),
           dict(group="Transcripts with no clinician rating (excluded)", n=n_scored - len(rated_ids)),
           dict(group="Analysed: any clinician rating (HAM-D, HAM-A or MADRS)", n=len(rated_ids))]
    for i in ITEM_NAMES:
        cov.append(dict(group=f"{i}: any item rated", n=len(rated[i])))
        cov.append(dict(group=f"{i}: all items rated (scale-level analysis)", n=len(done[i])))
    for x, y in (("HAM-D", "MADRS"), ("HAM-D", "HAM-A"), ("MADRS", "HAM-A")):
        cov.append(dict(group=f"{x} and {y}: all items rated", n=len(done[x] & done[y])))
    cov.append(dict(group="HAM-D, HAM-A and MADRS: all items rated", n=len(set.intersection(*done))))
    cov.append(dict(group="PHQ-9: all items rated",
                    n=complete(df[(df.instrument == "PHQ-9") & (df.condition == "full")]).transcript_id.nunique()))
    w("supp_table2_coverage.csv", pd.DataFrame(cov))

    rated_items = main_df.dropna(subset=["ref"]).assign(ref=lambda x: x.ref.astype(int))
    rows = []
    for c in conds:
        for i in ITEM_NAMES:
            sel = lambda x: x[(x.instrument == i) & (x.condition == c)]
            rows.append(dict(condition=c, **scale_row(sel(comp), i, a.weights, sel(rated_items))))
    t2 = pd.DataFrame(rows)
    drop = ["ref_mean", "ref_sd", "ref_min", "ref_max", "pred_mean", "pred_sd"]
    w("table2_scale_level.csv", t2.drop(columns=drop))
    w("reference_summary.csv", t2[["condition", "instrument", "n"] + drop])
    by_cond = pd.concat([item_rows(main_df[main_df.condition == c], a.weights).assign(condition=c) for c in conds])
    w("supp_table1_item_kappa.csv", by_cond[by_cond.condition == "full"].drop(columns="condition"))
    w("item_kappa_by_condition.csv", by_cond)
    w("suicide_items.csv", suicide_items(full))
    if len(conds) > 1:
        w("context_differences.csv", context_differences(comp, rated_items, a.weights))
        w("context_score_shift.csv", score_shift(main_df))

    if a.paired:
        e = pd.read_csv(a.paired[0], dtype={"transcript_id": str})
        keys = set(map(tuple, e[["transcript_id", "instrument"]].drop_duplicates().values))
        sub = comp[[k in keys for k in map(tuple, comp[["transcript_id", "instrument"]].values)]]
        missing = keys - set(map(tuple, sub[["transcript_id", "instrument"]].values))
        missing = {k for k in missing if k[1] in ITEM_NAMES}
        if missing:
            print(f"Not in the study-model table (dropped from the paired analysis): {sorted(missing)}")
        w("supp_table3_paired_subset.csv",
          pd.DataFrame([dict(condition=c, **scale_row(sub[(sub.instrument == i) & (sub.condition == c)], i, a.weights))
                        for c in conds for i in ITEM_NAMES]).drop(columns=drop))
        w("supp_table3_paired_differences.csv", paired_differences(sub, a.paired))

    p9 = complete(df[df.instrument == "PHQ-9"])
    if len(p9):
        w("phq9_single_case.csv", pd.DataFrame([dict(
            condition=c, n_transcripts=g.transcript_id.nunique(), clinician_total=g.ref.sum(), model_total=g.pred.sum(),
            items_exact=int((g.ref == g.pred).sum()), items=len(g),
            item9_clinician=int(g[g.item == 9].ref.iloc[0]), item9_model=int(g[g.item == 9].pred.iloc[0]))
            for c, g in p9.groupby("condition", sort=False)]))
    print(f"Wrote tables to {a.out}/ (kappa weights: {a.weights}, bootstrap: {a.boot})")


if __name__ == "__main__":
    main()
