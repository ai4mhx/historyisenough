# A small language model infers depression and anxiety severity from psychiatric history interviews

Code, score tables and result tables for the paper by Adhikary, Chauhan, Sinha Deb and Chakraborty.

A language model reads the transcript of a psychiatric history-taking interview and scores every item of the
HAM-D (17 items), MADRS (10), HAM-A (14) and PHQ-9 (9). The scores are compared with the ratings the clinician
made at the same visit, under three conditions: the full history, a history with a few symptom-bearing passages
masked, and a history cut after the first 40% of the patient's utterances.

## Pipeline

```
recording ──► transcript ──► model inputs ──► item scores ──► score tables ──► agreement tables, figures
 transcribe.py   prepare.py      run.py          make_scores.py     study_model_agreement.py
                 mask_rule.py    chunking.py                        make_figures.py
```

| Step | File | What it does |
|---|---|---|
| 1 | `transcription/transcribe.py` | Whisper large-v3 speech recognition with pyannote speaker diarisation |
| 2 | `scoring/prepare.py` | Labels the speakers (clinician = the speaker who asks the most questions), writes the full and partial contexts and the clinician reference table |
| 3 | `scoring/mask_rule.py` | Masked context for the study model: a rule specified by a psychiatrist, applied automatically (below) |
| 4 | `scoring/instruments.py` | Item definitions, anchors and the four-part prompt for every instrument |
| 5 | `scoring/run.py`, `scoring/chunking.py` | Inference engine (vLLM, greedy decoding, zero-shot). A transcript longer than the context window is scored in parts and the parts are combined (below) |
| 6 | `scoring/parsing.py` | Reads the JSON answer of the model |
| 7 | `scoring/make_scores.py` | Score maker: one row per transcript, one column per item, plus scale totals (`scores/*.csv`) |
| 8 | `analysis/study_model_agreement.py` | Agreement with clinicians: Table 2, Figs 2–4, study-model rows of Table 3, Supplementary Tables 1–7 |
| 9 | `figures/make_figures.py` | Figs 1–4 |

Comparison with general-purpose models (Table 3): `scoring/mask_llm.py` (their masked condition),
`scoring/to_analysis.py`, `analysis/evaluate.py`, `analysis/make_table3.py`, `scripts/run_comparison.sh`,
`scripts/analyse_all.sh`.

## The study model

The study model is a LLaMA 3.2-3B network, domain-adapted for psychiatric history taking and never trained to
score rating scales. It is not released yet. Its entry in `MODELS` (`scoring/run.py`) is commented out; until the
release, pass the checkpoint directory:

```bash
GPUS=0 ./scripts/run_study.sh /path/to/study-model-checkpoint
```

## Long transcripts: scoring in parts

History-taking interviews are long (median about 26,000 tokens here, up to about 74,000). `run.py` takes the
context window in tokens (`--max-len`). For each transcript and instrument it works out how much room is left
for the transcript after the instructions, the item anchors and the space kept for the answer.

* A transcript that fits is scored whole, in one prompt.
* A transcript that does not fit is cut at utterance boundaries into consecutive parts that fit. Consecutive
  parts share two utterances, so a question is not separated from its answer. Each part is scored with the
  same prompt plus one sentence saying that it is part *k* of *n*.
* The parts are then combined item by item (`chunking.combine`): a part that states the symptom (evidence tag
  E) outranks a part that only implies it (I), which outranks a part with no information (A); among the parts
  with the strongest evidence the highest severity is kept. Silence about a symptom in one part of the history
  does not cancel what the patient said in another part.

`<tag>_<corpus>_preds.csv` records, for every item, how many parts the transcript was scored in and which part
supplied the score.

## Masked context: the rule and how it is applied

The rule, specified by a psychiatrist: remove the passages that directly address three to five of the most
clinically significant items of the scales, and leave the rest of the history as it is.

`scoring/mask_rule.py` applies it to every transcript in the same way:

1. Item domains are taken in a fixed order of clinical priority: suicidal thoughts, depressed mood, loss of
   interest, anxious mood and tension, sleep, guilt and worthlessness, somatic anxiety, appetite and weight,
   energy, concentration.
2. A passage is one patient reply (the patient's consecutive utterances between two clinician turns). It
   addresses a domain when the reply, or the clinician's question just before it, contains a cue term of that
   domain. Cue terms are listed in English, Hindi and romanised Hindi.
3. For each domain the passage with the most cue terms is chosen (a term in the patient's words counts twice,
   a term in the question once). A passage is used for one domain only.
4. Domains are taken until five are masked. A transcript in which fewer than three are discussed is flagged.
5. The patient's utterances in a chosen passage (at most six) are replaced by `[MASKED]`; the clinician's
   question stays.

The script reads the transcript only, never the clinician ratings. `data/masking.csv` lists, per transcript,
the domains masked and the share of patient words removed.

## Scores

`scores/` holds the score tables analysed in the paper, one row per transcript (study code `AI001`…`AI050`):

| File | Content |
|---|---|
| `human.csv` | Clinician ratings; a blank cell means the item was not rated |
| `machine-full.csv` | Study-model scores, full history |
| `machine-masked.csv` | Study-model scores, masked history |
| `machine-partial.csv` | Study-model scores, first 40% of patient utterances |

Columns: `HAMD_Q1..17`, `MADRS_Q1..10`, `HAMA_Q1..14`, `PHQ9_Q1..9` and `<SCALE>_Total`. 47 of the 50
transcripts carry a clinician rating; each scale was rated in full for 26 patients (the HAM-D and MADRS in the
same patients).

## Reproducing the tables and figures (no GPU, no transcripts)

```bash
pip install numpy pandas scipy scikit-learn matplotlib
python analysis/study_model_agreement.py --scores-dir scores --long data/study_item_scores.csv --out results/study_model
python figures/make_figures.py
python tests/test_pipeline.py      # checks of chunking, masking and the score maker on synthetic text
```

| Result file | Paper |
|---|---|
| `results/study_model/supp_table2_coverage.csv` | Supplementary Table 1 |
| `results/study_model/table2_scale_level.csv` | Table 2, Fig. 4, Supplementary Table 2 |
| `results/study_model/reference_summary.csv` | Table 1 (clinician totals), Supplementary Table 2 |
| `results/study_model/supp_table1_item_kappa.csv` | Fig. 3, Supplementary Table 3 |
| `results/study_model/context_differences.csv`, `context_score_shift.csv` | Supplementary Table 4 |
| `results/study_model/item_kappa_by_condition.csv` | Supplementary Table 5 |
| `results/study_model/supp_table3_paired_subset.csv` | Study-model rows of Table 3, Supplementary Table 6 |
| `results/study_model/supp_table3_paired_differences.csv` | Supplementary Table 7 |
| `results/study_model/suicide_items.csv`, `phq9_single_case.csv` | Suicide items and the single PHQ-9 case (Results) |
| `results/comparison_models/` | Table 3 and the comparison-model text |

The last three study-model tables compare the study model with the comparison models on the same transcripts and
need the comparison models' per-transcript predictions (`--paired`), which are not in the repository.

## Running the models (GPU)

```bash
pip install -r requirements.txt
export HP_AIIMS_DIR=/secure/primary     # <id>-P_transcript.csv per session (speaker,start_time,transcript) and the rating sheets
export HP_EDAIC_DIR=/secure/EDAIC       # only for the comparison models
GPUS=0 MAX_LEN=8192 ./scripts/run_study.sh /path/to/study-model-checkpoint
GPUS=0 ./scripts/run_comparison.sh prepare && GPUS=0 ./scripts/run_comparison.sh mask
GPUS=0 ./scripts/run_comparison.sh llama3b      # also llama8b, llama70b
./scripts/analyse_all.sh llama3b llama8b llama70b
```

## Data

The interview recordings and transcripts contain identifiable clinical information and are not public. They are
available from the corresponding author on reasonable request and with the permission of the Department of
Psychiatry, AIIMS Delhi, under a data-use agreement limited to non-commercial research. E-DAIC is available from
the USC Institute for Creative Technologies under its own data-use agreement.

## Statistics

Quadratically weighted Cohen's κ per item; Pearson r and Spearman ρ with Fisher-z confidence intervals;
ICC(2,1); mean absolute error against a leave-one-out mean predictor; Bland–Altman limits of agreement; 2,000
transcript-level bootstrap resamples for κ, ICC and error; paired bootstrap for differences between conditions
and between models. Scale totals are analysed only where the clinician rated every item.

## Licence

See `LICENSE`.
