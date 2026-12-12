#!/usr/bin/env bash
# Study model, end to end: inputs -> masking -> scoring -> score tables -> agreement tables -> figures.
#   GPUS=0 ./scripts/run_study.sh /path/to/study-model-checkpoint
# The study model is not released yet, so the checkpoint directory is passed by hand (see MODELS in scoring/run.py).
# MAX_LEN is the context window in tokens; a transcript that does not fit is scored in parts (scoring/chunking.py).
set -e
CKPT=${1:?path to the study-model checkpoint}
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPUS:-0} VLLM_USE_FLASHINFER_SAMPLER=0
MAX_LEN=${MAX_LEN:-8192}
RES=${HP_RESULTS_DIR:-$PWD/results}
DATA=${HP_DATA_DIR:-$PWD/data}
mkdir -p logs

python scoring/prepare.py                         # full and partial context, speaker roles, clinician references
python scoring/mask_rule.py                       # masked context (rule specified by a psychiatrist)
python scoring/run.py --corpus AIIMS --model "$CKPT" --tag study --max-len "$MAX_LEN" > logs/study_aiims.log 2>&1
python scoring/make_scores.py --preds "$RES/study_AIIMS_preds.csv" --refs "$DATA/refs.csv" --out scores
python analysis/study_model_agreement.py --scores-dir scores --long "$DATA/study_item_scores.csv" --out results/study_model
python figures/make_figures.py --long "$DATA/study_item_scores.csv"
echo "done: scores/, results/study_model/, figures/"
