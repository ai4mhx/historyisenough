#!/usr/bin/env bash
# General-purpose comparison models (Table 3). They use their own inputs file, with the masked condition
# produced by scoring/mask_llm.py.
#   GPUS=0   ./scripts/run_comparison.sh prepare     # inputs, references, transcripts_txt/
#   GPUS=0   ./scripts/run_comparison.sh mask        # masked condition (Qwen3-32B-AWQ)
#   GPUS=0   ./scripts/run_comparison.sh llama3b
#   GPUS=1   ./scripts/run_comparison.sh llama8b
#   GPUS=2,3 ./scripts/run_comparison.sh llama70b    # 4-bit AWQ, tensor-parallel over two 48 GB GPUs
set -e
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPUS:-0} VLLM_USE_FLASHINFER_SAMPLER=0
DATA=${HP_DATA_DIR:-$PWD/data}
IN=$DATA/inputs_comparison.jsonl
mkdir -p logs
case $1 in
  prepare) python scoring/prepare.py && grep -v '"condition": "masked"' "$DATA/inputs.jsonl" > "$IN"; exit ;;
  mask)    python scoring/mask_llm.py --model Qwen/Qwen3-32B-AWQ --inputs "$IN" > logs/mask_llm.log 2>&1; exit ;;
  llama3b|llama8b) X="" ;;
  llama70b) X="--tp 2"; export NCCL_P2P_DISABLE=1 ;;
  *) echo "usage: $0 prepare|mask|llama3b|llama8b|llama70b"; exit 1 ;;
esac
python scoring/run.py --corpus AIIMS --model $1 --inputs "$IN" $X > logs/$1_aiims.log 2>&1
python scoring/run.py --corpus E-DAIC --model $1 --inputs "$IN" $X --conditions full,partial > logs/$1_edaic.log 2>&1
echo "done: results/$1_AIIMS_preds.csv, results/$1_E-DAIC_preds.csv"
