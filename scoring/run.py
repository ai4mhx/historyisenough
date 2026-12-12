"""Zero-shot item-level scoring with vLLM (greedy decoding; JSON parsed from the output).

    CUDA_VISIBLE_DEVICES=0 python scoring/run.py --corpus AIIMS --model /path/to/study-model --tag study --max-len 8192
    CUDA_VISIBLE_DEVICES=0 python scoring/run.py --corpus AIIMS --model llama3b

--model is a key of MODELS, a Hugging Face ID or a local checkpoint directory. --max-len is the context
window in tokens. A transcript that does not fit in the window together with the prompt and the room kept
for the answer is scored in parts and the parts are combined (chunking.py); a transcript that fits is
scored whole.

Writes <results>/<tag>_<corpus>_raw.jsonl (one row per prompt, that is per part) and
<results>/<tag>_<corpus>_preds.csv, the long table read by analysis/evaluate.py and scoring/make_scores.py.
"""
import argparse
import json
import os

import pandas as pd

from chunking import combine, split
from instruments import build_prompt, items
from parsing import parse
from paths import DATA, INPUTS, RESULTS

MODELS = {
    # Study model: LLaMA 3.2-3B, domain-adapted for psychiatric history taking. It is not released yet, so
    # its entry stays commented out; until then pass the checkpoint directory with --model.
    # "study": "ai4mhx/STUDY-MODEL-NAME",
    "llama3b": "meta-llama/Llama-3.2-3B-Instruct",
    "llama8b": "meta-llama/Llama-3.1-8B-Instruct",
    "llama70b": "hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4",
}
INSTR = {"AIIMS": ["PHQ-9", "HAM-D", "HAM-A", "MADRS"], "E-DAIC": ["PHQ-8"]}
MARGIN = 16  # tokens kept free in the window


def answer_budget(instr):
    """Tokens kept for the answer: about 160 per item."""
    return 160 * len(items(instr)) + 200


def engine_kwargs(model, quant, max_len, tp=1):
    """vLLM settings; Qwen3 needs YaRN beyond its native 32k window."""
    kw = dict(max_model_len=max_len, gpu_memory_utilization=0.92, seed=0, tensor_parallel_size=tp)
    if tp > 1:  # GPU P2P can hang on PCIe-only servers: keep all-reduce on NCCL with P2P off
        kw["disable_custom_all_reduce"] = True
    if quant:
        kw["quantization"] = quant
    if "Qwen3" in model and max_len > 32768:
        kw["hf_overrides"] = {"rope_scaling": {"rope_type": "yarn", "factor": max_len / 32768,
                                               "original_max_position_embeddings": 32768}}
    return kw


def plan(inputs, instruments, chat_len, n_tokens, max_len, overlap):
    """The prompts to run: one per (transcript, condition, instrument, part).

    chat_len  token count of a prompt once the chat template is applied
    n_tokens  token count of a piece of transcript text
    """
    jobs = []
    for r in inputs:
        for instr in instruments:
            # room for the transcript = window - prompt without transcript - answer - margin
            fixed = chat_len(build_prompt(instr, "", part=(99, 99)))
            room = max_len - fixed - answer_budget(instr) - MARGIN
            parts = split(r["text"], n_tokens, room, overlap)
            for k, text in enumerate(parts, 1):
                meta = {x: v for x, v in r.items() if x != "text"}
                jobs.append(dict(meta, instrument=instr, part=k, n_parts=len(parts),
                                 prompt=build_prompt(instr, text, part=(k, len(parts)))))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, choices=list(INSTR))
    ap.add_argument("--model", default="llama3b", help="key of MODELS, Hugging Face ID or checkpoint directory")
    ap.add_argument("--tag", help="name of the output files (default: the --model key)")
    ap.add_argument("--inputs", default=INPUTS, help="prepared inputs (prepare.py, then a masking script)")
    ap.add_argument("--max-len", type=int, default=65536, help="context window, tokens")
    ap.add_argument("--overlap", type=int, default=2, help="utterances shared by consecutive parts")
    ap.add_argument("--conditions", default="full,masked,partial")
    ap.add_argument("--quant", help="vLLM quantization method, e.g. fp8")
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel GPUs")
    ap.add_argument("--limit", type=int, help="first N inputs only (smoke test)")
    ap.add_argument("--reparse", action="store_true", help="rebuild preds.csv from an existing raw.jsonl")
    a = ap.parse_args()
    model = MODELS.get(a.model, a.model)
    tag = a.tag or (a.model if a.model in MODELS else "study")
    base = os.path.join(RESULTS, f"{tag}_{a.corpus}")
    if a.reparse:
        return collect(base, a.corpus, tag)

    inputs = [json.loads(l) for l in open(a.inputs)]
    inputs = [r for r in inputs if r["corpus"] == a.corpus and r["condition"] in a.conditions.split(",")]
    inputs = inputs[: a.limit] if a.limit else inputs

    from vllm import LLM, SamplingParams  # imported here so that planning and parsing run without a GPU
    llm = LLM(model, **engine_kwargs(model, a.quant, a.max_len, a.tp))
    tok = llm.get_tokenizer()
    cache = {}

    def n_tokens(text):
        if text not in cache:
            cache[text] = len(tok(text, add_special_tokens=False).input_ids)
        return cache[text]

    def chat_ids(prompt):
        return tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False)

    jobs = plan(inputs, INSTR[a.corpus], lambda p: len(chat_ids(p)), n_tokens, a.max_len, a.overlap)
    prompts, params = [], []
    for j in jobs:
        ids = chat_ids(j.pop("prompt"))
        budget = answer_budget(j["instrument"])
        j["prompt_tokens"] = len(ids)
        j["truncated"] = len(ids) + budget > a.max_len  # should not happen: parts are cut to fit
        if j["truncated"]:
            keep = a.max_len - budget
            ids = ids[: keep // 2] + ids[-(keep - keep // 2):]
        prompts.append({"prompt_token_ids": ids})
        params.append(SamplingParams(temperature=0, max_tokens=budget))
    outs = llm.generate(prompts, params)

    os.makedirs(RESULTS, exist_ok=True)
    with open(base + "_raw.jsonl", "w") as f:
        for j, o in zip(jobs, outs):
            f.write(json.dumps(dict(j, output=o.outputs[0].text), ensure_ascii=False) + "\n")
    collect(base, a.corpus, tag)


def collect(base, corpus, tag, refs=None):
    """Parse <base>_raw.jsonl, combine the parts of each transcript and write <base>_preds.csv.
    Can be rerun without the model."""
    raw = [json.loads(l) for l in open(base + "_raw.jsonl")]
    groups = {}
    for j in raw:
        groups.setdefault((j["transcript_id"], j["condition"], j["instrument"]), []).append(j)
    rows, ok = [], 0
    for (tid, cond, instr), js in groups.items():
        js.sort(key=lambda j: j.get("part", 1))
        its = items(instr)
        pred = combine([parse(j["output"]) for j in js], len(its))
        if pred is None:
            continue
        ok += 1
        for k, it in enumerate(pred, 1):
            rows.append(dict(corpus=corpus, transcript_id=tid, instrument=instr, item=k, condition=cond,
                             split=js[0].get("split"), pred=min(max(it["score"], 0), its[k - 1][2]),
                             tag=it["evidence_tag"], confidence=min(max(it["confidence"], 0.0), 1.0),
                             rationale=it["rationale"], n_parts=len(js), part=it["part"],
                             truncated=any(j.get("truncated") for j in js), model=tag))
    p = pd.DataFrame(rows)
    refs = refs or os.path.join(DATA, "refs.csv")
    if os.path.exists(refs) and len(p):
        r = pd.read_csv(refs, dtype={"transcript_id": str})
        p = p.merge(r, on=["corpus", "transcript_id", "instrument", "item"], how="left")
    p.to_csv(base + "_preds.csv", index=False)
    multi = sum(len(js) > 1 for js in groups.values())
    print(f"prompts {len(raw)}; transcript-instrument pairs {len(groups)}, parsed {ok}, scored in parts {multi}")
    return p


if __name__ == "__main__":
    main()
