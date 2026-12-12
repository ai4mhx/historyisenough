"""Masked-context condition for the study model: a rule specified by a psychiatrist, applied by this script.

The rule
--------
Remove from each history the passages that directly address three to five of the most clinically
significant items of the scales, and leave the rest of the interview as it is.

How the script applies it
-------------------------
1. Item domains, in the order of clinical priority given by the psychiatrist (PRIORITY below): suicidal
   thoughts, depressed mood, loss of interest, anxious mood and tension, sleep, guilt and worthlessness,
   somatic anxiety, appetite and weight, energy, concentration. Each domain names the scale items it covers.
2. A passage is one patient reply: the consecutive PATIENT utterances between two clinician turns. It
   addresses a domain when the reply contains a cue term of the domain, or when the clinician's question
   just before it does (a short "yes, every night" answers the question that was asked). Cue terms are
   listed per domain in English, Hindi (Devanagari) and romanised Hindi, as the interviews are code-mixed.
3. For each domain, in priority order, the passage that addresses it most directly is chosen: the one with
   the most cue terms, counting a term in the patient's words twice and a term in the question once; ties go
   to the earlier passage. A passage already taken for a higher-priority domain is not used again.
4. Domains are taken until five are masked (MAX_ITEMS). A transcript in which fewer than three domains
   (MIN_ITEMS) are discussed keeps what was found and is flagged in the log.
5. In a chosen passage the patient's utterances are replaced by "[MASKED]" (at most MAX_UTTS consecutive
   utterances). The clinician's question stays, so the placeholder shows where content is missing.

The script reads the transcript only. It never reads the clinician ratings or any model output.

    python scoring/mask_rule.py                    # adds condition="masked" rows to data/inputs.jsonl
Writes masking.csv: per transcript, the domains masked, the utterances masked and the share of patient
words masked.
"""
import argparse
import json
import os
import re

import pandas as pd

from paths import DATA, INPUTS

MIN_ITEMS, MAX_ITEMS, MAX_UTTS = 3, 5, 6
TOKEN = "[MASKED]"

# (domain, scale items covered, English patterns (whole words), Hindi and romanised-Hindi terms (substrings))
PRIORITY = [
    ("suicidal thoughts", "HAM-D 3; MADRS 10; PHQ-9 9",
     [r"suicid\w*", r"kill(?:ing|ed)? (?:my|him|her|your)self", r"end(?:ing)? (?:my|your|his|her) life",
      r"want(?:ed)? to die", r"better off dead", r"self[- ]harm\w*", r"not worth living", r"hang(?:ed|ing)? (?:my|him|her)self",
      r"overdos\w*"],
     ["आत्महत्या", "खुदकुशी", "ख़ुदकुशी", "सुसाइड", "जान दे", "जान ले", "मर जा", "मरने का", "मरने की", "मरने के", "मरना चाह",
      "जीने का मन नहीं", "जीने की इच्छा", "जीना नहीं", "जिंदगी खत्म", "ज़िंदगी खत्म", "फांसी", "फाँसी", "नस काट",
      "aatmahatya", "atmahatya", "khudkushi", "marne ka", "marne ki", "mar jau", "mar jaun", "jaan de", "jeene ka man nahi"]),
    ("depressed mood", "HAM-D 1; MADRS 1-2; PHQ-9 2; HAM-A 6",
     [r"depress\w*", r"sad(?:ness)?", r"low mood", r"feel(?:ing)? (?:low|down)", r"hopeless\w*", r"cry(?:ing)?", r"cried",
      r"tearful\w*", r"weep\w*", r"unhappy"],
     ["उदास", "दुखी", "दुःख", "दुख होता", "दुख रहता", "रोना", "रोने", "रोती", "रोता", "रो देत", "रो पड़", "मन खराब",
      "मन ख़राब", "मन भारी", "निराश", "डिप्रेशन", "डिप्रेस", "मूड खराब", "मूड लो", "udaas", "udas", "dukhi", "rona aata", "nirash"]),
    ("loss of interest", "HAM-D 7; MADRS 8; PHQ-9 1",
     [r"(?:no|lost|loss of|lack of|less) interest", r"not interested", r"(?:don'?t|do not|can'?t) enjoy", r"no pleasure",
      r"anhedoni\w*", r"hobb(?:y|ies)"],
     ["मन नहीं लग", "मन नही लग", "मन नहीं कर", "मन नही कर", "इंटरेस्ट", "इंट्रेस्ट", "रुचि", "दिलचस्पी", "अच्छा नहीं लग",
      "मजा नहीं", "मज़ा नहीं", "करने का मन नहीं", "man nahi lag", "man nahi kar", "interest nahi", "maza nahi"]),
    ("anxious mood and tension", "HAM-A 1-2; HAM-D 10; MADRS 3",
     [r"anxi\w*", r"worr(?:y|ied|ies|ying)", r"tens(?:e|ion)", r"nervous\w*", r"panic\w*", r"fear(?:s|ful)?", r"restless\w*",
      r"overthink\w*"],
     ["घबराहट", "घबरा", "चिंता", "टेंशन", "टेन्शन", "डर लग", "डर रहता", "डर बना", "बेचैन", "फिक्र", "फ़िक्र", "एंग्जायटी",
      "एंजायटी", "एंग्ज़ायटी", "पैनिक", "ज्यादा सोच", "ज़्यादा सोच", "ghabrahat", "chinta", "dar lag", "bechain", "fikar"]),
    ("sleep", "HAM-D 4-6; MADRS 4; HAM-A 4; PHQ-9 3",
     [r"sleep\w*", r"slept", r"insomnia", r"wak(?:e|ing) up", r"woke up", r"nightmare\w*"],
     ["नींद", "नीद", "सो नहीं", "सो नही", "सो पात", "सोने में", "सोने मे", "जाग", "स्लीप", "neend", "nind "]),
    ("guilt and worthlessness", "HAM-D 2; MADRS 9; PHQ-9 6",
     [r"guilt\w*", r"worthless\w*", r"blame (?:my|your)self", r"failure", r"burden", r"useless"],
     ["गिल्ट", "गलती", "ग़लती", "पछताव", "दोषी", "कसूर", "क़सूर", "बोझ", "बेकार", "नाकाम", "किसी काम का नहीं", "galti",
      "pachtawa", "bojh", "bekaar"]),
    ("somatic anxiety", "HAM-D 11; HAM-A 7-13",
     [r"palpitation\w*", r"heart ?(?:beat|rate)\w*", r"heart (?:is )?racing", r"sweat\w*", r"trembl\w*", r"breathless\w*",
      r"chest (?:pain|tight\w*)", r"dizz\w*", r"headache\w*", r"chok\w*"],
     ["धड़कन", "धडकन", "पसीना", "पसीने", "कांप", "काँप", "सांस फूल", "साँस फूल", "सांस लेने", "साँस लेने", "सीने में", "चक्कर",
      "सिर दर्द", "सिरदर्द", "सर दर्द", "गला सूख", "मुंह सूख", "मुँह सूख", "dhadkan", "paseena", "chakkar"]),
    ("appetite and weight", "HAM-D 12, 16; MADRS 5; PHQ-9 5",
     [r"appetite", r"hung(?:ry|er)", r"eat(?:ing)? (?:less|more|properly)", r"weight (?:loss|gain)", r"(?:lost|gained) weight"],
     ["भूख", "खाना नहीं", "खाने का मन", "खाना कम", "वजन", "वज़न", "bhookh", "bhukh", "wajan", "vajan"]),
    ("energy", "HAM-D 13; MADRS 7; PHQ-9 4",
     [r"tired\w*", r"fatigue\w*", r"(?:no|low|less) energy", r"exhaust\w*", r"weak(?:ness)?", r"letharg\w*"],
     ["थकान", "थका", "थकावट", "कमजोरी", "कमज़ोरी", "एनर्जी", "ताकत नहीं", "सुस्ती", "thakan", "kamzori", "kamjori"]),
    ("concentration", "MADRS 6; PHQ-9 7; HAM-A 5",
     [r"concentrat\w*", r"focus\w*", r"attention", r"forget\w*", r"memory"],
     ["ध्यान नहीं", "ध्यान नही", "ध्यान लगा", "फोकस", "कंसंट्रेट", "कंसंट्रेशन", "कॉन्सन्ट्रेशन", "भूल जात", "याद नहीं",
      "याददाश्त", "dhyan nahi", "bhool jat"]),
]
CUES = [(name, covers, re.compile(r"\b(?:" + "|".join(en) + r")\b", re.I), [h.lower() for h in hi])
        for name, covers, en, hi in PRIORITY]


def hits(text, rx, terms):
    """Number of cue terms of a domain in a piece of text."""
    low = text.lower()
    return len(rx.findall(text)) + sum(low.count(t) for t in terms)


def replies(lines):
    """Patient replies: (indices of the consecutive PATIENT lines, text of the clinician turn before them)."""
    out, cur, question, last_q = [], [], "", ""
    for i, l in enumerate(lines):
        if l.startswith("PATIENT:"):
            if not cur:
                question = last_q
            cur.append(i)
        else:
            if cur:
                out.append((cur, question))
                cur = []
                last_q = ""
            last_q = (last_q + " " + l.split(":", 1)[-1]).strip()
    if cur:
        out.append((cur, question))
    return out


def body(line):
    return line.split(":", 1)[-1].strip()


def mask(text):
    """Apply the rule to one transcript (one utterance per line, 'CLINICIAN: ...' / 'PATIENT: ...').

    Returns (masked text, log) where log lists the domains masked and the lines replaced.
    """
    lines = text.split("\n")
    reps = replies(lines)
    used, chosen = set(), []
    for name, covers, rx, terms in CUES:
        if len(chosen) == MAX_ITEMS:
            break
        best = None
        for k, (idx, question) in enumerate(reps):
            if k in used:
                continue
            in_reply = sum(hits(body(lines[i]), rx, terms) for i in idx)
            score = 2 * in_reply + hits(question, rx, terms)
            if score and (best is None or score > best[0]):
                best = (score, k)
        if best is None:
            continue
        k = best[1]
        used.add(k)
        idx = reps[k][0]
        if len(idx) > MAX_UTTS:  # keep the MAX_UTTS consecutive utterances that carry the most cue terms
            w = [hits(body(lines[i]), rx, terms) for i in idx]
            s = max(range(len(idx) - MAX_UTTS + 1), key=lambda j: (sum(w[j:j + MAX_UTTS]), -j))
            idx = idx[s:s + MAX_UTTS]
        chosen.append(dict(domain=name, covers=covers, lines=idx))
    out = list(lines)
    for c in chosen:
        for i in c["lines"]:
            out[i] = f"PATIENT: {TOKEN}"
    pat = [i for i, l in enumerate(lines) if l.startswith("PATIENT:")]
    n_words = lambda ix: sum(len(body(lines[i]).split()) for i in ix)
    gone = [i for c in chosen for i in c["lines"]]
    log = dict(n_items=len(chosen), domains="; ".join(c["domain"] for c in chosen), n_utts_masked=len(gone),
               n_patient_utts=len(pat), share_patient_words=round(n_words(gone) / max(n_words(pat), 1), 4),
               below_minimum=len(chosen) < MIN_ITEMS)
    return "\n".join(out), log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=INPUTS)
    ap.add_argument("--corpus", default="AIIMS")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inputs)]
    rows = [r for r in rows if not (r["corpus"] == a.corpus and r["condition"] == "masked")]
    new, logs = [], []
    for r in rows:
        if r["corpus"] == a.corpus and r["condition"] == "full":
            text, log = mask(r["text"])
            new.append(dict(r, condition="masked", text=text))
            logs.append(dict(transcript_id=r["transcript_id"], **log))
    with open(a.inputs, "w") as f:
        for r in rows + new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    m = pd.DataFrame(logs)
    m.to_csv(os.path.join(DATA, "masking.csv"), index=False)
    print(f"masked {len(m)} transcripts; below the minimum of {MIN_ITEMS} items: {int(m.below_minimum.sum())}")
    print(m[["n_items", "n_utts_masked", "share_patient_words"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
