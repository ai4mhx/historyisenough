"""Scoring a transcript that does not fit in the model's context window.

The transcript is cut at utterance boundaries into consecutive parts that each fit the window, every part is
scored on its own, and the item scores of the parts are combined into one score per item. A transcript that
fits is scored whole (one part), so the two paths give the same result whenever no cut is needed.

Combining rule, per item:
1. A part that states the symptom outranks a part that only implies it, which outranks a part with no
   information: evidence tag E > I > A.
2. Among the parts with the strongest evidence, the highest severity is kept. A symptom described in one
   part of the history is not cancelled by silence about it in another part.
3. Ties go to the higher stated confidence, then to the earlier part.
The confidence, evidence tag and rationale reported for the item are those of the part that supplied the score.
"""

RANK = {"E": 2, "I": 1, "A": 0}


def _fit(line, n_tokens, budget):
    """A single utterance longer than the budget is cut between words; the speaker label is repeated."""
    if n_tokens(line) <= budget:
        return [line]
    role, sep, text = line.partition(": ")
    if not sep:
        role, text = "", line
    head = f"{role}: " if sep else ""
    out, cur = [], []
    for w in text.split():
        if cur and n_tokens(head + " ".join(cur + [w])) > budget:
            out.append(head + " ".join(cur))
            cur = []
        cur.append(w)
    if cur:
        out.append(head + " ".join(cur))
    return out


def split(text, n_tokens, budget, overlap=2):
    """Cut `text` (one utterance per line) into parts of at most `budget` tokens.

    n_tokens  function giving the token count of a string
    overlap   number of utterances repeated at the start of the next part, so that a question and its
              answer are not separated by a cut
    Returns the list of parts, in order. Every utterance appears in at least one part.
    """
    if budget <= 0:
        raise ValueError("no room for the transcript: raise the context window or shorten the prompt")
    lines = [p for l in text.split("\n") for p in _fit(l, n_tokens, budget)]
    cost = [n_tokens(l) + 1 for l in lines]  # + 1 for the line break
    parts, start = [], 0
    while start < len(lines):
        end, used = start, 0
        while end < len(lines) and (used + cost[end] <= budget or end == start):
            used += cost[end]
            end += 1
        parts.append("\n".join(lines[start:end]))
        if end >= len(lines):
            break
        start = max(end - overlap, start + 1)
    return parts


def combine(parts, n_items):
    """One prediction per item from the parsed outputs of the parts.

    parts    list with, for each part, the parsed item predictions (list of dicts with score, evidence_tag,
             confidence, rationale) or None when the output of that part could not be parsed
    Returns a list of n_items dicts (with `part`, the 1-based part that supplied the score), or None when no
    part could be parsed or an item is missing from every parsed part.
    """
    out = []
    for i in range(n_items):
        best = None
        for k, p in enumerate(parts, 1):
            if p is None or i >= len(p):
                continue
            it = p[i]
            key = (RANK.get(it["evidence_tag"], 0), it["score"], it["confidence"], -k)
            if best is None or key > best[0]:
                best = (key, dict(it, part=k))
        if best is None:
            return None
        out.append(best[1])
    return out
