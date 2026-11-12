"""Side-by-side comparison of every transcript of one recording, with a vote on each word.

Every source (the original transcript, each model and the gold transcript) is split into words and lined up in columns. A column is one
place in the speech and holds what each source has there (a word or nothing). In each column the sources vote with a weight, and the share
of the total weight that agrees with a word is its agreement score (0 to 1):

    green   at least ``green`` (default 0.85): nearly all sources agree
    amber   at least ``amber`` (default 0.55): some disagreement
    red     below that: the sources disagree

Sources with weight 0 (by default the gold transcript) do not vote. A source with no word in a column votes for no word, so a word heard
by only one model is not trusted.
"""
import statistics

from .align import align_many, units

DISPLAY_PREF = ["gold", "original", "whisper-large-v3", "qwen3-asr-1.7b", "whisper-large-v3-turbo", "qwen3-asr-0.6b", "granite-speech-4.1-2b", "parakeet-v3"]

DEFAULT_THRESHOLDS = {"green": 0.85, "amber": 0.55}


def build_alignment(sources, ignore_fillers=True):
    """sources: list of dicts {key, label, role, tokens: [raw tokens], times: [(start, end, approx) or None per token],
    conf: [p or None per token]}. The first source in the list starts the alignment, so put the strongest one first.

    Returns {"keys": [...], "columns": [...], "tokens": {key: [[raw, [columns], p], ...]}} where each column is
    {"c": [normalised word or None per source], "i": [raw token index or -1 per source], "s": start, "e": end}.
    """
    keys = [s["key"] for s in sources]
    seqs, owners = {}, {}
    for s in sources:
        seqs[s["key"]], owners[s["key"]] = units(s["tokens"], ignore_fillers)
    cols = align_many(seqs, keys)
    columns = []
    tok_cols = {k: [[] for _ in next(s for s in sources if s["key"] == k)["tokens"]] for k in keys}
    for ci, col in enumerate(cols):
        cells, idxs, spans, approx_spans = [], [], [], []
        for s in sources:
            k = s["key"]
            u = col.get(k)
            if u is None:
                cells.append(None); idxs.append(-1)
                continue
            cells.append(seqs[k][u])
            t = owners[k][u]
            idxs.append(t)
            tok_cols[k][t].append(ci)
            tm = (s.get("times") or [None] * (t + 1))[t] if s.get("times") else None
            if tm and tm[0] is not None:
                (approx_spans if (len(tm) > 2 and tm[2]) else spans).append((tm[0], tm[1]))
        use = spans or approx_spans
        columns.append({"c": cells, "i": idxs,
                        "s": statistics.median(x[0] for x in use) if use else None,
                        "e": statistics.median(x[1] for x in use) if use else None})
    _fill_times(columns)
    tokens = {}
    for s in sources:
        k = s["key"]
        conf = s.get("conf") or [None] * len(s["tokens"])
        tokens[k] = [[raw, tok_cols[k][i], conf[i]] for i, raw in enumerate(s["tokens"])]
    return {"keys": keys, "columns": columns, "tokens": tokens}


def _fill_times(columns):
    """Columns with no time get one by interpolating between neighbours that have one."""
    known = [i for i, c in enumerate(columns) if c["s"] is not None]
    if not known:
        for i, c in enumerate(columns):
            c["s"], c["e"] = float(i) * 0.4, float(i) * 0.4 + 0.3
        return
    for i, c in enumerate(columns):
        if c["s"] is not None:
            continue
        lo = max((k for k in known if k < i), default=None)
        hi = min((k for k in known if k > i), default=None)
        if lo is None:
            c["s"], c["e"] = columns[hi]["s"], columns[hi]["e"]
        elif hi is None:
            c["s"], c["e"] = columns[lo]["e"], columns[lo]["e"] + 0.3
        else:
            f = (i - lo) / float(hi - lo)
            c["s"] = columns[lo]["e"] + f * (columns[hi]["s"] - columns[lo]["e"])
            c["e"] = c["s"] + min(0.3, max(0.1, (columns[hi]["s"] - columns[lo]["e"]) / (hi - lo)))
    for i, c in enumerate(columns):
        c["s"] = float(c["s"])
        if i and c["s"] < columns[i - 1]["s"]:
            c["s"] = columns[i - 1]["s"]
        c["e"] = max(float(c["e"]), c["s"] + 0.06)
        c["s"], c["e"] = round(c["s"], 2), round(c["e"], 2)


def default_weights(keys, roles):
    """Every model and the original transcript count as 1; the gold transcript does not vote."""
    return {k: (0.0 if roles[k] == "gold" else 1.0) for k in keys}


def colour(score, thr):
    return "green" if score >= thr["green"] else ("amber" if score >= thr["amber"] else "red")


def vote(columns, keys, weights, thr=None):
    """Vote in every column. Returns a list (one per column) of
    {"word": winning normalised word or None, "score": agreement of the winner, "colour": ..., "votes": [...],
     "own": {key: agreement of that source's own word}}.
    """
    thr = dict(DEFAULT_THRESHOLDS, **(thr or {}))
    total = sum(max(0.0, weights.get(k, 0.0)) for k in keys)
    out = []
    for col in columns:
        groups = {}
        for ki, k in enumerate(keys):
            w = max(0.0, weights.get(k, 0.0))
            word = col["c"][ki]
            g = groups.setdefault(word, {"word": word, "keys": [], "weight": 0.0})
            g["keys"].append(k)
            g["weight"] += w
        ranked = sorted(groups.values(), key=lambda g: (-g["weight"], g["word"] is None, min(keys.index(x) for x in g["keys"])))
        best = ranked[0]
        share = (lambda g: g["weight"] / total) if total > 0 else (lambda g: 0.0)
        own = {k: round(share(g), 3) for g in groups.values() for k in g["keys"]}
        out.append({"word": best["word"], "score": round(share(best), 3), "colour": colour(share(best), thr),
                    "votes": [{"word": g["word"], "keys": g["keys"], "share": round(share(g), 3)} for g in ranked],
                    "own": own})
    return out


def compose_tokens(alignment, voted, picks=None, pref=None):
    """The consensus transcript as a list of (raw token, column). ``picks`` maps a column number to a chosen word ("" = no word).
    For every column the raw token (with capital letters and punctuation) comes from the best-ranked source that agrees with the chosen word.
    """
    keys = alignment["keys"]
    pref = pref or DISPLAY_PREF
    order = sorted(range(len(keys)), key=lambda i: pref.index(keys[i]) if keys[i] in pref else 99)
    picks = {int(k): v for k, v in (picks or {}).items()}
    out = []
    for ci, (col, v) in enumerate(zip(alignment["columns"], voted)):
        want = picks[ci] if ci in picks else v["word"]
        if want in (None, ""):
            continue
        shown = None
        for ki in order:
            if col["c"][ki] == want and col["i"][ki] >= 0:
                tok = alignment["tokens"][keys[ki]][col["i"][ki]]
                if tok[1] and tok[1][0] == ci:
                    shown = tok[0]
                    break
                if tok[1]:
                    shown = ""
                    break
        text = want if shown is None else shown
        if text != "":
            out.append((text, ci))
    return out
