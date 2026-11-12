"""Scores that compare one transcript (the reference) with another.

    WER            (substitutions + deletions + insertions) / words in the reference; lower is better
    deletions      reference words missing from the other transcript (skipped)
    insertions     words of the other transcript that are not in the reference (invented)
    substitutions  reference words that appear as a different word (misheard)
    accuracy       1 - WER (negative when there are many insertions)
    kappa          Cohen's kappa between the two transcripts. Every aligned position is one item labelled with a word or with
                   nothing; 1 is perfect agreement and 0 is the agreement expected by chance.
"""
from collections import Counter

import numpy as np

from .align import align_ops, edit_counts, units, split_tokens


def words_of(text, ignore_fillers=True):
    return units(split_tokens(text), ignore_fillers)[0]


def compare_words(ref, hyp):
    """Counts for two lists of normalised words (ref = reference). Returns a dict."""
    ops = align_ops(ref, hyp)
    s, d, i = edit_counts(ops)
    n = len(ref)
    out = {"n_ref": n, "n_hyp": len(hyp), "S": s, "D": d, "I": i, "errors": s + d + i}
    out["wer"] = (s + d + i) / n if n else (0.0 if not hyp else 1.0)
    out["kappa"] = kappa_from_ops(ref, hyp, ops)
    return out


def kappa_from_ops(ref, hyp, ops):
    """Cohen's kappa over aligned positions. A position where one text has no word is labelled with the empty label."""
    a_lab, b_lab = [], []
    for tag, i1, i2, j1, j2 in ops:
        na, nb = i2 - i1, j2 - j1
        for k in range(max(na, nb)):
            a_lab.append(ref[i1 + k] if k < na else "")
            b_lab.append(hyp[j1 + k] if k < nb else "")
    n = len(a_lab)
    if n == 0:
        return None
    po = sum(1 for x, y in zip(a_lab, b_lab) if x == y) / n
    ca, cb = Counter(a_lab), Counter(b_lab)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in ca)
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def bootstrap_ci(errors, n_ref, reps=1000, seed=0, alpha=0.05):
    """95% confidence interval of the overall WER by resampling whole clips rather than words, so that a long clip with many errors
    does not make the result look more certain than it is.
    """
    errors, n_ref = np.asarray(errors, dtype=float), np.asarray(n_ref, dtype=float)
    k = len(errors)
    if k < 2 or n_ref.sum() == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(reps, k))
    num, den = errors[idx].sum(axis=1), n_ref[idx].sum(axis=1)
    ok = den > 0
    w = num[ok] / den[ok]
    return [float(np.percentile(w, 100 * alpha / 2)), float(np.percentile(w, 100 * (1 - alpha / 2)))]


def aggregate(rows):
    """Combine per-clip results (dicts from compare_words) into one table row."""
    if not rows:
        return None
    n = sum(r["n_ref"] for r in rows)
    S, D, I = (sum(r[k] for r in rows) for k in ("S", "D", "I"))
    kap = [r["kappa"] for r in rows if r.get("kappa") is not None]
    return {"clips": len(rows), "ref_words": n, "S": S, "D": D, "I": I,
            "wer": (S + D + I) / n if n else None,
            "sub_pct": S / n if n else None, "del_pct": D / n if n else None, "ins_pct": I / n if n else None,
            "mean_clip_wer": float(np.mean([r["wer"] for r in rows])),
            "kappa": float(np.mean(kap)) if kap else None,
            "ci": bootstrap_ci([r["errors"] for r in rows], [r["n_ref"] for r in rows])}
