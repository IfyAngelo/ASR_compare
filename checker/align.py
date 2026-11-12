"""Word-level alignment of transcripts: two at a time (to count errors) and across several sources (to compare every model).

Matching uses normalised words (see textnorm), so harmless differences are not counted as errors.
"""
import difflib

import numpy as np

from .textnorm import FILLERS, finish_sequence, normalise_word


def units(raw_tokens, ignore_fillers=True):
    """Normalised words for a list of raw tokens. Returns (words, owner), where owner[k] is the index of the raw token that word k came from.
    A raw token can give several words (for example "gonna" gives "going" and "to").
    """
    words, owner = [], []
    for i, tok in enumerate(raw_tokens):
        for w in normalise_word(tok):
            if ignore_fillers and w in FILLERS:
                continue
            words.append(w)
            owner.append(i)
    return finish_sequence(words, owner)


def split_tokens(text):
    """A transcript as raw tokens (whitespace separated, punctuation kept for display)."""
    return str(text or "").split()


def align_ops(a, b):
    """Align two word lists with the minimum number of edits (word-level edit distance).

    Returns steps in the form of difflib's get_opcodes(): (tag, i1, i2, j1, j2). The edit distance is the definition of word error rate, so the
    counts are the standard ones. Very long inputs fall back to difflib to limit memory use; difflib anchors on the longest matching block and
    can mis-align repeated phrases.
    """
    import numpy as np
    n, m = len(a), len(b)
    if n == 0 or m == 0 or n * m > 25_000_000:
        return difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    ids = {}
    ai = np.array([ids.setdefault(w, len(ids)) for w in a], dtype=np.int64)
    bi = np.array([ids.setdefault(w, len(ids)) for w in b], dtype=np.int64)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[0, :] = np.arange(m + 1)
    cols = np.arange(m + 1, dtype=np.int32)
    for i in range(1, n + 1):
        prev = D[i - 1]
        v = np.empty(m + 1, dtype=np.int32)
        v[0] = i
        v[1:] = np.minimum(prev[:-1] + (bi != ai[i - 1]), prev[1:] + 1)
        D[i] = np.minimum.accumulate(v - cols) + cols
    i, j, steps = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (0 if ai[i - 1] == bi[j - 1] else 1):
            steps.append(("equal" if ai[i - 1] == bi[j - 1] else "x", i - 1, i, j - 1, j)); i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            steps.append(("x", i - 1, i, j, j)); i -= 1
        else:
            steps.append(("x", i, i, j - 1, j)); j -= 1
    steps.reverse()
    out = []
    for t, i1, i2, j1, j2 in steps:
        if out and (t == "equal") == (out[-1][0] == "equal"):
            p = out[-1]
            out[-1] = (p[0], p[1], i2, p[3], j2)
        else:
            out.append((t, i1, i2, j1, j2))
    res = []
    for t, i1, i2, j1, j2 in out:
        if t == "equal":
            res.append(("equal", i1, i2, j1, j2))
        else:
            res.append(("replace" if (i2 > i1 and j2 > j1) else "delete" if i2 > i1 else "insert", i1, i2, j1, j2))
    return res


def edit_counts(ops):
    """Counts (substitutions, deletions, insertions) from alignment steps. A deletion is a word of the first text that is missing
    from the second; an insertion is an extra word in the second.
    """
    s = d = i = 0
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        na, nb = i2 - i1, j2 - j1
        s += min(na, nb)
        d += max(0, na - nb)
        i += max(0, nb - na)
    return s, d, i


def align_to_columns(colsets, words):
    """Align a list of words to a list of columns (each column is the set of words already in it).

    Returns a list of steps (col, word): both set = the word joins that column, (col, None) = no word for that column,
    (None, word) = the word needs a new column. A word joins a column at no cost if the column already holds that word.
    """
    m, n = len(colsets), len(words)
    if n == 0:
        return [(j, None) for j in range(m)]
    if m == 0:
        return [(None, i) for i in range(n)]
    ids = {}
    wid = [ids.setdefault(w, len(ids)) for w in words]
    match = {}
    for w, k in ids.items():
        match[k] = np.fromiter((w in cs for cs in colsets), dtype=bool, count=m)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[0, :] = np.arange(m + 1)
    cols = np.arange(m + 1, dtype=np.int32)
    for i in range(1, n + 1):
        prev = D[i - 1]
        v = np.empty(m + 1, dtype=np.int32)
        v[0] = i
        v[1:] = np.minimum(prev[:-1] + (~match[wid[i - 1]]), prev[1:] + 1)
        D[i] = np.minimum.accumulate(v - cols) + cols
    i, j, steps = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (0 if match[wid[i - 1]][j - 1] else 1):
            steps.append((j - 1, i - 1)); i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            steps.append((None, i - 1)); i -= 1
        else:
            steps.append((j - 1, None)); j -= 1
    steps.reverse()
    return steps


def align_many(seqs, order):
    """Line up the word lists of several sources.

    ``seqs`` maps a source name to its list of normalised words, ``order`` is the order in which sources are added
    (the first one starts the columns). Returns a list of columns; each column is a dict name -> index of that source's
    word in its own list, or None if the source has no word there.
    """
    names = [n for n in order if n in seqs]
    if not names:
        return []
    first = names[0]
    columns = [{n: (i if n == first else None) for n in names} for i in range(len(seqs[first]))]
    for name in names[1:]:
        colsets = [{seqs[k][idx] for k, idx in col.items() if idx is not None} for col in columns]
        steps = align_to_columns(colsets, seqs[name])
        new = []
        for j, i in steps:
            if j is not None:
                col = columns[j]
                col[name] = i
                new.append(col)
            else:
                col = {n: None for n in names}
                col[name] = i
                new.append(col)
        columns = new
    return columns
