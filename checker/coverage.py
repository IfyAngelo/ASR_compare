"""Detects an original (silver) transcript whose length differs from what was said, and compares only the stretch it covers.

A word error rate divides the errors by the reference length. When the original is cut short, the words said beyond it count as
insertions and the rate can exceed 100%, which says nothing about the models.

    length_flag        "short" when the original has less than SHORT of the words said, "long" when it has more than LONG
    best_window        the stretch of one transcript that best matches the other (an edit distance in which the longer text
                       may start and stop anywhere)
    covered_compare    the error rate on the stretch the original covers, which cannot exceed 100%
"""
import statistics

import numpy as np

SHORT = 0.6
LONG = 1.6


def length_flag(n_original, n_reference):
    """None when the original has about the right length, "short" or "long" otherwise. ``n_reference`` is the number of words said
    (the gold transcript, or the median of the models when there is no gold).
    """
    if not n_reference or n_original is None:
        return None
    ratio = n_original / n_reference
    if ratio < SHORT:
        return "short"
    if ratio > LONG:
        return "long"
    return None


def reference_length(gold_words, model_words):
    """(words that were said, where that number comes from): the gold transcript if there is one, otherwise the median of the models."""
    if gold_words:
        return len(gold_words), "gold"
    lengths = [len(w) for w in model_words if w]
    if lengths:
        return int(statistics.median(lengths)), "models"
    return None, None


def best_window(pattern, text):
    """The stretch ``text[start:end]`` with the smallest edit distance to ``pattern``, as (cost, start, end).
    The pattern is matched whole; the text may start and stop anywhere, so words outside the stretch cost nothing."""
    m, n = len(pattern), len(text)
    if m == 0:
        return 0, 0, 0
    if n == 0:
        return m, 0, 0
    index = np.arange(n + 1)
    table = np.empty((m + 1, n + 1), dtype=np.int32)
    table[0] = 0
    vocabulary = {}
    text_ids = np.array([vocabulary.setdefault(w, len(vocabulary)) for w in text], dtype=np.int64)
    pattern_ids = [vocabulary.get(w, -1) for w in pattern]
    for i in range(1, m + 1):
        previous = table[i - 1]
        row = np.empty(n + 1, dtype=np.int32)
        row[0] = i
        differs = (text_ids != pattern_ids[i - 1]).astype(np.int32)
        row[1:] = np.minimum(previous[:-1] + differs, previous[1:] + 1)
        table[i] = np.minimum.accumulate(row - index) + index
    last = table[m]
    end = int(np.argmin(last))
    cost = int(last[end])
    i, j = m, end
    while i > 0:
        here = table[i, j]
        if j > 0 and here == table[i - 1, j - 1] + (0 if pattern[i - 1] == text[j - 1] else 1):
            i, j = i - 1, j - 1
        elif here == table[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return cost, j, end


def covered_compare(original, model, kind):
    """How different the model is from the original on the stretch the original covers. Returns a dict with ``diff`` (between 0 and 1),
    the number of words in the stretch and where it starts, or None when there is nothing to compare."""
    if not original or not model:
        return None
    if kind == "long":
        cost, start, end = best_window(model, original)
        words = end - start
        denominator = max(1, words)
        where = "original"
    else:
        cost, start, end = best_window(original, model)
        words = len(original)
        denominator = max(1, len(original))
        where = "model"
    return {"diff": min(1.0, cost / denominator), "errors": cost, "words": words, "start": start, "end": end, "in": where}
