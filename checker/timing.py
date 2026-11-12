"""Alignment of word times with the sound.

Speech models estimate word times and are sometimes wrong in the same way: a word after a pause starts early (inside the silence), and
some words stretch across the pause that follows. This corrects both using the recording itself: a word start is moved later and a word
end earlier, only across stretches that are clearly silent. Words that are not next to a pause are unchanged.
"""
import numpy as np

from .audio import SR

HOP = 0.01


def frame_db(audio, sr=SR):
    """Loudness in dB of every 10 ms of the recording."""
    h = int(sr * HOP)
    n = len(audio) // h
    if n == 0:
        return np.full(1, -100.0)
    x = audio[: n * h].reshape(n, h).astype(np.float64)
    return 10.0 * np.log10(np.mean(x * x, axis=1) + 1e-10)


def refine_times(words, db, max_move=2.5):
    """``words`` is a list of dicts with 'start' and 'end' (seconds, real times). Returns a list of (start, end) pairs,
    one per word, never shorter than 60 ms and never out of order. ``db`` comes from frame_db."""
    n = len(db)
    if n < 10 or not words:
        return [(w["start"], w["end"]) for w in words]
    floor = float(np.percentile(db, 10))
    quiet = floor + 10.0
    out, prev_end = [], 0.0
    for w in words:
        s, e = float(w["start"]), float(w["end"])
        a, b = max(0, int(s / HOP)), min(n, max(int(e / HOP), int(s / HOP) + 1))
        i = a
        while i < b - 6 and db[i] < quiet and (i - a) * HOP < max_move:
            i += 1
        new_s = max(s, i * HOP) if i > a else s
        j = b
        while j > i + 6 and db[j - 1] < quiet and (b - j) * HOP < max_move:
            j -= 1
        new_e = min(e, j * HOP + 0.04) if j < b else e
        new_s = max(new_s, prev_end - 0.02) if new_s < prev_end - 0.02 and prev_end < new_e else new_s
        new_e = max(new_e, new_s + 0.06)
        out.append((round(new_s, 3), round(new_e, 3)))
        prev_end = new_e
    return out
