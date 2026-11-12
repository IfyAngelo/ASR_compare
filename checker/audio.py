"""Audio reading, and cutting audio into pieces at pauses.

Some speech models return no text, and raise no error, for long recordings. Every model is therefore given pieces of at most about
28 seconds, cut at the quietest point so that no word is split.
"""
import shutil
import subprocess

import numpy as np

SR = 16000
BLOCK = 0.1


def _decode_with_av(path, sr=SR):
    import av
    container = av.open(str(path))
    try:
        stream = next(s for s in container.streams if s.type == "audio")
        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=sr)
        chunks = []

        def take(frames):
            if frames is None:
                return
            if not isinstance(frames, (list, tuple)):
                frames = [frames]
            for fr in frames:
                chunks.append(fr.to_ndarray().reshape(-1))

        for frame in container.decode(stream):
            take(resampler.resample(frame))
        take(resampler.resample(None))
    finally:
        container.close()
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def load_audio(path, sr=SR):
    """Any audio file to 16 kHz mono float32. Tries PyAV first, then ffmpeg."""
    errors = []
    try:
        return _decode_with_av(path, sr)
    except Exception as e:
        errors.append("PyAV: %s" % e)
    exe = shutil.which("ffmpeg")
    if exe:
        cmd = [exe, "-nostdin", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(sr), "-"]
        try:
            out = subprocess.run(cmd, capture_output=True, check=True).stdout
            return np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32768.0
        except subprocess.CalledProcessError as e:
            errors.append("ffmpeg: %s" % (e.stderr or b"").decode("utf-8", "replace").strip()[:120])
    raise RuntimeError("Could not read the audio file %s (%s)" % (path, "; ".join(errors)))


def block_db(audio, sr=SR):
    """Loudness in dB for every 100 ms block."""
    n = int(sr * BLOCK)
    if len(audio) < n:
        return np.full(1, -100.0)
    k = len(audio) // n
    x = audio[: k * n].reshape(k, n).astype(np.float64)
    return 10.0 * np.log10(np.mean(x * x, axis=1) + 1e-10)


def noise_floor_db(db):
    """The quiet level of a recording (10th percentile of block loudness)."""
    return float(np.percentile(db, 10)) if len(db) else -100.0


def speech_seconds(db, floor, margin=9.0):
    """Seconds of sound that is clearly above the noise floor."""
    return float((np.asarray(db) > floor + margin).sum() * BLOCK)


def chunk_audio(audio, sr=SR, max_s=28.0, min_s=6.0):
    """Cut a recording into pieces of at most ``max_s`` seconds, at the quietest moment of each stretch.

    Returns a list of (start_second, end_second). The pieces cover the whole recording with no gaps.
    """
    total = len(audio) / sr
    if total <= max_s:
        return [(0.0, total)]
    db = block_db(audio, sr)
    smooth = np.convolve(db, np.ones(3) / 3.0, mode="same")
    n = len(db)
    max_b, min_b = int(max_s / BLOCK), int(min_s / BLOCK)
    cuts, s = [], 0
    while n - s > max_b:
        window = smooth[s + min_b: s + max_b]
        cut = s + min_b + int(np.argmin(window)) + 1
        cuts.append(cut)
        s = cut
    edges = [0.0] + [c * BLOCK for c in cuts] + [total]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def split_in_two(audio, start, end, sr=SR):
    """Split one piece at its quietest moment (used to retry a piece that produced no words)."""
    a, b = int(start * sr), int(end * sr)
    db = block_db(audio[a:b], sr)
    if len(db) < 8:
        return [(start, end)]
    lo, hi = int(len(db) * 0.3), int(len(db) * 0.7)
    cut = lo + int(np.argmin(np.convolve(db, np.ones(3) / 3.0, mode="same")[lo:hi])) + 1
    mid = start + cut * BLOCK
    return [(start, mid), (mid, end)]


def _rolling(a, half, fn):
    pad = np.pad(a, (half, half), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1)
    return fn(win, axis=1)


def _phrases(speechish, close=3, longest=60):
    """Group loud-enough blocks into phrases (pauses shorter than 0.3 s do not split one; phrases are cut at 6 s)."""
    n = len(speechish)
    mask = speechish.copy()
    idx = np.flatnonzero(speechish)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= close:
            mask[a:b] = True
    out, i = [], 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        k = i
        while k < j:
            e = min(j, k + longest)
            out.append((k, e))
            k = e
        i = j
    return out


def level_audio(audio, sr=SR, target_db=-26.0, max_gain_db=30.0):
    """Raise the level of soft speech so that every model can hear it.

    Each phrase gets one steady gain (at most ``max_gain_db``, never above the target level), so the voice is not distorted, loud speech is
    unchanged and silences are not amplified.
    """
    db = block_db(audio, sr)
    floor = _rolling(_rolling(db, 2, np.mean), 50, np.min)
    speechish = db > (floor + 9.0)
    want = np.zeros_like(db)
    for i0, i1 in _phrases(speechish):
        lv = np.percentile(db[i0:i1][speechish[i0:i1]], 75)
        want[i0:i1] = float(np.clip(target_db - lv, 0.0, max_gain_db))
    gain = _rolling(want, 2, np.mean) if len(want) else want
    centres = (np.arange(len(db)) + 0.5) * BLOCK * sr
    g = np.interp(np.arange(len(audio)), centres, gain)
    out = audio * (10.0 ** (g / 20.0)).astype(np.float32)
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.95:
        out = np.tanh(out / peak * 1.2) / np.tanh(1.2) * 0.95
    return out.astype(np.float32)
