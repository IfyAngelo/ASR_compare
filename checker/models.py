"""The speech models and the code that runs them on one recording.

Every model is run the same way: the recording is cut into pieces of at most about 28 seconds at pauses, each piece is transcribed, and
the words are joined with their times. A result is a list of words, each with start and end times (seconds) and a confidence from 0 to 1
where the model provides one.

A piece with clear speech that returns no text is retried in halves. If it is still empty, or the model produced far too few words, a
warning is stored with the result.
"""
import math
import sys
import time

import numpy as np

from .audio import (BLOCK, SR, block_db, chunk_audio, level_audio, noise_floor_db, speech_seconds, split_in_two)

REGISTRY = {
    "whisper-large-v3": {
        "label": "Whisper large-v3", "short": "Whisper", "backend": "whisper", "repo": "openai/whisper-large-v3",
        "color": "#2563eb", "pip": "faster-whisper", "pip_args": ["faster-whisper"], "download": "about 3.1 GB the first time", "smaller": "whisper-large-v3-turbo",
    },
    "parakeet-v3": {
        "label": "Parakeet TDT 0.6B v3", "short": "Parakeet v3", "backend": "parakeet", "repo": "nvidia/parakeet-tdt-0.6b-v3",
        "onnx": "nemo-parakeet-tdt-0.6b-v3", "color": "#0d9488", "pip": "onnx-asr[cpu,hub]", "pip_args": ["onnx-asr[cpu,hub]"], "download": "about 0.7 GB the first time",
    },
    "qwen3-asr-1.7b": {
        "label": "Qwen3-ASR 1.7B", "short": "Qwen3-ASR", "backend": "qwen", "repo": "Qwen/Qwen3-ASR-1.7B",
        "color": "#d97706", "pip": "qwen-asr", "pip_args": ["qwen-asr"], "download": "about 4.7 GB for the model, plus PyTorch and other packages", "smaller": "qwen3-asr-0.6b",
    },
    "whisper-large-v3-turbo": {
        "label": "Whisper large-v3-turbo", "short": "Whisper turbo", "backend": "whisper", "repo": "openai/whisper-large-v3-turbo",
        "fw_model": "large-v3-turbo", "color": "#60a5fa", "pip": "faster-whisper", "pip_args": ["faster-whisper"],
        "download": "about 1.6 GB the first time", "optional": True,
    },
    "qwen3-asr-0.6b": {
        "label": "Qwen3-ASR 0.6B", "short": "Qwen3-ASR 0.6B", "backend": "qwen", "repo": "Qwen/Qwen3-ASR-0.6B",
        "color": "#f59e0b", "pip": "qwen-asr", "pip_args": ["qwen-asr"],
        "download": "about 1.9 GB for the model, plus PyTorch and other packages", "optional": True,
    },
    "granite-speech-4.1-2b": {
        "label": "Granite Speech 4.1 2B", "short": "Granite", "backend": "granite", "repo": "ibm-granite/granite-speech-4.1-2b",
        "color": "#db2777", "pip": "transformers torch torchaudio accelerate", "pip_args": ["transformers", "torch", "torchaudio", "accelerate"], "optional": True, "download": "about 4.8 GB for the model, plus PyTorch and other packages",
    },
}

ABSOLUTE_SPEECH_DB = -40.0
SPARSE_WPS = 1.0

DEFAULT_SETTINGS = {
    "language": "English",
    "whisper_model": "large-v3",
    "whisper_beam": 5,
    "parakeet_quantization": "int8",
    "qwen_batch": 8,
    "qwen_dtype": "auto",
    "qwen_timestamps": False,
    "max_piece_s": 28.0,
    "level_audio": True,
    "parakeet_tail_pad_s": 0.0, "whisper_tail_pad_s": 0.0, "qwen_tail_pad_s": 0.0, "granite_tail_pad_s": 0.0,
    "parakeet_lookahead_s": 0.0, "whisper_lookahead_s": 0.0, "qwen_lookahead_s": 0.0, "granite_lookahead_s": 0.0,
    "parakeet_recover_gaps": False, "whisper_recover_gaps": False, "qwen_recover_gaps": False, "granite_recover_gaps": False,
    "recover_min_s": 2.0,
    "tail_pad_mode": "room",
    "device": "auto",
}


def _has_package(name):
    """True when the package is installed. It is located, not imported, because importing Qwen or Granite loads PyTorch."""
    import importlib.util
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _import_problem(name):
    """None when the package imports, otherwise a short description of the problem (for example a version conflict)."""
    import importlib
    try:
        importlib.import_module(name)
        return None
    except BaseException as e:
        text = str(e).strip().splitlines()
        return ("%s: %s" % (type(e).__name__, text[0] if text else "")).strip()[:300]


def available_backends(deep=False):
    """Backends that can run on this computer, and what to install for the others. The quick form only locates the packages;
    ``deep=True`` imports them, which also finds installed packages that cannot be loaded (for example because of a version conflict).
    """
    import importlib
    importlib.invalidate_caches()
    need = {"whisper": ["faster_whisper"], "parakeet": ["onnx_asr"], "qwen": ["qwen_asr", "torch"], "granite": ["transformers", "torch"]}
    out = {}
    for key, info in REGISTRY.items():
        ok = all(_has_package(mod) for mod in need[info["backend"]])
        entry = {"ok": ok, "install": "" if ok else "pip install -U %s" % " ".join('"%s"' % p for p in info["pip_args"])}
        if ok and deep:
            for mod in need[info["backend"]]:
                problem = _import_problem(mod)
                if problem:
                    entry.update(ok=False, error="%s (%s)" % (problem, mod), install="pip install -U %s" % " ".join('"%s"' % p for p in info["pip_args"]))
                    break
        out[key] = entry
    return out


def gpu_library_hint(message):
    """A plain-language hint when an error is the common Whisper problem of missing NVIDIA CUDA libraries."""
    low = (message or "").lower()
    if "libcublas" in low or "libcudnn" in low or "cudnn" in low or ("cuda" in low and ("not found" in low or "cannot be loaded" in low)):
        return (" | Whisper could not find NVIDIA's CUDA 12 libraries (cuBLAS and cuDNN 9). Fix: pip install nvidia-cublas-cu12 \"nvidia-cudnn-cu12==9.*\" "
                "and make their folders visible BEFORE Python starts (LD_LIBRARY_PATH). The Colab notebook does this in cell 4. "
                "Or set \"device\": \"cpu\" under settings in config.json (much slower).")
    return ""


def cuda_available():
    try:
        import torch
        if torch.cuda.is_available():
            return True
    except Exception:
        pass
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return True
    except Exception:
        pass
    try:
        import onnxruntime
        if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
            return True
    except Exception:
        pass
    return False


def wants_cuda(settings):
    d = settings.get("device", "auto")
    return d == "cuda" or (d == "auto" and cuda_available())


def spread_times(tokens, start, end):
    """Times for the words of a model that gives none, spread over the piece in proportion to word length."""
    if not tokens:
        return []
    weights = [len(t) + 1 for t in tokens]
    total = float(sum(weights))
    out, t = [], start
    for tok, w in zip(tokens, weights):
        d = (end - start) * w / total
        out.append((t, t + d))
        t += d
    return out


def tokens_to_words(tokens, times, logprobs=None, tail=0.2):
    """Join the sub-word tokens of a transducer model (a leading space starts a new word) into words with times.

    ``times`` are the start times of the tokens. A word ends where the next one starts (or ``tail`` seconds after
    its last token). The confidence of a word is the product of the probabilities of its tokens.
    """
    words = []
    for i, tok in enumerate(tokens):
        t = float(times[i]) if i < len(times) else (words[-1]["end"] if words else 0.0)
        lp = float(logprobs[i]) if logprobs is not None and i < len(logprobs) else None
        if not words or tok.startswith(" ") or tok.startswith("\u2581"):
            words.append({"w": tok.lstrip(" \u2581"), "start": t, "end": t + tail, "_lp": [lp] if lp is not None else [], "_last": t})
        else:
            words[-1]["w"] += tok
            if any(ch.isalnum() for ch in tok):
                words[-1]["_last"] = t
            if lp is not None:
                words[-1]["_lp"].append(lp)
    out = []
    for i, w in enumerate(words):
        if not w["w"].strip():
            continue
        nxt = words[i + 1]["start"] if i + 1 < len(words) else None
        end = w["_last"] + tail
        if nxt is not None:
            end = min(end, nxt) if nxt > w["start"] else end
        p = round(math.exp(sum(w["_lp"])), 3) if w["_lp"] else None
        out.append({"w": w["w"], "start": round(w["start"], 3), "end": round(max(end, w["start"] + 0.04), 3), "p": p})
    return out


class Backend:
    key = ""

    def __init__(self, key, settings):
        self.key, self.info, self.s = key, REGISTRY[key], dict(DEFAULT_SETTINGS, **(settings or {}))
        self.tail_pad = float(self.s.get("%s_tail_pad_s" % self.info["backend"], 0.0) or 0.0)
        self.lookahead = float(self.s.get("%s_lookahead_s" % self.info["backend"], 0.0) or 0.0)
        self.recover_gaps = bool(self.s.get("%s_recover_gaps" % self.info["backend"], False))
        self.timed = True

    def load(self):
        raise NotImplementedError

    def transcribe_pieces(self, wavs):
        """wavs: list of float32 arrays at 16 kHz. Returns one list of word dicts per piece, times relative to the piece."""
        raise NotImplementedError

    def close(self):
        self.model = None
        try:
            import gc
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


LANG_CODES = {"english": "en", "french": "fr", "german": "de", "spanish": "es", "italian": "it", "portuguese": "pt", "dutch": "nl"}


def language_code(name):
    """'English' or 'en' to Whisper's language code (None = let the model decide)."""
    n = (name or "").strip().lower()
    return n if len(n) == 2 else LANG_CODES.get(n)


class WhisperBackend(Backend):
    def load(self):
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise RuntimeError("Whisper needs the faster-whisper package. Install it with:  pip install -U faster-whisper")
        cuda = wants_cuda(self.s)
        name = self.s["whisper_model"] if self.key == "whisper-large-v3" else self.info["fw_model"]
        try:
            self.model = WhisperModel(name, device="cuda" if cuda else "cpu", compute_type="float16" if cuda else "int8")
            if cuda:
                segs, _ = self.model.transcribe(np.zeros(SR, dtype=np.float32), beam_size=1, language="en")
                list(segs)
        except Exception as e:
            hint = gpu_library_hint(str(e))
            if hint or cuda:
                raise RuntimeError("Whisper could not use the graphics card: %s%s" % (str(e).strip()[:200], hint))
            raise
        self.device = "cuda" if cuda else "cpu"

    def transcribe_pieces(self, wavs):
        out = []
        for w in wavs:
            segments, _ = self.model.transcribe(
                w, language=language_code(self.s["language"]), beam_size=self.s["whisper_beam"],
                temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], condition_on_previous_text=False, word_timestamps=True,
                compression_ratio_threshold=2.4, log_prob_threshold=-1.0, no_speech_threshold=0.6,
                hallucination_silence_threshold=2.0, vad_filter=False)
            words = []
            for seg in segments:
                for x in (seg.words or []):
                    if x.word.strip():
                        words.append({"w": x.word.strip(), "start": round(float(x.start), 3), "end": round(float(x.end), 3),
                                      "p": round(float(x.probability), 3)})
            out.append(words)
        return out


class ParakeetBackend(Backend):
    def load(self):
        try:
            import onnx_asr
        except ImportError:
            raise RuntimeError("Parakeet needs the onnx-asr package. Install it with:  pip install -U \"onnx-asr[cpu,hub]\"")
        kw = {}
        q = self.s.get("parakeet_quantization")
        if q:
            kw["quantization"] = q
        if wants_cuda(self.s):
            kw["providers"] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.model = onnx_asr.load_model(self.info["onnx"], **kw).with_timestamps()
        self.device = "cuda" if wants_cuda(self.s) else "cpu"

    def transcribe_pieces(self, wavs):
        out = []
        for w in wavs:
            r = self.model.recognize(np.asarray(w, dtype=np.float32), sample_rate=SR)
            out.append(tokens_to_words(list(r.tokens), list(r.timestamps), list(getattr(r, "logprobs", []) or [])))
        return out


class QwenBackend(Backend):
    def load(self):
        try:
            import torch
            from qwen_asr import Qwen3ASRModel
        except ImportError:
            raise RuntimeError("Qwen3-ASR needs the qwen-asr package. Install it with:  pip install -U qwen-asr")
        cuda = wants_cuda(self.s) and torch.cuda.is_available()
        dev = "cuda:0" if cuda else "cpu"
        named = {"bfloat16": getattr(torch, "bfloat16", None), "float16": getattr(torch, "float16", None), "float32": getattr(torch, "float32", None)}.get(str(self.s.get("qwen_dtype", "auto")))
        dtype = named if named is not None else (torch.bfloat16 if cuda else torch.float32)
        kw = dict(dtype=dtype, device_map=dev, max_inference_batch_size=int(self.s["qwen_batch"]), max_new_tokens=512)
        if self.s.get("qwen_timestamps"):
            kw["forced_aligner"] = "Qwen/Qwen3-ForcedAligner-0.6B"
            kw["forced_aligner_kwargs"] = dict(dtype=dtype, device_map=dev)
        self.model = Qwen3ASRModel.from_pretrained(self.info["repo"], **kw)
        self.device = dev
        self.timed = bool(self.s.get("qwen_timestamps"))

    def transcribe_pieces(self, wavs):
        ts = bool(self.s.get("qwen_timestamps"))
        lang = self.s.get("language") or None
        results = self.model.transcribe(audio=[(np.asarray(w, dtype=np.float32), SR) for w in wavs],
                                        language=[lang] * len(wavs) if lang else None, return_time_stamps=ts)
        out = []
        for r in results:
            toks = (r.text or "").split()
            words = [{"w": t, "start": None, "end": None, "p": None} for t in toks]
            if ts and getattr(r, "time_stamps", None) is not None:
                items = list(r.time_stamps)
                if len(items) == len(toks):
                    for wd, it in zip(words, items):
                        wd["start"], wd["end"] = round(float(it.start_time), 3), round(float(it.end_time), 3)
            out.append(words)
        return out


class GraniteBackend(Backend):
    """IBM Granite Speech 4.1 2B, run as its model card describes (transformers, with the prompt for punctuated text)."""

    PROMPT = "<|audio|>transcribe the speech with proper punctuation and capitalization."

    def load(self):
        try:
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        except ImportError:
            raise RuntimeError("Granite Speech needs transformers and PyTorch. Install them with:  pip install -U transformers torch torchaudio accelerate")
        self._torch = torch
        cuda = wants_cuda(self.s) and torch.cuda.is_available()
        self.device = "cuda" if cuda else "cpu"
        self.processor = AutoProcessor.from_pretrained(self.info["repo"])
        self.tokenizer = self.processor.tokenizer
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.info["repo"], device_map=self.device, torch_dtype=torch.bfloat16 if cuda else torch.float32)
        chat = [{"role": "user", "content": self.PROMPT}]
        self.prompt = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        self.timed = False

    def transcribe_pieces(self, wavs):
        torch, out = self._torch, []
        for w in wavs:
            wav = torch.from_numpy(np.asarray(w, dtype=np.float32)).unsqueeze(0)
            inputs = self.processor(self.prompt, wav, device=self.device, return_tensors="pt").to(self.device)
            gen = self.model.generate(**inputs, max_new_tokens=512, do_sample=False, num_beams=1)
            new = gen[0, inputs["input_ids"].shape[-1]:].unsqueeze(0)
            text = self.tokenizer.batch_decode(new, add_special_tokens=False, skip_special_tokens=True)[0]
            out.append([{"w": t, "start": None, "end": None, "p": None} for t in text.split()])
        return out


BACKENDS = {"whisper": WhisperBackend, "parakeet": ParakeetBackend, "qwen": QwenBackend, "granite": GraniteBackend}


def make_backend(key, settings=None):
    if key not in REGISTRY:
        raise KeyError("Unknown model %r. Choose from: %s" % (key, ", ".join(REGISTRY)))
    return BACKENDS[REGISTRY[key]["backend"]](key, settings)


def transcribe_file(backend, audio, progress=None):
    """Run one model on a whole recording (a float32 array at 16 kHz). Returns a result dict ready to save."""
    t0 = time.time()
    s = backend.s
    duration = len(audio) / SR
    if s.get("level_audio", True) and len(audio):
        audio = level_audio(audio)
    db = block_db(audio)
    floor = noise_floor_db(db)
    pieces = chunk_audio(audio, SR, max_s=float(s["max_piece_s"]))
    warnings, words = [], []

    def speech_in(a, b):
        """Seconds of sound in the piece that look like speech: clearly above the recording's quiet level, or loud
        (so that a recording without pauses is not mistaken for silence).
        """
        blocks = db[int(a / BLOCK):max(int(a / BLOCK) + 1, int(b / BLOCK))]
        return max(speech_seconds(blocks, floor, margin=6.0), float((blocks > ABSOLUTE_SPEECH_DB).sum() * BLOCK))

    todo = []
    for a, b in pieces:
        if speech_in(a, b) < 0.3:
            continue
        todo.append((a, b))

    tail_rms = float(min(0.005, max(0.0005, 10 ** (floor / 20.0))))

    total = len(audio) / SR

    def run(spans):
        """Transcribe pieces. Each piece may be extended with the real audio that follows it (look-ahead) and, only where the recording ends,
        with a short faint-noise tail. Words placed inside the added stretch are dropped.
        """
        xs, lens = [], []
        for a, b in spans:
            end = min(total, b + backend.lookahead) if backend.lookahead > 0 else b
            x = audio[int(a * SR):int(end * SR)]
            lens.append(b - a)
            if backend.tail_pad > 0 and end >= total - 1e-6:
                tail = room_tone(audio, db, backend.tail_pad) if s.get("tail_pad_mode", "room") == "room" else None
                if tail is None:
                    rng = np.random.default_rng(int(a * 1000) % (2 ** 31))
                    tail = rng.normal(0, tail_rms, int(backend.tail_pad * SR)).astype(np.float32)
                x = np.concatenate([x, tail])
            xs.append(x)
        outs = backend.transcribe_pieces(xs)
        return [[w for w in ws if w.get("start") is None or w["start"] < n + 0.05] for ws, n in zip(outs, lens)]

    results = {}
    batch = max(1, int(s.get("qwen_batch", 8))) if backend.info["backend"] == "qwen" else 1
    for i in range(0, len(todo), batch):
        group = todo[i:i + batch]
        outs = run(group)
        for span, ws in zip(group, outs):
            results[span] = ws
        if progress:
            progress(min(1.0, (i + len(group)) / max(1, len(todo))))

    for (a, b) in todo:
        ws = results.get((a, b), [])
        if not ws and speech_in(a, b) >= 1.0:
            ws = []
            for (c, d) in split_in_two(audio, a, b):
                sub = run([(c, d)])[0]
                ws += _shift(sub, c, d, backend)
            if not ws:
                warnings.append({"type": "empty", "start": round(a, 2), "end": round(b, 2),
                                 "note": "The model returned no words for %.0f seconds that contain speech." % speech_in(a, b)})
        else:
            ws = _shift(ws, a, b, backend)
        sp = speech_in(a, b)
        if ws and sp >= 4.0 and len(ws) / sp < SPARSE_WPS:
            warnings.append({"type": "sparse", "start": round(a, 2), "end": round(b, 2),
                             "note": "Only %d words for %.0f seconds of speech. Part of this stretch may be missing." % (len(ws), sp)})
        words.extend(ws)

    words.sort(key=lambda w: (w["start"], w["end"]))
    if backend.recover_gaps and backend.timed:
        for rs, re_ in uncovered_speech(db, floor, words, min_s=float(s.get("recover_min_s", 2.0))):
            pe, added, t0_ = min(total, re_ + 0.4), [], max(0.0, rs - 0.4)
            while t0_ < pe - 0.05:
                t1_ = min(pe, t0_ + float(s["max_piece_s"]))
                added += _shift(run([(t0_, t1_)])[0], t0_, t1_, backend)
                t0_ = t1_
            def overlaps(w):
                return any(o["start"] is not None and min(o["end"], w["end"]) - max(o["start"], w["start"]) > 0.5 * max(0.05, w["end"] - w["start"]) for o in words)
            added = [w for w in added if not overlaps(w)]
            if added:
                words.extend(added)
                warnings.append({"type": "recovered", "start": round(rs, 2), "end": round(re_, 2),
                                 "note": "The model had written nothing for %.0f seconds of speech here. That stretch was transcribed again on its own and %d word(s) were added." % (re_ - rs, len(added))})
            elif re_ - rs >= 3.0:
                warnings.append({"type": "uncovered", "start": round(rs, 2), "end": round(re_, 2),
                                 "note": "There is %.0f seconds of sound that looks like speech here, but the model wrote nothing, even when this stretch was transcribed on its own." % (re_ - rs)})
        words.sort(key=lambda w: (w["start"], w["end"]))
    return {"model": backend.key, "label": backend.info["label"], "duration": round(duration, 2), "words": words,
            "text": " ".join(w["w"] for w in words), "pieces": len(pieces), "warnings": warnings,
            "timed": backend.timed, "device": getattr(backend, "device", ""), "seconds": round(time.time() - t0, 1),
            "settings": {k: v for k, v in backend.s.items()}, "created": time.strftime("%Y-%m-%d %H:%M:%S")}


def uncovered_speech(db, floor, words, min_s=2.0, margin_db=10.0, dilate=0.5):
    """Stretches (start, end) in seconds that are clearly louder than the recording's own background for at least ``min_s``, yet are not near
    any word the model wrote. Short breaks (under 0.6 s) do not split a stretch."""
    n = len(db)
    if n == 0:
        return []
    sound = db > floor + margin_db
    covered = np.zeros(n, dtype=bool)
    for w in words:
        if w.get("start") is None or w.get("end") is None:
            continue
        a, b = max(0, int((w["start"] - dilate) / BLOCK)), min(n, int((w["end"] + dilate) / BLOCK) + 1)
        covered[a:b] = True
    gap = sound & ~covered
    out, i = [], 0
    while i < n:
        if not gap[i]:
            i += 1
            continue
        j = i
        while j < n and (gap[j] or (j + 1 < n and gap[j + 1:j + 7].any() and not covered[j])):
            j += 1
        if (j - i) * BLOCK >= min_s:
            out.append((i * BLOCK, j * BLOCK))
        i = j + 1
    return out


def room_tone(audio, db, seconds, sr=SR):
    """A stretch of 'room tone' made from the recording's own quietest half second, mirrored end to end so it has no clicks. It has
    the same background and (for a phone call) the same narrow band as the recording. Returns None if the recording has no quiet part."""
    w = 5
    if len(db) < w + 2:
        return None
    sm = np.convolve(db, np.ones(w) / w, mode="valid")
    i = int(np.argmin(sm))
    if sm[i] > float(np.percentile(db, 90)) - 12.0:
        return None
    seg = audio[int(i * BLOCK * sr):int((i + w) * BLOCK * sr)]
    if len(seg) < sr // 4:
        return None
    need, parts, flip = int(seconds * sr), [], False
    while sum(len(p) for p in parts) < need:
        parts.append(seg[::-1] if flip else seg)
        flip = not flip
    return np.concatenate(parts)[:need].astype(np.float32)


def _shift(words, a, b, backend):
    """Move word times from 'relative to the piece' to 'relative to the recording'. Models without word times get
    times spread over the piece (marked approx)."""
    if not words:
        return []
    if any(w.get("start") is None for w in words):
        sp = spread_times([w["w"] for w in words], a, b)
        return [dict(w, start=round(x, 3), end=round(y, 3), approx=True) for w, (x, y) in zip(words, sp)]
    return [dict(w, start=round(w["start"] + a, 3), end=round(w["end"] + a, 3)) for w in words]
