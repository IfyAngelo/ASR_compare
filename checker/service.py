"""Everything the web page asks for, built from the files in the data folders and the workspace."""
import json
import time
import wave
from pathlib import Path

import numpy as np

from .align import align_ops, split_tokens, units
from .audio import SR, load_audio
from .coverage import covered_compare, length_flag, reference_length
from .metrics import aggregate, compare_words
from .models import REGISTRY
from .review import DEFAULT_THRESHOLDS, build_alignment, compose_tokens, default_weights, vote
from .store import atomic_write
from .timing import frame_db, refine_times
from .transcripts import discover, load_transcript

ORIGINAL, GOLD, CONSENSUS = "original", "gold", "consensus"
CONSENSUS_MODELS, CONSENSUS_ALL = "consensus_models", "consensus_all"
LABELS = {ORIGINAL: "Original (silver)", GOLD: "Gold transcript", CONSENSUS: "Consensus",
          CONSENSUS_MODELS: "Consensus of the models", CONSENSUS_ALL: "Consensus of the models + original"}
COLOURS = {ORIGINAL: "#64748b", GOLD: "#ca8a04", CONSENSUS: "#7c3aed", CONSENSUS_MODELS: "#7c3aed", CONSENSUS_ALL: "#7c3aed"}
TIMING_VERSION = 2


def label_of(key):
    return LABELS.get(key) or REGISTRY.get(key, {}).get("label", key)


def colour_of(key):
    return COLOURS.get(key) or REGISTRY.get(key, {}).get("color", "#475569")


def role_of(key):
    return ORIGINAL if key == ORIGINAL else (GOLD if key == GOLD else "model")


class Service:
    def __init__(self, cfg, ws):
        self.cfg, self.ws = cfg, ws
        self.pairs, self.unmatched, self.by_id = [], [], {}
        self.scan()

    @property
    def ig(self):
        return self.cfg.get("ignore_fillers", True)

    def scan(self):
        self.pairs, self.unmatched = discover(self.cfg.resolve("audio_dir"), self.cfg.resolve("transcript_dir"))
        self.by_id = {p["id"]: p for p in self.pairs}
        return len(self.pairs)

    def gold_count(self):
        return sum(1 for p in self.pairs if self.has_gold(p))

    def has_gold(self, pair):
        """True when the recording has a corrected transcript that contains text (an empty or unfinished copy does not count)."""
        return self.ws.gold_path(pair).exists() and bool(self.ws.read_gold(pair))

    def _summaries_file(self):
        return self.ws.root / "summaries.json"

    def summaries(self):
        f = self._summaries_file()
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}

    def _store_summary(self, cid, summary):
        with self.ws.lock:
            d = self.summaries()
            d[cid] = summary
            atomic_write(self._summaries_file(), json.dumps(d))

    def playback_file(self, pair):
        """The file the page plays: by default a 16 kHz copy of the recording with exact timing. Some compressed formats (for example
        variable-bitrate MP3) are not timed exactly by browsers, which makes the word highlight drift. The copy is the audio the models processed.
        """
        if not self.cfg.get("playback_wav", True):
            return pair["audio"]
        from pathlib import Path
        dst, src = self.ws.playback_path(pair["id"]), Path(pair["audio"])
        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            return str(dst)
        audio = load_audio(pair["audio"])
        tmp = dst.with_suffix(".tmp")
        with wave.open(str(tmp), "wb") as f:
            f.setnchannels(1); f.setsampwidth(2); f.setframerate(SR)
            f.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        tmp.replace(dst)
        return str(dst)

    def source_keys(self, pair):
        keys = list(self.ws.present_models(pair["id"]))
        if pair.get("transcript"):
            keys.append(ORIGINAL)
        if self.ws.read_gold(pair):
            keys.append(GOLD)
        return keys

    def _source(self, pair, key, db=None):
        if key == ORIGINAL:
            return {"key": key, "label": label_of(key), "role": ORIGINAL, "tokens": split_tokens(load_transcript(pair["transcript"]))}
        if key == GOLD:
            return {"key": key, "label": label_of(key), "role": GOLD, "tokens": split_tokens(self.ws.read_gold(pair))}
        words = self.ws.model_result(key, pair["id"])["words"]
        times = [(w.get("start"), w.get("end"), bool(w.get("approx"))) for w in words]
        if db is not None and words and all(t[0] is not None and not t[2] for t in times):
            times = [(s, e, False) for s, e in refine_times(words, db)]
        return {"key": key, "label": label_of(key), "role": "model", "tokens": [w["w"] for w in words],
                "times": times, "conf": [w.get("p") for w in words]}

    def _signature(self, pair, keys):
        from pathlib import Path
        sig = [self.ig, TIMING_VERSION]
        for k in keys:
            p = pair["transcript"] if k == ORIGINAL else (str(self.ws.gold_path(pair)) if k == GOLD else str(self.ws.model_path(k, pair["id"])))
            st = Path(p).stat()
            sig.append([k, st.st_mtime_ns, st.st_size])
        return sig

    def alignment(self, pair):
        """The columns for this recording (cached on disk until one of the input files changes)."""
        keys = self.source_keys(pair)
        if not keys:
            return None
        sig = self._signature(pair, keys)
        cache = self.ws.review_cache(pair["id"])
        if cache.exists():
            try:
                saved = json.loads(cache.read_text(encoding="utf-8"))
                if saved.get("sig") == sig:
                    return saved["alignment"]
            except Exception:
                pass
        db = None
        if any(k in REGISTRY for k in keys):
            try:
                db = frame_db(load_audio(pair["audio"]))
            except Exception:
                db = None
        al = build_alignment([self._source(pair, k, db) for k in keys], self.ig)
        atomic_write(cache, json.dumps({"sig": sig, "alignment": al}))
        return al

    def review(self, pair, weights=None, thresholds=None):
        al = self.alignment(pair)
        if al is None:
            return {"id": pair["id"], "label": pair["label"], "name": pair["name"], "sources": [], "alignment": None}
        keys = al["keys"]
        roles = {k: role_of(k) for k in keys}
        w = default_weights(keys, roles)
        for k, v in (weights or {}).items():
            if k in w:
                w[k] = max(0.0, float(v))
        thr = dict(DEFAULT_THRESHOLDS, **(thresholds or {}))
        voted = vote(al["columns"], keys, w, thr)
        n = max(1, len(voted))
        counts = {c: sum(1 for v in voted if v["colour"] == c) for c in ("green", "amber", "red")}
        stats = {"columns": len(voted), **counts, "agreement": round(sum(v["score"] for v in voted) / n, 3)}
        if len(keys) >= 2 and weights is None and thresholds is None:
            self._store_summary(pair["id"], {**stats, "models": [k for k in keys if k in REGISTRY], "analysed": time.strftime("%Y-%m-%d %H:%M:%S")})
        warnings = {}
        for k in keys:
            if k in REGISTRY:
                r = self.ws.model_result(k, pair["id"])
                if r and r.get("warnings"):
                    warnings[k] = r["warnings"]
        words = {k: units([x[0] for x in al["tokens"][k]], self.ig)[0] for k in keys}
        silver = None
        if ORIGINAL in words:
            said, source = reference_length(words.get(GOLD), [words[k] for k in keys if k in REGISTRY])
            flag = length_flag(len(words[ORIGINAL]), said)
            if flag:
                silver = {"kind": flag, "orig_words": len(words[ORIGINAL]), "ref_words": said, "source": source}
        scores = {}
        for k in keys:
            sc = {}
            if ORIGINAL in words and k != ORIGINAL:
                sc["vs_silver"] = round(compare_words(words[ORIGINAL], words[k])["wer"], 4)
                if silver and k in REGISTRY:
                    part = covered_compare(words[ORIGINAL], words[k], silver["kind"])
                    if part:
                        sc["vs_silver_covered"] = round(part["diff"], 4)
            if GOLD in words and k != GOLD:
                sc["vs_gold"] = round(compare_words(words[GOLD], words[k])["wer"], 4)
            scores[k] = sc
        return {"id": pair["id"], "label": pair["label"], "name": pair["name"], "voters": sum(1 for k in keys if w[k] > 0), "scores": scores, "silver": silver,
                "sources": [{"key": k, "label": label_of(k), "role": roles[k], "color": colour_of(k), "weight": w[k],
                             "repo": REGISTRY.get(k, {}).get("repo", "")} for k in keys],
                "alignment": al, "voted": voted, "consensus_tokens": [[t, c] for t, c in compose_tokens(al, voted)],
                "stats": stats, "warnings": warnings, "weights": w, "thresholds": thr}

    def _tokens(self, pair, key, review):
        """(raw tokens, column(s) of each token) for any source of this recording, the consensus included."""
        al = review["alignment"]
        if key == CONSENSUS:
            toks = compose_tokens(al, review["voted"])
            return [t for t, _ in toks], [[c] for _, c in toks]
        if key not in al["tokens"]:
            raise KeyError("%s is not available for this recording" % label_of(key))
        t = al["tokens"][key]
        return [x[0] for x in t], [x[1] for x in t]

    def compare(self, pair, a, b, weights=None):
        review = self.review(pair, weights=weights)
        if review["alignment"] is None:
            raise KeyError("Nothing to compare for this recording yet")
        ta, ca = self._tokens(pair, a, review)
        tb, cb = self._tokens(pair, b, review)
        wa, oa = units(ta, self.ig)
        wb, ob = units(tb, self.ig)
        ops = align_ops(wa, wb)
        cols = review["alignment"]["columns"]

        def span(tokens, owners, cmap, lo, hi):
            idx = []
            for k in range(lo, hi):
                if owners[k] not in idx:
                    idx.append(owners[k])
            time = None
            if cmap:
                for i in idx:
                    if cmap[i]:
                        time = cols[cmap[i][0]]["s"]
                        break
            return [tokens[i] for i in idx], time

        segs = []
        for tag, i1, i2, j1, j2 in ops:
            ra, tma = span(ta, oa, ca, i1, i2)
            rb, tmb = span(tb, ob, cb, j1, j2)
            time = tmb if tmb is not None else tma
            if tag == "equal":
                if segs and segs[-1]["t"] == "equal":
                    segs[-1]["a"] += " " + " ".join(rb)
                else:
                    segs.append({"t": "equal", "a": " ".join(rb), "time": time})
            else:
                segs.append({"t": tag, "a": " ".join(ra), "b": " ".join(rb), "time": time})
        return {"a": a, "b": b, "a_label": label_of(a), "b_label": label_of(b), "segments": segs, "stats": compare_words(wa, wb)}

    def reference_table(self, pair, ref, weights=None):
        """Every other source of this recording scored against the chosen reference (for example every model against gold)."""
        review = self.review(pair, weights=weights)
        if review["alignment"] is None:
            return {"ref": ref, "ref_label": label_of(ref), "rows": []}
        keys = review["alignment"]["keys"] + [CONSENSUS]
        if ref not in keys:
            raise KeyError("%s is not available for this recording" % label_of(ref))
        words = {k: units(self._tokens(pair, k, review)[0], self.ig)[0] for k in keys}
        rows = []
        for k in keys:
            if k == ref:
                continue
            r = compare_words(words[ref], words[k])
            rows.append({"key": k, "label": label_of(k), "color": colour_of(k), **r})
        return {"ref": ref, "ref_label": label_of(ref), "rows": rows}

    def matrix(self, pair, weights=None):
        review = self.review(pair, weights=weights)
        if review["alignment"] is None:
            return {"keys": [], "rows": []}
        keys = review["alignment"]["keys"] + [CONSENSUS]
        words = {k: units(self._tokens(pair, k, review)[0], self.ig)[0] for k in keys}
        rows = [[None if a == b else round(compare_words(words[a], words[b])["wer"], 4) for b in keys] for a in keys]
        return {"keys": keys, "labels": [label_of(k) for k in keys], "rows": rows}

    def words_for(self, pair, key):
        """Normalised words of one source for one recording, or None if the recording does not have that source."""
        cid = pair["id"]
        if key == ORIGINAL:
            return units(split_tokens(load_transcript(pair["transcript"])), self.ig)[0] if pair.get("transcript") else None
        if key == GOLD:
            g = self.ws.read_gold(pair)
            return units(split_tokens(g), self.ig)[0] if g else None
        if key in (CONSENSUS_MODELS, CONSENSUS_ALL):
            models = self.ws.present_models(cid)
            use = list(models) + ([ORIGINAL] if key == CONSENSUS_ALL and pair.get("transcript") else [])
            if len(use) < 2:
                return None
            al = build_alignment([self._source(pair, k) for k in use], self.ig)
            w = default_weights(al["keys"], {k: role_of(k) for k in al["keys"]})
            toks = [t for t, _ in compose_tokens(al, vote(al["columns"], al["keys"], w))]
            return units(toks, self.ig)[0]
        r = self.ws.model_result(key, cid)
        return units([x["w"] for x in r["words"]], self.ig)[0] if r else None

    def inputs_changed_since(self, when):
        """True when a model result, a gold transcript or an original transcript has been written after ``when`` (a time in seconds)."""
        def newer(path):
            try:
                return Path(path).stat().st_mtime > when
            except OSError:
                return False
        models = self.ws.root / "models"
        if models.exists() and any(newer(f) for f in models.rglob("*.json")):
            return True
        for p in self.pairs:
            if (p.get("transcript") and newer(p["transcript"])) or newer(self.ws.gold_path(p)):
                return True
        return False

    def length_check(self, pair):
        """Whether the original of this recording has about the length of what was said: {"kind": None | "short" | "long", "orig_words",
        "ref_words", "source"}, or None when the recording has no original or nothing to measure it against."""
        original = self.words_for(pair, ORIGINAL)
        if original is None:
            return None
        gold = self.words_for(pair, GOLD)
        models = [self.words_for(pair, k) for k in REGISTRY if self.ws.model_path(k, pair["id"]).exists()]
        said, source = reference_length(gold, [w for w in models if w is not None])
        if not said:
            return None
        return {"kind": length_flag(len(original), said), "orig_words": len(original), "ref_words": said, "source": source}

    def project_compare(self, ref, hyps, progress=None):
        """Score every source in ``hyps`` against ``ref`` over all recordings that have both. ``ref`` is the reference. When the reference is the
        original transcript, recordings whose original is cut short or much longer than what was said are left out (and listed in ``left_out``),
        because every extra or missing word would then count against the models."""
        per = {h: [] for h in hyps}
        left_out = []
        n = len(self.pairs)
        for i, p in enumerate(self.pairs):
            wr = self.words_for(p, ref)
            if wr is not None and ref == ORIGINAL:
                check = self.length_check(p)
                if check and check["kind"]:
                    raw = {}
                    for h in hyps:
                        wh = self.words_for(p, h)
                        if wh is not None and h != ref:
                            raw[h] = round(compare_words(wr, wh)["wer"], 4)
                    if raw:
                        left_out.append({"clip": p["label"], "name": p["name"], **check, "raw_wer": raw})
                    wr = None
            if wr is not None:
                for h in hyps:
                    if h == ref:
                        continue
                    wh = self.words_for(p, h)
                    if wh is not None:
                        per[h].append({**compare_words(wr, wh), "clip": p["label"], "name": p["name"]})
            if progress:
                progress(i + 1, n)
        rows = []
        for h in hyps:
            a = aggregate(per[h]) if per[h] else None
            if a:
                rows.append({"key": h, "name": label_of(h), **a})
        return {"ref": ref, "ref_label": label_of(ref), "rows": rows, "recordings": n, "left_out": left_out,
                "clips": {h: sorted(per[h], key=lambda r: -r["wer"]) for h in hyps},
                "created": time.strftime("%Y-%m-%d %H:%M:%S")}

    def natural_order(self):
        """Recordings in name order with numbers compared as numbers (501 before 1001), the way the list is shown."""
        import re
        key = lambda p: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p["name"])]
        return sorted(self.pairs, key=key)

    def next_pending(self, n, model_keys, gold_only=False, finish_partial=False):
        """The next ``n`` recordings that no model has transcribed yet and that are not waiting for Colab results, so a recording is never
        transcribed twice. Recordings with a gold transcript come first (in name order), then the rest, because models can only be scored against
        gold on recordings that have one. ``gold_only`` leaves out the rest. ``finish_partial`` also takes recordings that only some models have
        done, for the missing models.
        """
        ordered = self.natural_order()
        gold = [p for p in ordered if self.has_gold(p)]
        rest = [] if gold_only else [p for p in ordered if not self.has_gold(p)]
        waiting = self.ws.waiting_ids()
        out = []
        for p in gold + rest:
            if p["id"] in waiting:
                continue
            if finish_partial:
                take = any(self.ws.needs_run(k, p["id"]) for k in model_keys)
            else:
                take = not any(self.ws.model_path(k, p["id"]).exists() for k in model_keys)
            if take:
                out.append(p)
                if len(out) >= n:
                    break
        return out

    def pending_count(self, model_keys, gold_only=False):
        """How many recordings no model has transcribed yet and that are not waiting for results from Colab."""
        waiting = self.ws.waiting_ids()
        return sum(1 for p in self.pairs if p["id"] not in waiting and (not gold_only or self.has_gold(p))
                   and not any(self.ws.model_path(k, p["id"]).exists() for k in model_keys))

    def batch_counts(self, model_keys):
        """How the recordings stand: never transcribed, transcribed by some of the models only, and waiting for Colab."""
        waiting = self.ws.waiting_ids()
        never = partial = 0
        for p in self.pairs:
            if p["id"] in waiting:
                continue
            have = [k for k in model_keys if self.ws.model_path(k, p["id"]).exists()]
            if not have:
                never += 1
            elif len(have) < len(model_keys):
                partial += 1
        return {"never": never, "partial": partial, "waiting": len(waiting)}

    def refresh_summaries(self, pairs):
        """Compute and store how much the sources agree for these recordings, so that the list can show it and sort by it."""
        n = 0
        for p in pairs:
            try:
                if len(self.source_keys(p)) >= 2:
                    self.review(p)
                    n += 1
            except Exception:
                pass
        return n

    def clip_list(self, fill=30):
        """One row per recording. A recording counts as compared once at least one model has transcribed it. Rows whose agreement has not
        been worked out yet are filled in a few at a time (``fill`` per call), so a long list does not make the page wait.
        """
        missing = [p for p in self.pairs if self.ws.present_models(p["id"]) and p["id"] not in self.summaries() and len(self.source_keys(p)) >= 2][:fill]
        if missing:
            self.refresh_summaries(missing)
        sums = self.summaries()
        out = []
        for p in self.pairs:
            s = sums.get(p["id"])
            models = self.ws.present_models(p["id"])
            has_original, has_gold = bool(p.get("transcript")), bool(self.ws.read_gold(p))
            out.append({"id": p["id"], "name": p["name"], "label": p["label"], "has_original": has_original,
                        "has_gold": has_gold, "models": models, "compared": bool(models),
                        "n_sources": len(models) + int(has_original) + int(has_gold),
                        "agreement": s["agreement"] if s else None, "red": s["red"] if s else None,
                        "amber": s["amber"] if s else None, "columns": s["columns"] if s else None})
        return out
