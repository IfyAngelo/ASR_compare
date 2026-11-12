"""Error analysis of the speech models against the gold transcripts.

Every recording with a gold transcript and a result from every model analysed is aligned word by word (same alignment and normalisation
as the rest of the tool). Output tables:

    by_rate        word recognition performance per model: word error rate with a 95% interval; misheard, skipped and invented words
    by_type        error runs by type. A run is a stretch of consecutive errors in the alignment:
                     hallucination  a run of at least ``run`` invented words
                     missing        a run of at least ``run`` skipped words
                     wrong          a run dominated by misheard words
                     extra, dropped invented or skipped runs shorter than ``run`` words
    reconciliation how the words, runs and positions connect
    sharing        error positions (reference words misheard or skipped) shared by one, two or all models, and Cohen's kappa between each pair
    location       where errors fall in the audio: hallucinations in quiet stretches, and missing stretches where there was sound,
                   against the share of correctly transcribed words in quiet audio
    conditions     error rates by clip length, share of pauses, speech level above the noise, and position in the recording
    association    Spearman correlation between those features and the error measures, with a bootstrap interval
    examples       the largest runs of each type with their time in the recording

A pause is a run of at least half a second within 9 dB of the recording's noise floor (the rule used elsewhere in the tool to find sound
above the noise). When the loud parts of a recording are less than 15 dB above its quietest parts there is no reliable noise floor and
nothing in that recording is called quiet. This is an energy measure, not a voice activity detector. Every figure is an association.

The alignment is the standard minimum-edit one, so totals match the standard tables. Where several alignments have the same number of
errors, neighbouring errors can be reported as one run.
"""
import csv
import io
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .align import align_ops, edit_counts, units
from .audio import BLOCK, SR, block_db, load_audio, noise_floor_db
from .metrics import bootstrap_ci
from .models import REGISTRY
from .service import GOLD
from .store import atomic_write
from .version import VERSION

DEFAULT_RUN = 3
QUIET_MARGIN_DB = 9.0
MIN_SPREAD_DB = 15.0
PAUSE_MIN_S = 0.5
IN_QUIET_SHARE = 0.5
SOUND_IN_GAP_SHARE = 0.5
MIN_GAP_S = 0.3
TYPES = ("hallucination", "missing", "wrong", "extra", "dropped")


def type_titles(run):
    return {
        "hallucination": "Hallucination (a run of %d or more invented words)" % run,
        "missing": "Missing stretch (a run of %d or more skipped words)" % run,
        "wrong": "Wrong transcription (misheard words)",
        "extra": "Short invented run (fewer than %d words)" % run,
        "dropped": "Short skipped run (fewer than %d words)" % run,
    }


THIRDS = ("first third", "middle third", "last third")
DURATION_BINS = ((0, 30, "under 30 s"), (30, 120, "30 s to 2 min"), (120, 300, "2 to 5 min"), (300, float("inf"), "over 5 min"))
FEATURES = (("duration", "Clip length"), ("pause_share", "Share of the recording in pauses"), ("level_spread_db", "Speech level above the noise"))
OUTCOMES = (("wer", "Word error rate"), ("halluc_per_hour", "Hallucination runs per hour"), ("missing_per_hour", "Missing-stretch runs per hour"))


def region_type(sub, dele, ins, run):
    """The type of one error region from its counts of substituted, deleted and inserted words."""
    if sub >= dele and sub >= ins:
        return "wrong"
    if ins > dele:
        return "hallucination" if ins >= run else "extra"
    return "missing" if dele >= run else "dropped"


def _runs(mask):
    out, start = [], None
    for k, q in enumerate(mask):
        if q and start is None:
            start = k
        elif not q and start is not None:
            out.append([start, k - start]); start = None
    if start is not None:
        out.append([start, len(mask) - start])
    return out


def features_of(audio):
    """Loudness features of one recording, and its quiet stretches as [first block, number of blocks] pairs."""
    db = block_db(audio)
    floor = noise_floor_db(db)
    spread = float(np.percentile(db, 90) - floor)
    quiet = (db <= floor + QUIET_MARGIN_DB) if spread >= MIN_SPREAD_DB else np.zeros(len(db), dtype=bool)
    runs = _runs(quiet)
    pause_blocks = sum(n for _, n in runs if n * BLOCK >= PAUSE_MIN_S)
    return {"n_blocks": int(len(db)), "duration": round(len(audio) / SR, 2), "pause_share": round(pause_blocks / max(1, len(db)), 4),
            "longest_pause": round(max([n for _, n in runs] + [0]) * BLOCK, 2), "level_spread_db": round(spread, 1),
            "quiet_runs": runs}


def mask_of(features):
    mask = np.zeros(features["n_blocks"], dtype=bool)
    for start, n in features["quiet_runs"]:
        mask[start:start + n] = True
    return mask


def quiet_share(mask, t0, t1):
    """The share of the stretch t0 to t1 (seconds) that is quiet, or None when the times or the mask are missing."""
    if mask is None or t0 is None or t1 is None:
        return None
    a, b = int(max(0, t0) / BLOCK), int(np.ceil(max(t0, t1) / BLOCK))
    a = min(a, len(mask) - 1)
    b = max(a + 1, min(b, len(mask)))
    return float(mask[a:b].mean())


def cached_features(pair, folder):
    f = Path(folder) / ("%s.json" % pair["id"])
    stat = Path(pair["audio"]).stat()
    sig = [int(stat.st_mtime), stat.st_size]
    if f.exists():
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if data.get("sig") == sig:
                return data
        except Exception:
            pass
    data = dict(features_of(load_audio(pair["audio"])), sig=sig)
    atomic_write(f, json.dumps(data))
    return data


def timed_words(result, ignore_fillers):
    """(normalised words, start times, end times) of one model result. A time is None when the model gave none."""
    raw = result["words"]
    words, owner = units([x["w"] for x in raw], ignore_fillers)
    return words, [raw[o].get("start") for o in owner], [raw[o].get("end") for o in owner]


def _region_times(j1, j2, starts, ends, duration):
    if j2 > j1:
        first = [t for t in starts[j1:j2] if t is not None]
        last = [t for t in ends[j1:j2] if t is not None]
        return (first[0] if first else None), (last[-1] if last else None)
    t0 = ends[j1 - 1] if j1 > 0 else 0.0
    t1 = starts[j1] if j1 < len(starts) else duration
    return t0, t1


def _third(index, total):
    return min(2, int(3 * index / max(1, total)))


def analyse_model(gold, hyp, starts, ends, mask, duration, run):
    ops = align_ops(gold, hyp)
    sub, dele, ins = edit_counts(ops)
    n = len(gold)
    word_error = np.zeros(n, dtype=bool)
    one_to_one, regions = {}, []
    correct_quiet = correct_timed = 0
    thirds = {k: {"words": 0, "errors": 0, "hallucination": 0, "missing": 0} for k in range(3)}
    for k in range(n):
        thirds[_third(k, n)]["words"] += 1
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            for j in range(j1, j2):
                share = quiet_share(mask, starts[j], ends[j])
                if share is not None:
                    correct_timed += 1
                    correct_quiet += share >= IN_QUIET_SHARE
            continue
        na, nb = i2 - i1, j2 - j1
        s, d, i = min(na, nb), max(0, na - nb), max(0, nb - na)
        kind = region_type(s, d, i, run)
        word_error[i1:i2] = True
        if na == nb:
            for k in range(na):
                one_to_one[i1 + k] = hyp[j1 + k]
        t0, t1 = _region_times(j1, j2, starts, ends, duration)
        share = quiet_share(mask, t0, t1)
        for k in range(i1, i2):
            thirds[_third(k, n)]["errors"] += 1
        thirds[_third(min(i1, max(0, n - 1)), n)]["errors"] += i
        if kind in ("hallucination", "missing"):
            thirds[_third(min(i1, max(0, n - 1)), n)][kind] += 1
        regions.append({"type": kind, "i1": i1, "i2": i2, "j1": j1, "j2": j2, "sub": s, "del": d, "ins": i, "words": max(na, nb), "at": t0, "to": t1,
                        "quiet": share, "gold": " ".join(gold[i1:i2]), "heard": " ".join(hyp[j1:j2])})
    return {"sub": sub, "del": dele, "ins": ins, "n_hyp": len(hyp), "regions": regions, "word_error": word_error, "one_to_one": one_to_one,
            "correct_quiet": correct_quiet, "correct_timed": correct_timed, "thirds": thirds,
            "timed": any(t is not None for t in starts)}


def _ranks(values):
    x = np.asarray(values, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x), dtype=float)
    ordered = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and ordered[j + 1] == ordered[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(_ranks(x), _ranks(y))[0, 1])


def spearman_ci(x, y, reps=500, seed=0):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    rho = spearman(x, y)
    if rho is None:
        return None, None, None
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        idx = rng.integers(0, len(x), len(x))
        r = spearman(x[idx], y[idx])
        if r is not None:
            out.append(r)
    if len(out) < reps // 2:
        return rho, None, None
    return rho, float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def cohen_kappa(a, b):
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    n = len(a)
    if n == 0:
        return None
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def _col(key, label, fmt="int", count=None):
    col = {"key": key, "label": label, "fmt": fmt}
    if count:
        col["count"] = count
    return col


def _table(tid, title, note, columns, rows):
    return {"id": tid, "title": title, "note": note, "columns": columns, "rows": rows}


def _ratio(a, b):
    return (a / b) if b else None


def collect(svc, model_keys, run=DEFAULT_RUN, progress=None, log=None, features_dir=None):
    """Analyse every recording that has gold and a result from every model in ``model_keys``."""
    say = log or (lambda m: None)
    ws = svc.ws
    features_dir = features_dir or (ws.root / "error_features")
    have = {k: sum(1 for p in svc.pairs if ws.model_path(k, p["id"]).exists()) for k in model_keys}
    models = [k for k in model_keys if have.get(k)]
    gold_pairs = [p for p in svc.pairs if svc.has_gold(p)]
    used, no_models = [], 0
    for p in gold_pairs:
        if models and all(ws.model_path(k, p["id"]).exists() for k in models):
            used.append(p)
        else:
            no_models += 1
    missing_by_model = {k: sum(1 for p in gold_pairs if not ws.model_path(k, p["id"]).exists()) for k in models}
    info = {"models": models, "gold_recordings": len(gold_pairs), "not_used_missing_model": no_models, "missing_by_model": missing_by_model,
            "models_without_results": [k for k in model_keys if not have.get(k)]}
    records = []
    for n, p in enumerate(used):
        if progress:
            progress(n, len(used))
        gold = svc.words_for(p, GOLD)
        try:
            feats = cached_features(p, features_dir)
        except Exception as e:
            say("No audio features for %s (%s)" % (p["name"], e))
            continue
        mask = mask_of(feats)
        rec = {"id": p["id"], "clip": p["label"], "name": p["name"], "n_ref": len(gold), "duration": feats["duration"], "pause_share": feats["pause_share"],
               "longest_pause": feats["longest_pause"], "level_spread_db": feats["level_spread_db"], "models": {}}
        for k in models:
            words, starts, ends = timed_words(ws.model_result(k, p["id"]), svc.ig)
            rec["models"][k] = analyse_model(gold, words, starts, ends, mask, feats["duration"], run)
        records.append(rec)
    if progress:
        progress(len(used), len(used))
    info["recordings"] = len(records)
    return info, records


def _rates(records, key, selector=None):
    pick = [r for r in records if selector is None or selector(r)]
    n_ref = sum(r["n_ref"] for r in pick)
    s = sum(r["models"][key]["sub"] for r in pick)
    d = sum(r["models"][key]["del"] for r in pick)
    i = sum(r["models"][key]["ins"] for r in pick)
    hours = sum(r["duration"] for r in pick) / 3600.0
    count = Counter(g["type"] for r in pick for g in r["models"][key]["regions"])
    return {"recordings": len(pick), "n_ref": n_ref, "sub": s, "del": d, "ins": i, "wer": _ratio(s + d + i, n_ref), "hours": hours,
            "halluc": count["hallucination"], "missing": count["missing"],
            "halluc_per_hour": _ratio(count["hallucination"], hours), "missing_per_hour": _ratio(count["missing"], hours)}


def build_tables(info, records, run=DEFAULT_RUN):
    models = info["models"]
    label = lambda k: REGISTRY.get(k, {}).get("label", k)
    tables = []
    if not records:
        return tables
    rows = []
    for k in models:
        r = _rates(records, k)
        errors = [x["models"][k]["sub"] + x["models"][k]["del"] + x["models"][k]["ins"] for x in records]
        ci = bootstrap_ci(errors, [x["n_ref"] for x in records])
        n_hyp = sum(x["models"][k]["n_hyp"] for x in records)
        rows.append({"model": label(k), "recordings": r["recordings"], "hours": round(r["hours"], 2), "n_ref": r["n_ref"], "n_hyp": n_hyp,
                     "correct_pct": _ratio(r["n_ref"] - r["sub"] - r["del"], r["n_ref"]), "sub_pct": _ratio(r["sub"], r["n_ref"]), "del_pct": _ratio(r["del"], r["n_ref"]),
                     "ins_pct": _ratio(r["ins"], r["n_ref"]), "wer": r["wer"], "wer_lo": ci[0] if ci else None, "wer_hi": ci[1] if ci else None,
                     "acc_pct": (1 - r["wer"]) if r["wer"] is not None else None,
                     "correct_n": r["n_ref"] - r["sub"] - r["del"], "sub_n": r["sub"], "del_n": r["del"], "ins_n": r["ins"], "err_n": r["sub"] + r["del"] + r["ins"]})
    tables.append(_table("by_rate", "Word recognition performance by model (reference: the gold-standard transcripts)",
                         "Reference is the gold-standard transcript and hypothesis is what the model wrote, as in the NIST scoring toolkit (sclite). Misheard, skipped and invented words are the substitutions, deletions and insertions of that toolkit. Every percentage is of the reference words, so invented words can push the word error rate above 100%. Word accuracy is 100% minus the word error rate. The same recordings are used for every model. The interval is a 95% bootstrap over recordings (Bisani and Ney, 2004); recordings from the same speaker are not independent, so the interval is too narrow when there are several recordings per speaker.",
                         [_col("model", "Model", "text"), _col("recordings", "Recordings"), _col("hours", "Hours of audio", "num1"), _col("n_ref", "Reference words"), _col("n_hyp", "Hypothesis words"),
                          _col("correct_pct", "Correct words", "pct", "correct_n"), _col("sub_pct", "Misheard", "pct", "sub_n"), _col("del_pct", "Skipped", "pct", "del_n"), _col("ins_pct", "Invented", "pct", "ins_n"),
                          _col("wer", "Word error rate", "pct", "err_n"), _col("wer_lo", "95% interval, low", "pct"), _col("wer_hi", "95% interval, high", "pct"), _col("acc_pct", "Word accuracy", "pct")], rows))

    per_model = {}
    for k in models:
        count, words = Counter(), Counter()
        for r in records:
            for g in r["models"][k]["regions"]:
                count[g["type"]] += 1
                words[g["type"]] += g["words"]
        per_model[k] = (count, words)
    titles = type_titles(run)
    cols = [_col("type", "Error type", "text")]
    for mi, k in enumerate(models):
        cols += [_col("n%d" % mi, "%s: runs" % label(k)), _col("w%d" % mi, "%s: words" % label(k))]
    rows = []
    for t in TYPES:
        row = {"type": titles[t]}
        for mi, k in enumerate(models):
            row["n%d" % mi], row["w%d" % mi] = per_model[k][0][t], per_model[k][1][t]
        rows.append(row)
    tables.append(_table("by_type", "Error runs by type",
                         "A run is a stretch of consecutive errors in the alignment. Its type is the kind of error that dominates it: misheard, skipped or invented words. Hallucination, missing stretch and wrong transcription are this tool's own labels, not standard terms, because there is no agreed definition of hallucination. A hallucination is a run of at least %d invented words, a missing stretch a run of at least %d skipped words, and a wrong transcription a run dominated by misheard words; shorter runs of invented or skipped words are counted separately. The alignment is the standard minimum-edit one, so where several alignments tie, neighbouring errors can be reported as one run. Words are counted per run: a wrong-transcription run counts its longer side."
                         % (run, run), cols, rows))
    rows = []
    for k in models:
        hours = sum(r["duration"] for r in records) / 3600.0
        h, m = per_model[k][0]["hallucination"], per_model[k][0]["missing"]
        rows.append({"model": label(k), "hours": round(hours, 2), "halluc": h, "halluc_per_hour": _ratio(h, hours), "missing": m, "missing_per_hour": _ratio(m, hours)})
    tables.append(_table("runs_per_hour", "Hallucination and missing-stretch runs per hour of audio", "Per hour of the recordings analysed, so it can be compared between collections of different size.",
                         [_col("model", "Model", "text"), _col("hours", "Hours of audio", "num2"), _col("halluc", "Hallucination runs"), _col("halluc_per_hour", "Per hour", "num1"),
                          _col("missing", "Missing-stretch runs"), _col("missing_per_hour", "Per hour", "num1")], rows))

    rows = []
    for k in models:
        r = _rates(records, k)
        runs = sum(len(x["models"][k]["regions"]) for x in records)
        run_words = sum(g["words"] for x in records for g in x["models"][k]["regions"])
        positions = sum(int(x["models"][k]["word_error"].sum()) for x in records)
        n_hyp = sum(x["models"][k]["n_hyp"] for x in records)
        errors = r["sub"] + r["del"] + r["ins"]
        rows.append({"model": label(k), "n_ref": r["n_ref"], "sub_n": r["sub"], "del_n": r["del"], "ins_n": r["ins"], "err_n": errors, "run_words": run_words, "runs": runs,
                     "positions": positions, "n_hyp": n_hyp})
    tables.append(_table("reconciliation", "How the numbers connect: words, runs and positions",
                         "Words are every misheard, skipped and invented word. Runs group neighbouring error words, and the words of all runs add up to the error words. Positions are reference words that were misheard or skipped, so invented words are not positions. Read across: the words in all runs equal the error words, the error positions equal the misheard plus the skipped words, and the hypothesis words equal the reference words, less the skipped words, plus the invented words.",
                         [_col("model", "Model", "text"), _col("n_ref", "Reference words"), _col("sub_n", "Misheard words"), _col("del_n", "Skipped words"), _col("ins_n", "Invented words"),
                          _col("err_n", "Error words (misheard + skipped + invented)"), _col("run_words", "Words in all runs"), _col("runs", "Error runs"),
                          _col("positions", "Error positions"), _col("n_hyp", "Hypothesis words")], rows))

    n_models = len(models)
    events, unit_errors = {}, {k: set() for k in models}
    for ri, r in enumerate(records):
        for k in models:
            for i in np.flatnonzero(r["models"][k]["word_error"]):
                events.setdefault((ri, int(i)), set()).add(k)
                unit_errors[k].add((ri, int(i)))
    total = len(events)
    by_count = Counter(len(v) for v in events.values())
    rows = [{"made_by": ("one model only" if c == 1 else "all %d models" % c if c == n_models else "%d models" % c), "positions": by_count[c], "share": _ratio(by_count[c], total)}
            for c in range(1, n_models + 1)]
    tables.append(_table("sharing_counts", "Do the models make the same errors? Error positions by how many models make them",
                         "An error position is a reference word that a model got wrong (misheard or skipped). Invented words are not reference words, so they are not positions; they are counted in the word recognition table and in the runs tables. A position is counted once however many models make the error there, so a model's own positions equal its misheard plus skipped words.",
                         [_col("made_by", "Made by", "text"), _col("positions", "Error positions"), _col("share", "Share of all error positions", "pct")], rows))
    rows = []
    for k in models:
        mine = unit_errors[k]
        shared_any = sum(1 for e in mine if len(events[e]) >= 2)
        shared_all = sum(1 for e in mine if len(events[e]) == n_models)
        rows.append({"model": label(k), "errors": len(mine), "alone": len(mine) - shared_any, "alone_pct": _ratio(len(mine) - shared_any, len(mine)),
                     "shared_any_pct": _ratio(shared_any, len(mine)), "shared_all_pct": _ratio(shared_all, len(mine))})
    tables.append(_table("sharing_models", "Each model's errors: how many do the others also make?", "",
                         [_col("model", "Model", "text"), _col("errors", "Its error positions"), _col("alone", "Made by this model alone"), _col("alone_pct", "Alone (share)", "pct"),
                          _col("shared_any_pct", "Also made by at least one other", "pct"), _col("shared_all_pct", "Made by every model", "pct")], rows))
    rows = []
    for a in range(n_models):
        for b in range(a + 1, n_models):
            ka, kb = models[a], models[b]
            va = np.concatenate([r["models"][ka]["word_error"] for r in records])
            vb = np.concatenate([r["models"][kb]["word_error"] for r in records])
            both_sub = same = 0
            for r in records:
                ma, mb = r["models"][ka]["one_to_one"], r["models"][kb]["one_to_one"]
                for i in set(ma) & set(mb):
                    both_sub += 1
                    same += ma[i] == mb[i]
            rows.append({"pair": "%s and %s" % (label(ka), label(kb)), "both_wrong": int((va & vb).sum()), "only_first": int((va & ~vb).sum()), "only_second": int((~va & vb).sum()),
                         "kappa": cohen_kappa(va, vb), "both_substituted": both_sub, "same_wrong_word": same, "same_wrong_word_pct": _ratio(same, both_sub)})
    tables.append(_table("sharing_pairs", "Agreement between each pair of models on which reference words they get wrong",
                         "Kappa is Cohen's kappa (1960) over every reference word (wrong or right for each model); 1 means the same words are wrong, 0 means no more overlap than chance. 'Same wrong word' counts reference words that both models misheard as one word each and asks whether they chose the same wrong word.",
                         [_col("pair", "Pair", "text"), _col("both_wrong", "Wrong in both"), _col("only_first", "Wrong in the first only"), _col("only_second", "Wrong in the second only"),
                          _col("kappa", "Cohen's kappa", "num2"), _col("both_substituted", "Both misheard one word"), _col("same_wrong_word", "...with the same wrong word"),
                          _col("same_wrong_word_pct", "Same wrong word (share)", "pct")], rows))

    rows = []
    for k in models:
        halluc = [g for r in records for g in r["models"][k]["regions"] if g["type"] == "hallucination"]
        miss = [g for r in records for g in r["models"][k]["regions"] if g["type"] == "missing"]
        h_timed = [g for g in halluc if g["quiet"] is not None]
        m_timed = [g for g in miss if g["quiet"] is not None and g["to"] is not None and g["at"] is not None and g["to"] - g["at"] >= MIN_GAP_S]
        h_quiet = sum(1 for g in h_timed if g["quiet"] >= IN_QUIET_SHARE)
        m_sound = sum(1 for g in m_timed if 1 - g["quiet"] >= SOUND_IN_GAP_SHARE)
        c_quiet = sum(r["models"][k]["correct_quiet"] for r in records)
        c_timed = sum(r["models"][k]["correct_timed"] for r in records)
        rows.append({"model": label(k), "halluc": len(halluc), "halluc_timed": len(h_timed), "halluc_quiet_pct": _ratio(h_quiet, len(h_timed)), "baseline_quiet_pct": _ratio(c_quiet, c_timed),
                     "missing": len(miss), "missing_timed": len(m_timed), "missing_sound_pct": _ratio(m_sound, len(m_timed))})
    tables.append(_table("location", "Where in the audio do hallucinated and missed stretches fall?",
                         "Quiet means within 9 dB of the recording's noise floor, from the loudness of the audio, not from a trained voice detector. 'Correct words in quiet audio' is the baseline: the share of correctly transcribed words that sit in quiet audio. A hallucination rate far above the baseline points to invention in pauses. A missed stretch is 'with sound' when at least half of the gap where the words should be is above the noise floor (gaps under 0.3 s are not judged). Models without word times are left out.",
                         [_col("model", "Model", "text"), _col("halluc", "Hallucination runs"), _col("halluc_timed", "...with times"), _col("halluc_quiet_pct", "...in quiet audio", "pct"),
                          _col("baseline_quiet_pct", "Correct words in quiet audio (baseline)", "pct"), _col("missing", "Missing-stretch runs"), _col("missing_timed", "...judged"),
                          _col("missing_sound_pct", "...where there was clear sound", "pct")], rows))

    rows = []
    def add(factor, group, selector):
        for k in models:
            r = _rates(records, k, selector)
            if r["recordings"]:
                rows.append({"factor": factor, "group": group, "model": label(k), "recordings": r["recordings"], "n_ref": r["n_ref"], "wer": r["wer"], "del_pct": _ratio(r["del"], r["n_ref"]),
                             "ins_pct": _ratio(r["ins"], r["n_ref"]), "halluc_per_hour": r["halluc_per_hour"], "missing_per_hour": r["missing_per_hour"]})
    for lo, hi, name in DURATION_BINS:
        add("Clip length", name, lambda r, lo=lo, hi=hi: lo <= r["duration"] < hi)
    if len(records) >= 8:
        for feature, factor, fmt in (("pause_share", "Share of the recording in pauses", lambda v: "%.0f%%" % (100 * v)), ("level_spread_db", "Speech level above the noise", lambda v: "%.0f dB" % v)):
            values = np.array([r[feature] for r in records])
            edges = np.quantile(values, [0.25, 0.5, 0.75])
            group_of = lambda r, feature=feature, edges=edges: int(np.searchsorted(edges, r[feature], side="right"))
            names = ["lowest quarter (up to %s)" % fmt(edges[0]), "second quarter (%s to %s)" % (fmt(edges[0]), fmt(edges[1])),
                     "third quarter (%s to %s)" % (fmt(edges[1]), fmt(edges[2])), "highest quarter (above %s)" % fmt(edges[2])]
            for g in range(4):
                add(factor, names[g], lambda r, g=g, group_of=group_of: group_of(r) == g)
    tables.append(_table("conditions", "Errors by recording condition",
                         "Quarters are of the recordings analysed here, so each group holds a similar number of recordings. Rates per hour use the recording's length. Read the Recordings column: small groups give unstable rates. These are associations, not causes.",
                         [_col("factor", "Condition", "text"), _col("group", "Group", "text"), _col("model", "Model", "text"), _col("recordings", "Recordings"), _col("n_ref", "Reference words"),
                          _col("wer", "Word error rate", "pct"), _col("del_pct", "Skipped", "pct"), _col("ins_pct", "Invented", "pct"), _col("halluc_per_hour", "Hallucination runs per hour", "num2"),
                          _col("missing_per_hour", "Missing-stretch runs per hour", "num2")], rows))

    rows = []
    for k in models:
        for t in range(3):
            words = sum(r["models"][k]["thirds"][t]["words"] for r in records)
            errors = sum(r["models"][k]["thirds"][t]["errors"] for r in records)
            h = sum(r["models"][k]["thirds"][t]["hallucination"] for r in records)
            m = sum(r["models"][k]["thirds"][t]["missing"] for r in records)
            rows.append({"model": label(k), "part": THIRDS[t], "n_ref": words, "wer": _ratio(errors, words), "halluc_per_1000": _ratio(1000 * h, words), "missing_per_1000": _ratio(1000 * m, words)})
    tables.append(_table("position", "Errors by position in the recording",
                         "Each reference transcript is split into thirds by word position. Rates of runs are per 1,000 reference words in that third.",
                         [_col("model", "Model", "text"), _col("part", "Part of the recording", "text"), _col("n_ref", "Reference words"), _col("wer", "Word error rate", "pct"),
                          _col("halluc_per_1000", "Hallucination runs per 1,000 words", "num2"), _col("missing_per_1000", "Missing-stretch runs per 1,000 words", "num2")], rows))

    rows = []
    if len(records) >= 10:
        for k in models:
            outcome = {"wer": [], "halluc_per_hour": [], "missing_per_hour": []}
            for r in records:
                m = r["models"][k]
                hours = max(r["duration"], 1.0) / 3600.0
                outcome["wer"].append(_ratio(m["sub"] + m["del"] + m["ins"], r["n_ref"]) or 0.0)
                outcome["halluc_per_hour"].append(sum(1 for g in m["regions"] if g["type"] == "hallucination") / hours)
                outcome["missing_per_hour"].append(sum(1 for g in m["regions"] if g["type"] == "missing") / hours)
            for feature, flabel in FEATURES:
                x = [r[feature] for r in records]
                for okey, olabel in OUTCOMES:
                    rho, lo, hi = spearman_ci(x, outcome[okey])
                    rows.append({"model": label(k), "feature": flabel, "outcome": olabel, "n": len(records), "rho": rho, "lo": lo, "hi": hi})
    tables.append(_table("association", "Association between recording features and errors (Spearman correlation per recording)",
                         "Each recording is one point. A positive number means the error measure tends to be higher when the feature is higher. The interval is a 95% bootstrap over recordings; an interval that includes 0 means no clear association. Needs at least 10 recordings. Association only: it does not show that the feature causes the errors.",
                         [_col("model", "Model", "text"), _col("feature", "Feature", "text"), _col("outcome", "Error measure", "text"), _col("n", "Recordings"), _col("rho", "Spearman rho", "num2"),
                          _col("lo", "95% interval, low", "num2"), _col("hi", "95% interval, high", "num2")], rows))
    return tables


def example_rows(info, records):
    """Every error region as a row (for the CSV), sorted by type and size."""
    label = lambda k: REGISTRY.get(k, {}).get("label", k)
    out = []
    for r in records:
        for k in info["models"]:
            for g in r["models"][k]["regions"]:
                out.append({"type": g["type"], "model": label(k), "recording": r["name"], "id": r["id"], "clip": r["clip"], "at": g["at"], "to": g["to"], "words": g["words"],
                            "sub": g["sub"], "del": g["del"], "ins": g["ins"], "quiet": g["quiet"], "gold": g["gold"], "heard": g["heard"]})
    order = {t: n for n, t in enumerate(TYPES)}
    out.sort(key=lambda x: (order[x["type"]], x["model"], -x["words"], x["recording"]))
    return out


def shown_examples(rows, per_type=12):
    keep, seen = [], Counter()
    for x in rows:
        if x["type"] in ("extra", "dropped"):
            continue
        key = (x["type"], x["model"])
        if seen[key] < per_type:
            seen[key] += 1
            keep.append(dict(x, gold=x["gold"][:200], heard=x["heard"][:200]))
    return keep


def recording_rows(info, records):
    label = lambda k: REGISTRY.get(k, {}).get("label", k)
    out = []
    for r in records:
        row = {"recording": r["name"], "clip": r["clip"], "gold_words": r["n_ref"], "seconds": r["duration"], "pause_share": r["pause_share"], "longest_pause_s": r["longest_pause"],
               "level_above_noise_db": r["level_spread_db"]}
        for k in info["models"]:
            m = r["models"][k]
            c = Counter(g["type"] for g in m["regions"])
            row.update({"%s: substituted" % label(k): m["sub"], "%s: missing" % label(k): m["del"], "%s: extra" % label(k): m["ins"],
                        "%s: hallucination runs" % label(k): c["hallucination"], "%s: missing runs" % label(k): c["missing"]})
        out.append(row)
    return out


def compute(svc, model_keys, run=DEFAULT_RUN, progress=None, log=None, out_dir=None):
    """Run the analysis, write error_analysis.json and the CSV files, and return the result."""
    info, records = collect(svc, model_keys, run, progress, log)
    tables = build_tables(info, records, run)
    examples = example_rows(info, records)
    result = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "version": VERSION, "settings": {"run": run, "models": list(model_keys)}, "info": info,
              "tables": tables, "examples": shown_examples(examples), "n_examples": len(examples)}
    root = Path(out_dir) if out_dir else svc.ws.root
    folder = root / "error_analysis"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.csv"):
        old.unlink()
    for t in tables:
        write_table_csv(folder / ("%s.csv" % t["id"]), t)
    write_rows_csv(folder / "examples_all.csv", examples)
    write_rows_csv(folder / "recordings.csv", recording_rows(info, records))
    atomic_write(root / "error_analysis.json", json.dumps(result))
    return result


def _csv_value(value, fmt):
    if value is None:
        return ""
    if fmt == "pct":
        return round(100 * value, 2)
    if isinstance(value, float):
        return round(value, 4)
    return value


def write_table_csv(path, table):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["# " + table["title"]])
        header, keys = [], []
        for c in table["columns"]:
            header.append(c["label"] + (" (%)" if c["fmt"] == "pct" else ""))
            keys.append((c["key"], c["fmt"]))
            if c.get("count"):
                header.append(c["label"] + " (count)")
                keys.append((c["count"], "int"))
        w.writerow(header)
        for row in table["rows"]:
            w.writerow([_csv_value(row.get(k), f) for k, f in keys])


def write_rows_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        if not rows:
            return
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for row in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})


def format_value(value, fmt):
    if value is None:
        return "-"
    if fmt == "pct":
        return "%.1f%%" % (100 * value)
    if fmt == "num1":
        return "%.1f" % value
    if fmt == "num2":
        return "%.2f" % value
    return str(value)


def format_text(result, width=22):
    """The tables as plain text (for the command line)."""
    lines = []
    info = result["info"]
    lines.append("Recordings analysed: %d (with a gold transcript and a result from every model). Not used because a model has no result: %d."
                 % (info.get("recordings", 0), info.get("not_used_missing_model", 0)))
    for t in result["tables"]:
        lines += ["", t["title"], "-" * len(t["title"])]
        heads = [c["label"] for c in t["columns"]]
        body = [[format_value(r.get(c["key"]), c["fmt"]) + (" (%s)" % format(r.get(c["count"]), ",") if c.get("count") and r.get(c["count"]) is not None else "") for c in t["columns"]] for r in t["rows"]]
        sizes = [min(width, max(len(h), *(len(r[k]) for r in body))) if body else len(h) for k, h in enumerate(heads)]
        lines.append("  ".join(h[:s].ljust(s) for h, s in zip(heads, sizes)))
        for r in body:
            lines.append("  ".join(v[:s].ljust(s) for v, s in zip(r, sizes)))
    return "\n".join(lines)


def zip_csvs(folder):
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(Path(folder).glob("*.csv")):
            z.write(f, f.name)
    return buf.getvalue()
