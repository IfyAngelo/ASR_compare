"""Result tables for the whole project.

    Table 1  each model against the original (silver) transcript          recordings that have both
    Table 2  the original (silver) against the gold transcript            recordings with a gold transcript
    Table 3  each model against the gold transcript                       recordings with a gold transcript
    Table 4  the consensus of the models against the gold transcript      recordings with a gold transcript

In every table the first named source is the reference. Each row gives the number of recordings and reference words, the overall WER with
a 95% confidence interval (recordings are resampled, not words), the shares of substituted, missing (deleted) and extra (inserted) words,
and Cohen's kappa (agreement between the two transcripts, averaged over recordings).
"""
import csv
import json
import time

from .models import REGISTRY
from .service import CONSENSUS_ALL, CONSENSUS_MODELS, GOLD, ORIGINAL
from .store import atomic_write
from .version import VERSION

TITLES = {
    "t1": ("Models against the original transcript (silver standard)", ORIGINAL),
    "t2": ("Original transcript (silver) against the gold transcript", GOLD),
    "t3": ("Models against the gold transcript", GOLD),
    "t4": ("Consensus of the models against the gold transcript", GOLD),
}


def compute_tables(svc, progress=None, log=print):
    models = [k for k in REGISTRY if any(svc.ws.model_path(k, p["id"]).exists() for p in svc.pairs)]
    jobs = {"t1": (ORIGINAL, models), "t2": (GOLD, [ORIGINAL]), "t3": (GOLD, models), "t4": (GOLD, [CONSENSUS_MODELS, CONSENSUS_ALL])}
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "gold": svc.gold_count(), "version": VERSION}
    per_clip = {}
    for n, (key, (ref, hyps)) in enumerate(jobs.items()):
        log("%s ..." % TITLES[key][0])
        r = svc.project_compare(ref, hyps, progress=(lambda i, t, n=n: progress and progress(n * t + i, 4 * t)))
        out[key] = {"title": TITLES[key][0], "ref": r["ref_label"], "rows": r["rows"], "left_out": r.get("left_out", [])}
        for h, rows in r["clips"].items():
            for row in rows:
                per_clip.setdefault(row["clip"], {})["%s_vs_%s" % (h, ref)] = round(row["wer"], 4)
    originals = {"checked": 0, "short": [], "long": []}
    for p in svc.pairs:
        check = svc.length_check(p)
        if not check:
            continue
        originals["checked"] += 1
        row = per_clip.setdefault(p["label"], {})
        row["original_words"], row["reference_words"] = check["orig_words"], check["ref_words"]
        row["original_length"] = check["kind"] or "ok"
        if check["kind"]:
            originals[check["kind"]].append({"clip": p["label"], "name": p["name"], "orig_words": check["orig_words"], "ref_words": check["ref_words"]})
    for entry in out["t1"]["left_out"]:
        for h, wer in entry["raw_wer"].items():
            per_clip.setdefault(entry["clip"], {})["%s_vs_%s_left_out" % (h, ORIGINAL)] = wer
    out["originals"] = originals
    out["clips"] = [dict(clip=c, **v) for c, v in sorted(per_clip.items())]
    atomic_write(svc.ws.root / "tables.json", json.dumps(out))
    write_csvs(svc.ws, out)
    return out


def write_csvs(ws, tables):
    out = ws.root / "tables"
    out.mkdir(exist_ok=True)
    cols = ["name", "clips", "ref_words", "wer", "ci_low", "ci_high", "sub_pct", "del_pct", "ins_pct", "kappa", "mean_clip_wer", "misheard_words", "skipped_words", "invented_words", "error_words"]
    for key in ("t1", "t2", "t3", "t4"):
        with open(out / ("table_%s.csv" % key[1]), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["# " + tables[key]["title"]])
            if tables[key].get("left_out"):
                w.writerow(["# %d recording(s) left out because the original transcript is cut short or much longer than what was said (see per_clip.csv)" % len(tables[key]["left_out"])])
            w.writerow(cols)
            for r in tables[key]["rows"]:
                ci = r.get("ci") or [None, None]
                w.writerow([r["name"], r["clips"], r["ref_words"], _f(r["wer"]), _f(ci[0]), _f(ci[1]), _f(r["sub_pct"]), _f(r["del_pct"]),
                            _f(r["ins_pct"]), _f(r["kappa"]), _f(r["mean_clip_wer"]), r["S"], r["D"], r["I"], r["S"] + r["D"] + r["I"]])
    if tables.get("clips"):
        keys = sorted({k for c in tables["clips"] for k in c if k != "clip"})
        with open(out / "per_clip.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["clip"] + keys)
            w.writeheader()
            w.writerows(tables["clips"])


def _f(x):
    return "" if x is None else round(x, 4)
