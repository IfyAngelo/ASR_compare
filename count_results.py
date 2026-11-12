"""Counts the recordings that have model results. Read-only.

    python count_results.py          the counts, then a list of every recording with at least one model result
    python count_results.py --short  only the counts

The "Compared" filter in the page counts every recording with a result from at least one model. Results are never deleted by a new run,
so the number covers all earlier batches and single-recording checks (a recording in two batches counts once).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main(short=False):
    from checker.models import REGISTRY
    from checker.service import Service
    from checker.store import Config, Workspace
    cfg = Config()
    ws = Workspace(cfg.resolve("workspace_dir"), cfg.resolve("gold_dir"))
    svc = Service(cfg, ws)
    requested = ws.requested(cfg)
    rows = []
    for p in svc.natural_order():
        have = ws.present_models(p["id"])
        if not have:
            continue
        rows.append({"name": p["name"], "have": have, "gold": ws.gold_path(p).exists(),
                     "all": all(k in have for k in requested)})
    gold_total = sum(1 for p in svc.pairs if ws.gold_path(p).exists())
    gold_with = sum(1 for r in rows if r["gold"])
    print("Recordings found: %d" % len(svc.pairs))
    print("Recordings with a result from at least one model (what the page's 'Compared' filter shows): %d" % len(rows))
    print("   of those, with a gold transcript: %d    without it: %d" % (gold_with, len(rows) - gold_with))
    print("   with a result from ALL of %s: %d" % (", ".join(REGISTRY[k]["short"] for k in requested), sum(1 for r in rows if r["all"])))
    print("Gold transcripts: %d in total, %d of them have model results, %d still have none." % (gold_total, gold_with, gold_total - gold_with))
    print("Results per model: " + ", ".join("%s %d" % (REGISTRY[k]["short"], sum(1 for r in rows if k in r["have"])) for k in requested))
    if short:
        return
    print("\nEvery recording with results (G = has a gold transcript, * = a result from all models):")
    for r in rows:
        print("  %s%s  %-60s %s" % ("G" if r["gold"] else " ", "*" if r["all"] else " ", r["name"][:60], ", ".join(REGISTRY[k]["short"] for k in r["have"])))


if __name__ == "__main__":
    main("--short" in sys.argv[1:])
