"""Calculates the result tables for the whole project.

    python make_tables.py              writes workspace/tables.json and workspace/tables/*.csv
    python make_tables.py --summaries  also builds the agreement summary of every recording, so that the clip list can be sorted
                                       by disagreement (slower with thousands of recordings)
"""
import argparse

from checker.service import Service
from checker.store import Config, Workspace
from checker.tables import compute_tables


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summaries", action="store_true")
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = Config(args.config)
    ws = Workspace(cfg.resolve("workspace_dir"), cfg.resolve("gold_dir"))
    svc = Service(cfg, ws)
    if args.summaries:
        n = 0
        for p in svc.pairs:
            if len(svc.source_keys(p)) >= 2:
                svc.review(p)
                n += 1
        print("Summaries built for %d recording(s)." % n)
    t = compute_tables(svc)
    for key in ("t1", "t2", "t3", "t4"):
        print("\n" + t[key]["title"])
        for r in t[key]["rows"]:
            ci = r.get("ci")
            print("  %-36s clips %4d  words %6d  WER %5.1f%%%s  S %.1f%% D %.1f%% I %.1f%%  kappa %s" % (
                r["name"], r["clips"], r["ref_words"], 100 * r["wer"], (" [%.1f-%.1f]" % (100 * ci[0], 100 * ci[1])) if ci else "",
                100 * r["sub_pct"], 100 * r["del_pct"], 100 * r["ins_pct"], "%.2f" % r["kappa"] if r["kappa"] is not None else "-"))
    print("\nSaved in %s" % (ws.root / "tables"))


if __name__ == "__main__":
    main()
