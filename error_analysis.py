"""Error analysis of the speech models against the gold transcripts, from the command line.

    python error_analysis.py                          analyse the models in config.json and print the tables
    python error_analysis.py --models whisper-large-v3 parakeet-v3
    python error_analysis.py --run 4                  count a hallucination or missing stretch from 4 words (default 3)
    python error_analysis.py --out results            write the files in this folder instead of the workspace

Writes error_analysis.json and a folder error_analysis with one CSV file per table (by_rate, by_type, runs_per_hour, reconciliation, sharing_counts,
sharing_models, sharing_pairs, location, conditions, position, association), examples_all.csv (every error run with its time) and
recordings.csv (one row per recording). The same analysis is shown on the Results page of the tool.

Only recordings with a gold transcript and a result from every model analysed are used, so the models are compared on the same
recordings. The first run reads the audio of each recording; the features are cached in workspace/error_features.
"""
import argparse
import sys
from pathlib import Path

from checker.erroranalysis import DEFAULT_RUN, compute, format_text
from checker.models import REGISTRY
from checker.service import Service
from checker.store import Config, Workspace


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", help="model keys (default: the models requested in the tool)")
    ap.add_argument("--run", type=int, help="words in a row to count as a hallucination or a missing stretch")
    ap.add_argument("--out", help="folder for the output files (default: the workspace)")
    ap.add_argument("--config")
    args = ap.parse_args(argv)
    cfg = Config(args.config)
    ws = Workspace(cfg.resolve("workspace_dir"), cfg.resolve("gold_dir"))
    svc = Service(cfg, ws)
    models = args.models or ws.requested(cfg)
    unknown = [m for m in models if m not in REGISTRY]
    if unknown:
        print("Unknown model(s): %s. Known: %s" % (", ".join(unknown), ", ".join(REGISTRY)))
        return 2
    run = args.run or int(cfg.get("error_run_length", DEFAULT_RUN))
    last = [-1]

    def progress(i, n):
        if n and i * 10 // n != last[0]:
            last[0] = i * 10 // n
            print("  %d of %d recordings" % (i, n), flush=True)

    result = compute(svc, models, run=run, progress=progress, log=lambda m: print("  " + m), out_dir=args.out)
    if not result["tables"]:
        info = result["info"]
        print("Nothing to analyse yet: it needs recordings that have a gold transcript and a result from every model (%d with gold, %d lack a model result)."
              % (info["gold_recordings"], info["not_used_missing_model"]))
        return 1
    print(format_text(result))
    print("\nSaved in %s" % (Path(args.out) if args.out else ws.root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
