"""Runs the speech models on the recordings.

    python run_models.py --check                       installed models, and whether a graphics card is available
    python run_models.py --status                      which recordings already have a result from which model
    python run_models.py                               run every model on every recording (finished ones are skipped)
    python run_models.py --models parakeet-v3 qwen3-asr-1.7b
    python run_models.py --clip 11803 --clip 11795     only recordings whose name contains these
    python run_models.py --limit 20                    only the first 20 recordings
    python run_models.py --redo                        run again even if a result exists

The run can be stopped at any time (Ctrl+C) and started again. It works on Google Colab and on a server.
"""
import argparse
import sys

from checker.models import REGISTRY, available_backends, cuda_available
from checker.runner import run_models, status_matrix
from checker.service import Service
from checker.store import Config, Workspace


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", help="which models (default: the ones the page asks for). Choices: " + ", ".join(REGISTRY))
    ap.add_argument("--clip", action="append", help="only recordings whose name contains this (repeat for several)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--config", help="path to a config.json (default: the one next to this script)")
    ap.add_argument("--audio-dir"); ap.add_argument("--transcript-dir"); ap.add_argument("--workspace-dir")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--whisper-model", help="faster-whisper model name (default large-v3)")
    args = ap.parse_args()

    cfg = Config(args.config)
    for k, v in (("audio_dir", args.audio_dir), ("transcript_dir", args.transcript_dir), ("workspace_dir", args.workspace_dir)):
        if v:
            cfg[k] = v
    cfg.setdefault("settings", {})
    if args.device:
        cfg["settings"]["device"] = args.device
    if args.whisper_model:
        cfg["settings"]["whisper_model"] = args.whisper_model

    if args.check:
        print("Graphics card (CUDA) available: %s" % ("yes" if cuda_available() else "no (everything will run on the processor, which is slow for Whisper large-v3 and Qwen3-ASR)"))
        print("Checking that each model's packages really load (this takes a few seconds) ...")
        for k, v in available_backends(deep=True).items():
            if v["ok"]:
                msg = "ready"
            elif v.get("error"):
                msg = ("INSTALLED BUT CANNOT BE LOADED: %s\n%s Try: Runtime, Restart session, then run this cell again. If it persists: %s" % (v["error"], " " * 21, v["install"]))
            else:
                msg = "not installed. To install: " + v["install"]
            print("  %-22s %s" % (REGISTRY[k]["label"], msg))
        return

    ws = Workspace(cfg.resolve("workspace_dir"), cfg.resolve("gold_dir"))
    svc = Service(cfg, ws)
    pairs = svc.pairs
    if args.clip:
        want = [c.lower() for c in args.clip]
        pairs = [p for p in pairs if any(w == p["label"].lower() or w in p["name"].lower() for w in want)]
    if args.limit:
        pairs = pairs[: args.limit]
    models = args.models or ws.requested(cfg)
    if not pairs:
        print("No audio files found in %s" % cfg.resolve("audio_dir"))
        return
    if args.status:
        print("%d recordings" % len(pairs))
        for k, n in status_matrix(ws, pairs, models).items():
            print("  %-22s %d done, %d to do" % (REGISTRY[k]["label"], n, len(pairs) - n))
        return
    print("%d recording(s), models: %s" % (len(pairs), ", ".join(models)))
    out = run_models(cfg, ws, pairs, models, redo=args.redo, keep_loaded=0)
    print("\nFinished. %d result(s) written, %d already existed, %d failed." % (out["done"], out["skipped"], len(out["failed"])))
    for m, c, msg in out["failed"]:
        print("  FAILED %s %s: %s" % (m, c, msg))
    if out["failed"]:
        print("Details are in %s" % (ws.root / "logs" / "errors.log"))
        sys.exit(1)


if __name__ == "__main__":
    main()
