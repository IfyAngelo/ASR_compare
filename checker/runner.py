"""Runs the models on the recordings and saves one result file per model per recording.
The run can be stopped and restarted: recordings with an up-to-date result are skipped.
"""
import json
import time
import traceback

from .audio import load_audio
from .models import gpu_library_hint, REGISTRY, make_backend, transcribe_file


def status_matrix(ws, pairs, model_keys):
    """How many recordings have a result from each model."""
    return {k: sum(1 for p in pairs if ws.model_path(k, p["id"]).exists()) for k in model_keys}


_LOADED = {}


def release_models():
    """Free the memory used by models that were kept loaded. Returns how many were released."""
    n = len(_LOADED)
    for b in list(_LOADED.values()):
        b.close()
    _LOADED.clear()
    return n


def get_backend(key, settings, keep, log=print):
    """A loaded model. Models are downloaded once (cached on disk); up to ``keep`` stay loaded in memory so that the next
    recording does not wait for a load.
    """
    sig = (key, json.dumps(settings, sort_keys=True, default=str))
    if keep > 0 and sig in _LOADED:
        b = _LOADED.pop(sig)
        _LOADED[sig] = b
        log("%s: already loaded, no waiting." % REGISTRY[key]["label"])
        return b
    b = make_backend(key, settings)
    b.load()
    if keep > 0:
        _LOADED[sig] = b
        while len(_LOADED) > keep:
            old = next(iter(_LOADED))
            _LOADED.pop(old).close()
    return b


def run_models(cfg, ws, pairs, model_keys, redo=False, progress=None, cancel=None, log=print, keep_loaded=None):
    """Run the chosen models on the given recordings (pairs). Returns {"done": n, "failed": [(model, clip, message)]}.

    One model is loaded at a time, used on every recording that still needs it, then released, so a small computer
    or a single GPU can run all of them one after another.
    """
    settings = cfg.model_settings()
    keep = int(cfg.get("keep_models_loaded", 0)) if keep_loaded is None else int(keep_loaded)
    summary = {"done": 0, "skipped": 0, "failed": []}
    for key in model_keys:
        if key not in REGISTRY:
            raise KeyError("Unknown model %r. Choose from: %s" % (key, ", ".join(REGISTRY)))
        todo = [p for p in pairs if redo or ws.needs_run(key, p["id"])]
        summary["skipped"] += len(pairs) - len(todo)
        if not todo:
            log("%s: nothing to do (all %d recordings already have a result)" % (REGISTRY[key]["label"], len(pairs)))
            continue
        log("%s: loading the model (the first time this downloads it, which can take a while; after that it is read from disk) ..." % REGISTRY[key]["label"])
        try:
            backend = get_backend(key, settings, keep, log)
        except Exception as e:
            msg = str(e)
            log("  could not load %s: %s" % (REGISTRY[key]["label"], msg))
            summary["failed"].append((key, "(load)", msg))
            continue
        log("  loaded on %s. Transcribing %d recording(s)." % (getattr(backend, "device", "?"), len(todo)))
        t0, audio_done = time.time(), 0.0
        try:
            for i, p in enumerate(todo):
                if cancel and cancel():
                    log("  stopped.")
                    return summary
                try:
                    audio = load_audio(p["audio"])
                    r = transcribe_file(backend, audio)
                    r["clip"] = p["label"]
                    ws.save_model_result(key, p["id"], r)
                    summary["done"] += 1
                    audio_done += r["duration"]
                    flag = "  (%d warning%s)" % (len(r["warnings"]), "" if len(r["warnings"]) == 1 else "s") if r["warnings"] else ""
                    el = time.time() - t0
                    eta = el / (i + 1) * (len(todo) - i - 1)
                    log("  [%d/%d] %s  %.0fs audio in %.0fs, %d words%s  (about %.0f min left)"
                        % (i + 1, len(todo), p["label"], r["duration"], r["seconds"], len(r["words"]), flag, eta / 60))
                except Exception as e:
                    why = str(e) + (gpu_library_hint(str(e)) if REGISTRY[key]["backend"] == "whisper" else "")
                    summary["failed"].append((key, p["label"], why))
                    log("  [%d/%d] %s FAILED: %s" % (i + 1, len(todo), p["label"], why))
                    with open(ws.root / "logs" / "errors.log", "a", encoding="utf-8") as f:
                        f.write("%s %s %s\n%s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), key, p["label"], traceback.format_exc()))
                if progress:
                    progress(key, i + 1, len(todo), p)
        finally:
            if keep <= 0:
                backend.close()
    return summary
