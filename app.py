"""ASR Compare: a local web application that shows the transcript of each speech model next to the original (silver) and gold transcripts, and compares any of them.

Usage: python app.py

Processing is local. The only network use is the one-time download of model files. Source transcripts are never modified.
"""
import csv
import io
import json
import tempfile
import time
import threading
import webbrowser
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory

from checker.colab import export_package, import_results
from checker.erroranalysis import compute as compute_errors, zip_csvs
from checker.installer import install_model
from checker.models import REGISTRY, available_backends
from checker.runner import release_models, run_models, status_matrix
from checker.version import VERSION
from checker.service import CONSENSUS_ALL, CONSENSUS_MODELS, GOLD, ORIGINAL, Service, label_of
from checker.store import Config, Workspace
from checker.tables import compute_tables

cfg = Config()
ws = Workspace(cfg.resolve("workspace_dir"), cfg.resolve("gold_dir"))
svc = Service(cfg, ws)

_job = {"running": False, "kind": "", "current": "", "done": 0, "total": 0, "message": "", "errors": [], "cancel": False, "log": []}
_result = {"project": None}
_lock = threading.Lock()


def nothing_left(gold_only):
    who = "that has a gold transcript " if gold_only else ""
    return "Every recording %shas already been transcribed by one of these models, or is waiting for results from Colab." % who


def create_app():
    app = Flask(__name__, static_folder="static", static_url_path="/static")
    app.config["JSON_SORT_KEYS"] = False

    def pair_or_404(cid):
        p = svc.by_id.get(cid)
        if p is None:
            abort(404, "Unknown recording")
        return p

    def body():
        return request.get_json(silent=True) or {}

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.get("/api/state")
    def state():
        back = available_backends()
        counts = status_matrix(ws, svc.pairs, list(REGISTRY))
        requested = ws.requested(cfg)
        return jsonify({
            "n_clips": len(svc.pairs), "unmatched": len(svc.unmatched), "audio_dir": str(cfg.resolve("audio_dir")),
            "transcript_dir": str(cfg.resolve("transcript_dir")), "gold_dir": str(cfg.resolve("gold_dir")),
            "version": VERSION, "gold": svc.gold_count(), "pending": svc.pending_count(requested), "counts": svc.batch_counts(requested), "waiting": [{"id": b["id"], "created": b.get("created", ""), "count": len(b["waiting"]), "of": len(b["clips"])} for b in ws.waiting_batches()], "gold_pending": svc.pending_count(requested, gold_only=True),
            "requested": requested,
            "models": [{"key": k, "label": REGISTRY[k]["label"], "short": REGISTRY[k]["short"], "color": REGISTRY[k]["color"], "repo": REGISTRY[k]["repo"],
                        "optional": k not in requested, "available": back[k]["ok"], "install": back[k]["install"], "count": counts[k],
                        "download": REGISTRY[k].get("download", ""), "smaller": REGISTRY[k].get("smaller", "")}
                       for k in requested + [x for x in REGISTRY if x not in requested]],
            "job": _job_public()})

    @app.get("/api/clips")
    def clips():
        return jsonify(svc.clip_list())

    @app.post("/api/rescan")
    def rescan():
        return jsonify({"n_clips": svc.scan()})

    @app.get("/api/clip/<cid>/audio")
    def audio(cid):
        return send_file(svc.playback_file(pair_or_404(cid)), conditional=True)

    @app.post("/api/clip/<cid>/review")
    def review(cid):
        b = body()
        return jsonify(svc.review(pair_or_404(cid), b.get("weights"), b.get("thresholds")))

    @app.post("/api/clip/<cid>/compare")
    def compare(cid):
        b = body()
        try:
            return jsonify(svc.compare(pair_or_404(cid), b.get("a"), b.get("b"), b.get("weights")))
        except KeyError as e:
            return jsonify({"error": str(e.args[0])}), 400

    @app.post("/api/clip/<cid>/reference")
    def reference(cid):
        b = body()
        try:
            return jsonify(svc.reference_table(pair_or_404(cid), b.get("ref"), b.get("weights")))
        except KeyError as e:
            return jsonify({"error": str(e.args[0])}), 400

    @app.post("/api/clip/<cid>/matrix")
    def matrix(cid):
        return jsonify(svc.matrix(pair_or_404(cid), body().get("weights")))

    def start(kind, total, target, *args):
        with _lock:
            if _job["running"]:
                return False
            _job.update(running=True, kind=kind, cancel=False, done=0, total=total, current="", message="", errors=[], log=[])
        threading.Thread(target=target, args=args, daemon=True).start()
        return True

    @app.post("/api/run")
    def run():
        b = body()
        models = [m for m in (b.get("models") or []) if m in REGISTRY]
        ids = b.get("ids") or []
        if b.get("next"):
            pairs = svc.next_pending(max(1, min(int(b["next"]), 5000)), models, gold_only=bool(b.get("gold_only")), finish_partial=bool(b.get("finish_partial")))
            if not pairs:
                return jsonify({"error": nothing_left(bool(b.get("gold_only")))}), 400
        else:
            pairs = [svc.by_id[i] for i in ids if i in svc.by_id] if ids else list(svc.pairs)
        if not models or not pairs:
            return jsonify({"error": "Choose at least one model and one recording."}), 400
        if not start("models", len(models) * len(pairs), _run_job, models, pairs, bool(b.get("redo"))):
            return jsonify({"error": "A job is already running."}), 409
        return jsonify({"started": len(pairs), "gold": sum(1 for p in pairs if svc.has_gold(p))})

    @app.get("/api/colab/export")
    def colab_export():
        n = max(1, min(int(request.args.get("n", 100)), 500))
        models = ws.requested(cfg)
        gold_only = request.args.get("gold_only") == "1"
        again = request.args.get("batch")
        if again:
            found = [b for b in ws.waiting_batches() if str(b["id"]) == again]
            if not found:
                return jsonify({"error": "That package is no longer waiting for results."}), 404
            pairs = [svc.by_id[c] for c in found[0]["waiting"] if c in svc.by_id]
            models = found[0]["models"]
        else:
            pairs = svc.next_pending(n, models, gold_only=gold_only, finish_partial=request.args.get("finish_partial") == "1")
        if not pairs:
            return jsonify({"error": nothing_left(gold_only)}), 400
        if request.args.get("check"):
            size = sum(Path(p["audio"]).stat().st_size for p in pairs) + 300000
            return jsonify({"count": len(pairs), "gold": sum(1 for p in pairs if svc.has_gold(p)), "mb": round(size / 1e6, 1)})
        out = Path(tempfile.gettempdir()) / "asr_compare_colab_package.zip"
        export_package(svc, pairs, out, models)
        if not again:
            ws.add_waiting([p["id"] for p in pairs], models, time.strftime("%Y-%m-%d %H:%M"))
        return send_file(str(out), as_attachment=True, download_name="asr_compare_colab_next%d.zip" % len(pairs))

    @app.get("/api/next/preview")
    def next_preview():
        n = max(1, min(int(request.args.get("n", 100)), 5000))
        models = ws.requested(cfg)
        gold_only = request.args.get("gold_only") == "1"
        pairs = svc.next_pending(n, models, gold_only=gold_only, finish_partial=request.args.get("finish_partial") == "1")
        gold = sum(1 for p in pairs if svc.has_gold(p))
        return jsonify({"count": len(pairs), "gold": gold, "others": len(pairs) - gold, "gold_left": max(0, svc.pending_count(models, gold_only=True) - gold)})

    @app.post("/api/colab/release")
    def colab_release():
        number = body().get("batch")
        return jsonify({"released": ws.release_waiting(int(number) if number not in (None, "") else None)})

    @app.post("/api/colab/import")
    def colab_import():
        f = request.files.get("file")
        if f is None:
            return jsonify({"error": "Choose the results.zip file produced by Colab."}), 400
        try:
            res = import_results(svc, f.stream, overwrite=request.form.get("overwrite") == "1")
        except Exception as e:
            return jsonify({"error": "That is not a results zip (%s)." % str(e)[:80]}), 400
        svc.refresh_summaries([svc.by_id[i] for i in res.pop("ids") if i in svc.by_id])
        return jsonify(res)

    @app.post("/api/requested")
    def requested():
        """Replace one of the requested models by another (for example Qwen3-ASR 1.7B for 0.6B)."""
        b = body()
        old, new = b.get("replace"), b.get("with")
        cur = ws.requested(cfg)
        if new not in REGISTRY or old not in cur:
            return jsonify({"error": "Unknown model."}), 400
        ws.set_requested([new if k == old else k for k in cur])
        return jsonify({"requested": ws.requested(cfg)})

    @app.post("/api/release")
    def release():
        return jsonify({"released": release_models()})

    @app.post("/api/install")
    def install():
        key = body().get("model")
        if key not in REGISTRY:
            return jsonify({"error": "Unknown model."}), 400
        if not start("install", 1, _install_job, key):
            return jsonify({"error": "A job is already running."}), 409
        return jsonify({"started": True})

    @app.post("/api/tables/recalculate")
    def recalc():
        if not start("tables", len(svc.pairs), _tables_job):
            return jsonify({"error": "A job is already running."}), 409
        return jsonify({"started": True})

    @app.post("/api/project_compare")
    def project_compare():
        b = body()
        ref, hyps = b.get("ref"), [h for h in (b.get("hyps") or []) if h]
        valid = set(REGISTRY) | {ORIGINAL, GOLD, CONSENSUS_MODELS, CONSENSUS_ALL}
        if ref not in valid or not hyps or any(h not in valid for h in hyps):
            return jsonify({"error": "Choose what to compare."}), 400
        if not start("compare", len(svc.pairs), _compare_job, ref, hyps):
            return jsonify({"error": "A job is already running."}), 409
        return jsonify({"started": True})

    @app.get("/api/project_compare/result")
    def project_result():
        return jsonify(_result["project"] or {})

    @app.post("/api/cancel")
    def cancel():
        _job["cancel"] = True
        return jsonify({"ok": True})

    @app.get("/api/progress")
    def progress():
        return jsonify(_job_public())

    @app.get("/api/tables")
    def tables():
        f = ws.root / "tables.json"
        if not f.exists():
            return jsonify({"stale": True})
        data = json.loads(f.read_text(encoding="utf-8"))
        data["stale"] = data.get("version") != VERSION or svc.inputs_changed_since(f.stat().st_mtime)
        return jsonify(data)

    def error_settings():
        return {"run": int(cfg.get("error_run_length", 3)), "models": ws.requested(cfg)}

    @app.get("/api/errors")
    def errors():
        f = ws.root / "error_analysis.json"
        if not f.exists():
            return jsonify({"stale": True})
        data = json.loads(f.read_text(encoding="utf-8"))
        data["stale"] = data.get("version") != VERSION or data.get("settings") != error_settings() or svc.inputs_changed_since(f.stat().st_mtime)
        return jsonify(data)

    @app.post("/api/errors/recalculate")
    def errors_recalc():
        if not start("errors", len(svc.pairs), _errors_job):
            return jsonify({"error": "A job is already running."}), 409
        return jsonify({"started": True})

    @app.get("/api/errors.zip")
    def errors_zip():
        folder = ws.root / "error_analysis"
        if not folder.exists():
            abort(404)
        return Response(zip_csvs(folder), mimetype="application/zip", headers={"Content-Disposition": "attachment; filename=error_analysis_csv.zip"})

    @app.get("/api/tables.csv")
    def tables_csv():
        f = ws.root / "tables.json"
        if not f.exists():
            abort(404)
        t = json.loads(f.read_text(encoding="utf-8"))
        out = io.StringIO()
        w = csv.writer(out)
        for key in ("t1", "t2", "t3", "t4"):
            w.writerow([t[key]["title"]])
            w.writerow(["name", "recordings", "ref_words", "wer", "ci_low", "ci_high", "substituted", "missing", "extra", "kappa"])
            for r in t[key]["rows"]:
                ci = r.get("ci") or ["", ""]
                w.writerow([r["name"], r["clips"], r["ref_words"], r["wer"], ci[0], ci[1], r["sub_pct"], r["del_pct"], r["ins_pct"], r["kappa"]])
            w.writerow([])
        return Response("\ufeff" + out.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=results_tables.csv"})

    @app.get("/api/project_compare/csv")
    def project_csv():
        r = _result["project"]
        if not r:
            abort(404)
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["reference", "compared", "recording", "reference_words", "wer", "substituted", "missing", "extra", "kappa"])
        for h, rows in r["clips"].items():
            for c in rows:
                w.writerow([r["ref_label"], label_of(h), c["clip"], c["n_ref"], round(c["wer"], 4), c["S"], c["D"], c["I"], c["kappa"]])
        return Response("\ufeff" + out.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=comparison.csv"})

    @app.get("/api/export.csv")
    def export():
        out = io.StringIO()
        w = csv.writer(out)
        w.writerow(["recording", "has_original", "has_gold", "models", "agreement", "red_words", "amber_words"])
        for c in svc.clip_list():
            w.writerow([c["label"], c["has_original"], c["has_gold"], " ".join(c["models"]), c["agreement"], c["red"], c["amber"]])
        return Response("\ufeff" + out.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=recordings.csv"})

    return app


def _job_public():
    j = dict(_job)
    j["log"] = j["log"][-12:]
    return j


def _run_job(models, pairs, redo):
    def log(msg):
        _job["log"].append(msg)
        _job["message"] = msg

    def prog(key, i, n, p):
        _job["current"] = "%s: %s" % (REGISTRY[key]["short"], p["label"])
        _job["done"] = min(_job["total"], _job["done"] + 1)

    try:
        out = run_models(cfg, ws, pairs, models, redo=redo, progress=prog, cancel=lambda: _job["cancel"], log=log)
        _job["errors"] = ["%s %s: %s" % (REGISTRY[m]["short"], c, msg) for m, c, msg in out["failed"]]
        svc.refresh_summaries(pairs)
    except Exception as e:
        _job["errors"] = [str(e)]
    finally:
        _job["running"] = False
        _job["current"] = ""


def _install_job(key):
    def log(msg):
        _job["log"].append(msg)
        _job["message"] = msg
        _job["current"] = REGISTRY[key]["short"]

    try:
        ok, msg = install_model(key, log=log, cancel=lambda: _job["cancel"])
        _job["done"] = 1
        if not ok:
            _job["errors"] = ["%s: %s" % (REGISTRY[key]["label"], msg)]
    except Exception as e:
        _job["errors"] = [str(e)]
    finally:
        _job["running"] = False


def _errors_job():
    try:
        compute_errors(svc, ws.requested(cfg), run=int(cfg.get("error_run_length", 3)), progress=lambda i, n: _job.update(done=i, total=n), log=lambda m: _job.update(message=m))
    except Exception as e:
        _job["errors"] = [str(e)]
    finally:
        _job["running"] = False


def _tables_job():
    try:
        compute_tables(svc, progress=lambda i, n: _job.update(done=i, total=n), log=lambda m: _job.update(message=m))
    except Exception as e:
        _job["errors"] = [str(e)]
    finally:
        _job["running"] = False


def _compare_job(ref, hyps):
    try:
        _result["project"] = svc.project_compare(ref, hyps, progress=lambda i, n: _job.update(done=i, total=n))
    except Exception as e:
        _job["errors"] = [str(e)]
    finally:
        _job["running"] = False


app = create_app()

if __name__ == "__main__":
    host, port = cfg["host"], int(cfg["port"])
    url = "http://%s:%d" % (host, port)
    print("ASR Compare is running at %s  (press Ctrl+C to stop)" % url)
    print("Audio:       %s" % cfg.resolve("audio_dir"))
    print("Transcripts: %s" % cfg.resolve("transcript_dir"))
    print("Gold transcripts are read from: %s" % cfg.resolve("gold_dir"))
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, debug=False, threaded=True)
