"""Hand-off to Google Colab, or to any computer with a graphics card.

    export_package()   writes a zip with the audio of the selected recordings, the code, the script that runs it, and a notebook
    import_results()   reads the results zip produced by the script and adds the results

No network connection is made by this tool; the two zip files are moved manually. Uploading recordings to Google Colab or Google Drive
copies them to Google's servers, which many data-sharing agreements and ethics approvals do not allow.
"""
import json
import re
import zipfile
from pathlib import Path

from .models import REGISTRY
from .store import ROOT

PACKAGE = "colab_package"

README = """ASR Compare: package for Google Colab
=====================================
This zip holds %(n)d recordings, the results that already exist for them (so they are not repeated), the code to transcribe what is missing, a script (colab_run.py) and a notebook.

1. Open https://colab.research.google.com and choose File > Upload notebook. Upload colab_package.ipynb from this zip.
2. Runtime > Change runtime type > choose a GPU.
3. Run the two code cells. The first asks for THIS zip; the second runs colab_run.py, which installs what the models need, transcribes every recording, and downloads results.zip.
   (Without the notebook: upload colab_run.py to Colab and run  %%run colab_run.py  in a cell.)
4. In ASR Compare press "Transcribe next 100", then "Import results from Colab", and choose results.zip.

Models that will run: %(models)s

DATA PROTECTION: uploading recordings to Colab copies them to Google's servers. Proceed only if the data-sharing agreement and
ethics approval allow it. If they do not, run run_models.py on a university computer or server instead.
"""


def notebook(models):
    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}
    cells = [
        code("""
from google.colab import files
up = files.upload()
zip_name = next(iter(up))
!unzip -q -o "{zip_name}"
%cd colab_package
"""),
        code("""
%run colab_run.py
"""),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def export_package(svc, pairs, out_path, model_keys):
    """Write the zip. Audio keeps its folder and file name so that results can be matched to recordings on import."""
    audio_root = svc.cfg.resolve("audio_dir")
    cfg = {"audio_dir": "data/audio", "transcript_dir": "data/transcripts", "workspace_dir": "workspace", "gold_dir": "gold_transcripts",
           "ignore_fillers": svc.cfg.get("ignore_fillers", True), "requested": list(model_keys), "keep_models_loaded": 0,
           "settings": {k: v for k, v in (svc.cfg.get("settings") or {}).items() if k != "device"}, "port": 8765}
    n = 0
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in pairs:
            src = Path(p["audio"])
            try:
                rel = src.relative_to(audio_root)
            except ValueError:
                rel = Path(src.name)
            z.write(src, "%s/data/audio/%s" % (PACKAGE, rel.as_posix()))
            n += 1
            for key in model_keys:
                f = svc.ws.model_path(key, p["id"])
                if f.exists() and not svc.ws.needs_run(key, p["id"]):
                    z.write(f, "%s/workspace/models/%s/%s.json" % (PACKAGE, key, p["id"]))
        z.writestr("%s/data/transcripts/README.txt" % PACKAGE, "Empty on purpose: the models only need the audio.\n")
        z.writestr("%s/config.json" % PACKAGE, json.dumps(cfg, indent=2))
        for f in sorted((ROOT / "checker").glob("*.py")):
            z.write(f, "%s/checker/%s" % (PACKAGE, f.name))
        z.write(ROOT / "run_models.py", "%s/run_models.py" % PACKAGE)
        z.write(ROOT / "colab_run.py", "%s/colab_run.py" % PACKAGE)
        z.write(ROOT / "colab_run.py", "colab_run.py")
        z.writestr("%s/README.txt" % PACKAGE, README % {"n": n, "models": ", ".join(REGISTRY[k]["label"] for k in model_keys)})
        z.writestr("%s/colab_package.ipynb" % PACKAGE, json.dumps(notebook(model_keys), indent=1))
        z.writestr("colab_package.ipynb", json.dumps(notebook(model_keys), indent=1))
    return n


RESULT = re.compile(r"^(?:.*/)?workspace/models/([A-Za-z0-9._-]+)/([^/\\]+)\.json$")


def import_results(svc, fileobj, overwrite=False):
    """Add the results from a results.zip. Only files that name a known model and a known recording are accepted, and each is
    written to the place this tool chooses (never to a path taken from the zip)."""
    out = {"imported": 0, "skipped_existing": 0, "invalid": 0, "unknown_recording": 0, "unknown_model": 0, "ids": []}
    with zipfile.ZipFile(fileobj) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            m = RESULT.match(info.filename.replace("\\", "/"))
            if not m:
                continue
            model, cid = m.group(1), m.group(2)
            if model not in REGISTRY:
                out["unknown_model"] += 1
                continue
            if cid not in svc.by_id:
                out["unknown_recording"] += 1
                continue
            try:
                data = json.loads(z.read(info).decode("utf-8"))
                if not isinstance(data.get("words"), list) or not all("w" in w and "start" in w for w in data["words"]):
                    raise ValueError("no words")
            except Exception:
                out["invalid"] += 1
                continue
            if not overwrite and not svc.ws.needs_run(model, cid):
                out["skipped_existing"] += 1
                continue
            svc.ws.save_model_result(model, cid, data)
            out["imported"] += 1
            if cid not in out["ids"]:
                out["ids"].append(cid)
    return out
