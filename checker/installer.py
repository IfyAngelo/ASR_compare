"""Installs the packages a model needs, from the page, so that no commands have to be typed."""
import importlib
import subprocess
import sys

from .models import REGISTRY


def install_model(key, log=print, cancel=lambda: False, python=None):
    """Run pip for one model's packages in the same Python that runs this tool, and pass its output lines to ``log``.
    Returns (ok, message)."""
    if key not in REGISTRY:
        return False, "Unknown model"
    args = [python or sys.executable, "-m", "pip", "install", "-U"] + REGISTRY[key]["pip_args"]
    log("Installing for %s: %s" % (REGISTRY[key]["label"], " ".join(args[3:])))
    try:
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    except Exception as e:
        return False, "Could not start pip: %s" % e
    for line in p.stdout:
        line = line.strip()
        if line:
            log(line[:200])
        if cancel():
            p.terminate()
            return False, "Stopped"
    code = p.wait()
    importlib.invalidate_caches()
    if code != 0:
        return False, "pip finished with an error (code %d). The last lines above say why." % code
    return True, "Installed"
