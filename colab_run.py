"""Runs the speech models on a package made by ASR Compare and packs the results to bring back.

Google Colab:
    1. Runtime, Change runtime type, GPU.
    2. Upload this file, or use the notebook included in the package.
    3. Run in a cell:  %run colab_run.py   and choose the package zip when asked.
    results.zip is downloaded when the models have finished.

Any other computer with a graphics card:
    python colab_run.py --zip asr_compare_colab_next100.zip

Options:
    --zip PATH       package zip (default: the newest asr_compare_colab*.zip, otherwise it is requested)
    --models A B     only these models (default: the models listed in the package)
    --check          only check that the models load and that a graphics card is visible
    --skip-install   do not install packages
    --allow-cpu      run without a graphics card (slow)
"""
import argparse
import glob
import importlib
import importlib.util
import os
import subprocess
import sys
import zipfile

PACKAGE = "colab_package"
NOTICE = (
    "Uploading recordings to Google Colab copies them to Google's servers. Proceed only if the data-sharing agreement\n"
    "and ethics approval allow it. After the results are downloaded, use Runtime, Disconnect and delete runtime."
)
class PackageError(Exception):
    pass


NO_GPU = "No graphics card is visible. Use Runtime, Change runtime type, choose a GPU, Save, and run this again (or pass --allow-cpu)."


def say(message=""):
    print(message, flush=True)


def in_colab():
    if "google.colab" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("google.colab") is not None
    except (ImportError, ValueError):
        return False


def graphics_card():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
    except Exception:
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def package_folder(start="."):
    """The unpacked package: the folder that holds run_models.py and the audio, here or one level down."""
    for here in (start, os.path.join(start, PACKAGE)):
        if os.path.isfile(os.path.join(here, "run_models.py")) and os.path.isdir(os.path.join(here, "data", "audio")):
            return os.path.abspath(here)
    return None


def find_zip(explicit=None, search=("/content", ".")):
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    found = []
    for folder in search:
        found += glob.glob(os.path.join(folder, "asr_compare_colab*.zip"))
    return max(found, key=os.path.getmtime) if found else None


def ask_for_zip():
    if not in_colab():
        return None
    from google.colab import files
    uploaded = files.upload()
    names = [n for n in uploaded if n.lower().endswith(".zip")]
    return names[0] if names else None


def unpack(zip_path, destination="."):
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        if not any(n.endswith("run_models.py") for n in names):
            raise PackageError("%s is not a package made by ASR Compare (run_models.py is not inside it)." % zip_path)
        z.extractall(destination)
    folder = package_folder(destination)
    if folder is None:
        raise PackageError("The package was unpacked but its recordings were not found.")
    return folder


def pip(*packages, required=True):
    code = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages]).returncode
    if code and required:
        raise PackageError("Could not install: %s" % " ".join(packages))
    return code == 0


def install():
    say("Installing what the models need (a few minutes the first time) ...")
    pip("numpy", "av", "python-docx", "faster-whisper", "onnx-asr[cpu,hub]")
    if not pip("qwen-asr", required=False):
        say("Qwen3-ASR could not be installed here. The other models will still run.")
    if not pip("nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*", required=False):
        say("The CUDA 12 libraries could not be installed. If Whisper then fails on the graphics card, that is the reason.")
    importlib.invalidate_caches()


def runtime_environment():
    """NVIDIA libraries must be visible before the model program starts, so they are added to the environment it is started with."""
    env = dict(os.environ)
    env.pop("ASR_COMPARE_CONFIG", None)
    folders = []
    for name in ("nvidia.cublas.lib", "nvidia.cudnn.lib"):
        try:
            spec = importlib.util.find_spec(name)
        except Exception:
            spec = None
        if spec and spec.submodule_search_locations:
            folders += list(spec.submodule_search_locations)
    if folders:
        env["LD_LIBRARY_PATH"] = ":".join(folders + [env.get("LD_LIBRARY_PATH", "")])
    return env


def stream(command, folder, env):
    process = subprocess.Popen(command, cwd=folder, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in process.stdout:
        print(line, end="", flush=True)
    return process.wait()


def pack_results(folder, destination=None):
    """Zip workspace/models, the only part ASR Compare needs back, with the paths it expects."""
    models = os.path.join(folder, "workspace", "models")
    destination = destination or os.path.join(folder, "results.zip")
    count = 0
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, names in os.walk(models):
            for name in sorted(names):
                if name.endswith(".json"):
                    full = os.path.join(root, name)
                    z.write(full, os.path.relpath(full, folder).replace(os.sep, "/"))
                    count += 1
    return destination, count


def deliver(path):
    if in_colab():
        from google.colab import files
        files.download(path)
        say("results.zip is downloading. Keep it; then choose Runtime, Disconnect and delete runtime.")
    else:
        say("The results are in %s" % path)


def main(argv=None):
    try:
        return run(argv)
    except PackageError as problem:
        say(str(problem))
        return 2


def run(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--skip-install", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args(argv if argv is not None else sys.argv[1:])

    say(NOTICE)
    say()
    card = graphics_card()
    say("Graphics card: %s" % (card or "none"))
    if not card and not args.allow_cpu:
        say(NO_GPU)
        return 2

    folder = package_folder()
    if folder is None:
        zip_path = find_zip(args.zip)
        if zip_path is None and not args.zip:
            say("Choose the package zip downloaded from ASR Compare.")
            zip_path = ask_for_zip()
        if zip_path is None:
            say("No package zip was found. Download one in ASR Compare (Transcribe next 100) and try again.")
            return 2
        say("Unpacking %s ..." % zip_path)
        folder = unpack(zip_path)
    say("Package folder: %s" % folder)
    audio = sum(len(files) for _, _, files in os.walk(os.path.join(folder, "data", "audio")))
    say("Recordings in the package: %d" % audio)

    if not args.skip_install:
        install()
    env = runtime_environment()

    say("\nChecking that each model loads ...")
    stream([sys.executable, "run_models.py", "--check"], folder, env)
    if args.check:
        return 0

    say("\nTranscribing. This can take a long time; recordings that are finished are kept if it is stopped and run again.\n")
    command = [sys.executable, "run_models.py"] + (["--models", *args.models] if args.models else [])
    code = stream(command, folder, env)

    path, count = pack_results(folder)
    say("\nPacked %d result file(s) into %s" % (count, path))
    if code:
        say("Some models failed (see the lines above). What finished is in the results and can be imported.")
    if count:
        deliver(path)
    return 1 if code and not count else 0


if __name__ == "__main__":
    status = main()
    if status and not in_colab():
        sys.exit(status)
