import contextlib
import io
import os
import subprocess
import sys
import tempfile
import types
import unittest
import wave
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import colab_run
from checker.colab import RESULT, import_results
from checker.service import Service
from checker.store import Config, Workspace

STUB = """import json, os, sys
if "--check" in sys.argv:
    print("  Parakeet TDT 0.6B v3   ready")
    sys.exit(0)
folder = os.path.join("workspace", "models", "parakeet-v3")
os.makedirs(folder, exist_ok=True)
for root, _, files in os.walk(os.path.join("data", "audio")):
    for name in sorted(files):
        record = {"model": "parakeet-v3", "words": [{"w": "hello", "start": 0.0, "end": 0.3, "p": 0.9}], "duration": 1.0, "warnings": [], "timed": True}
        json.dump(record, open(os.path.join(folder, os.path.splitext(name)[0] + ".json"), "w"))
        if "--stop-after-one" in open("mode.txt").read():
            sys.exit(1)
print("Finished.")
"""


def make_wav(path, seconds=1.0):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000)
        f.writeframes(np.random.default_rng(0).normal(0, 3000, int(16000 * seconds)).astype("<i2").tobytes())


def run_quietly(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = colab_run.main(argv)
    return code, out.getvalue()


class InAFolder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def package(self, names=("rec_a", "rec_b"), stub=STUB, zip_name="asr_compare_colab_next2.zip", mode=""):
        with zipfile.ZipFile(zip_name, "w") as z:
            for n in names:
                z.writestr("colab_package/data/audio/%s.wav" % n, b"RIFF")
            z.writestr("colab_package/run_models.py", stub)
            z.writestr("colab_package/mode.txt", mode)
        return zip_name


class TestFindingAndUnpacking(InAFolder):
    def test_the_package_folder_is_found_here_or_one_level_down(self):
        self.assertIsNone(colab_run.package_folder("."))
        self.package()
        zipfile.ZipFile("asr_compare_colab_next2.zip").extractall(".")
        self.assertEqual(colab_run.package_folder("."), os.path.abspath("colab_package"))
        self.assertEqual(colab_run.package_folder("colab_package"), os.path.abspath("colab_package"))

    def test_the_newest_package_zip_is_used(self):
        old = self.package(zip_name="asr_compare_colab_next1.zip")
        new = self.package(zip_name="asr_compare_colab_next2.zip")
        os.utime(old, (1, 1))
        self.assertEqual(colab_run.find_zip(None, search=(".",)), os.path.join(".", new))
        self.assertIsNone(colab_run.find_zip("missing.zip"))
        self.assertEqual(colab_run.find_zip(old), old)

    def test_a_zip_that_is_not_a_package_is_refused_with_a_plain_message(self):
        with zipfile.ZipFile("other.zip", "w") as z:
            z.writestr("notes.txt", "x")
        with self.assertRaises(colab_run.PackageError):
            colab_run.unpack("other.zip")
        code, text = run_quietly(["--zip", "other.zip", "--skip-install", "--allow-cpu"])
        self.assertEqual(code, 2)
        self.assertIn("is not a package made by ASR Compare", text)


class TestTheWholeRun(InAFolder):
    def test_it_unpacks_runs_every_recording_and_packs_results_the_tool_can_import(self):
        self.package()
        code, text = run_quietly(["--zip", "asr_compare_colab_next2.zip", "--skip-install", "--allow-cpu"])
        self.assertEqual(code, 0, text)
        self.assertIn("copies them to Google's servers", text)
        self.assertIn("Recordings in the package: 2", text)
        self.assertIn("Packed 2 result file(s)", text)
        names = zipfile.ZipFile("colab_package/results.zip").namelist()
        self.assertEqual(sorted(names), ["workspace/models/parakeet-v3/rec_a.json", "workspace/models/parakeet-v3/rec_b.json"])
        self.assertTrue(all(RESULT.match(n) for n in names))
        project = Path(self.tmp.name) / "project"
        for n in ("rec_a", "rec_b"):
            make_wav(project / "data" / "audio" / (n + ".wav"))
        (project / "data" / "transcripts").mkdir(parents=True)
        cfg = Config(project / "config.json")
        cfg.update(audio_dir=str(project / "data" / "audio"), transcript_dir=str(project / "data" / "transcripts"), workspace_dir=str(project / "workspace"), gold_dir=str(project / "gold"))
        ws = Workspace(cfg.resolve("workspace_dir"), cfg.resolve("gold_dir"))
        svc = Service(cfg, ws)
        with open("colab_package/results.zip", "rb") as f:
            out = import_results(svc, f)
        self.assertEqual((out["imported"], out["invalid"], out["unknown_recording"]), (2, 0, 0))
        self.assertTrue(all(ws.model_path("parakeet-v3", p["id"]).exists() for p in svc.pairs))

    def test_it_can_be_run_again_from_inside_the_unpacked_package(self):
        self.package()
        zipfile.ZipFile("asr_compare_colab_next2.zip").extractall(".")
        os.chdir("colab_package")
        code, text = run_quietly(["--skip-install", "--allow-cpu"])
        self.assertEqual(code, 0, text)
        self.assertTrue(os.path.exists("results.zip"))

    def test_models_that_fail_still_deliver_what_finished(self):
        self.package(mode="--stop-after-one")
        code, text = run_quietly(["--zip", "asr_compare_colab_next2.zip", "--skip-install", "--allow-cpu"])
        self.assertEqual(code, 0)
        self.assertIn("Some models failed", text)
        self.assertEqual(len(zipfile.ZipFile("colab_package/results.zip").namelist()), 1)

    def test_a_run_that_produced_nothing_says_so_and_fails(self):
        self.package(stub="import sys\nsys.exit(1)\n")
        code, text = run_quietly(["--zip", "asr_compare_colab_next2.zip", "--skip-install", "--allow-cpu"])
        self.assertEqual(code, 1)
        self.assertIn("Packed 0 result file(s)", text)

    def test_check_only_checks_and_makes_no_results(self):
        self.package()
        code, text = run_quietly(["--zip", "asr_compare_colab_next2.zip", "--skip-install", "--allow-cpu", "--check"])
        self.assertEqual(code, 0)
        self.assertIn("ready", text)
        self.assertFalse(os.path.exists("colab_package/results.zip"))


class TestSafeguards(InAFolder):
    def test_the_models_always_use_the_packages_own_settings_and_folders(self):
        saved = os.environ.get("ASR_COMPARE_CONFIG")
        os.environ["ASR_COMPARE_CONFIG"] = "/somewhere/else/config.json"
        try:
            self.assertNotIn("ASR_COMPARE_CONFIG", colab_run.runtime_environment())
            self.package()
            code, text = run_quietly(["--zip", "asr_compare_colab_next2.zip", "--skip-install", "--allow-cpu"])
            self.assertEqual(code, 0, text)
            self.assertEqual(len(zipfile.ZipFile("colab_package/results.zip").namelist()), 2)
        finally:
            if saved is None: os.environ.pop("ASR_COMPARE_CONFIG", None)
            else: os.environ["ASR_COMPARE_CONFIG"] = saved

    def test_without_a_graphics_card_it_stops_and_says_how_to_fix_it(self):
        original = colab_run.graphics_card
        colab_run.graphics_card = lambda: ""
        try:
            self.package()
            code, text = run_quietly(["--zip", "asr_compare_colab_next2.zip", "--skip-install"])
        finally:
            colab_run.graphics_card = original
        self.assertEqual(code, 2)
        self.assertIn("No graphics card is visible", text)
        self.assertFalse(os.path.exists("colab_package"))

    def test_with_no_package_it_says_what_to_do(self):
        code, text = run_quietly(["--skip-install", "--allow-cpu"])
        self.assertEqual(code, 2)
        self.assertIn("No package zip was found", text)
        self.assertIn("Transcribe next 100", text)

    def test_the_script_can_be_started_from_a_terminal(self):
        out = subprocess.run([sys.executable, str(ROOT / "colab_run.py"), "--help"], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0)
        self.assertIn("%run colab_run.py", out.stdout)


class TestOnColab(InAFolder):
    def fake_colab(self):
        files = types.ModuleType("google.colab.files")
        files.sent = []
        files.upload = lambda: {"asr_compare_colab_next2.zip": b""}
        files.download = lambda path: files.sent.append(path)
        google, colab = types.ModuleType("google"), types.ModuleType("google.colab")
        colab.files = files
        google.colab = colab
        saved = {k: sys.modules.get(k) for k in ("google", "google.colab", "google.colab.files")}
        sys.modules.update({"google": google, "google.colab": colab, "google.colab.files": files})
        self.addCleanup(lambda: [sys.modules.pop(k, None) if v is None else sys.modules.__setitem__(k, v) for k, v in saved.items()])
        return files

    def test_it_asks_for_the_zip_and_downloads_results_zip_at_the_end(self):
        files = self.fake_colab()
        self.package()
        original = colab_run.find_zip
        colab_run.find_zip = lambda explicit=None, search=(): None
        try:
            code, text = run_quietly(["--skip-install", "--allow-cpu"])
        finally:
            colab_run.find_zip = original
        self.assertEqual(code, 0, text)
        self.assertIn("Choose the package zip", text)
        self.assertEqual([os.path.basename(p) for p in files.sent], ["results.zip"])
        self.assertIn("Disconnect and delete runtime", text)


if __name__ == "__main__":
    unittest.main()
