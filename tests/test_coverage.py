import csv
import importlib
import json
import os
import random
import string
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from checker.coverage import SHORT, best_window, covered_compare, length_flag, reference_length
from checker.metrics import compare_words
from checker.service import GOLD, ORIGINAL, Service
from checker.store import Config, Workspace
from checker.tables import compute_tables

MODELS = ("whisper-large-v3", "qwen3-asr-0.6b", "parakeet-v3")


def speech(seed, n):
    rng = random.Random(seed)
    vocabulary = ["".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 8))) for _ in range(400)]
    return [rng.choice(vocabulary) for _ in range(n)]


def make_wav(path, seconds=0.5):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000)
        f.writeframes(np.random.default_rng(0).normal(0, 3000, int(16000 * seconds)).astype("<i2").tobytes())


class TestTheWindowSearch(unittest.TestCase):
    def test_it_finds_the_stretch_wherever_the_original_sits(self):
        said = speech(1, 469)
        for label, lo in (("start", 0), ("middle", 200), ("end", 438)):
            cost, start, end = best_window(said[lo:lo + 31], said)
            self.assertEqual((cost, start, end), (0, lo, lo + 31), label)

    def test_it_counts_the_real_errors_inside_the_stretch_and_nothing_outside_it(self):
        said = speech(2, 469)
        original = said[:31]
        original[5] = "zzzz"
        original[10] = "yyyy"
        del original[20]
        part = covered_compare(original, said, "short")
        self.assertEqual(part["errors"], 3)
        self.assertAlmostEqual(part["diff"], 3 / 30)
        self.assertEqual((part["start"], part["end"]), (0, 31))

    def test_the_covered_figure_can_never_pass_100_percent(self):
        said = speech(3, 300)
        unrelated = speech(4, 40)
        part = covered_compare(unrelated, said, "short")
        self.assertLessEqual(part["diff"], 1.0)
        part = covered_compare(said, unrelated, "long")
        self.assertLessEqual(part["diff"], 1.0)

    def test_an_original_longer_than_the_audio_is_compared_on_the_part_that_was_said(self):
        page = speech(5, 1500)
        said = page[400:650]
        said[3] = "qqqq"
        part = covered_compare(page, said, "long")
        self.assertEqual(part["in"], "original")
        self.assertEqual((part["start"], part["end"]), (400, 650))
        self.assertEqual(part["errors"], 1)
        self.assertAlmostEqual(part["diff"], 1 / 250)

    def test_the_flag_needs_a_clear_difference_in_length(self):
        self.assertEqual(length_flag(31, 469), "short")
        self.assertEqual(length_flag(1571, 259), "long")
        for n in (300, 469, 520, 700):
            self.assertIsNone(length_flag(n, 469))
        self.assertIsNone(length_flag(10, 0))
        self.assertIsNone(length_flag(None, 100))
        self.assertEqual(length_flag(int(0.59 * 100), 100), "short")
        self.assertIsNone(length_flag(int(SHORT * 100) + 1, 100))

    def test_the_words_that_were_said_come_from_gold_first_then_the_models(self):
        self.assertEqual(reference_length(["a"] * 120, [["a"] * 400]), (120, "gold"))
        self.assertEqual(reference_length(None, [["a"] * 400, ["a"] * 410, ["a"] * 900]), (410, "models"))
        self.assertEqual(reference_length(None, []), (None, None))

    def test_it_is_fast_enough_for_a_long_recording(self):
        said = speech(6, 3000)
        began = time.time()
        cost, start, end = best_window(said[500:2500], said)
        self.assertEqual((cost, start, end), (0, 500, 2500))
        self.assertLess(time.time() - began, 10)


class TestACutShortOriginalInAProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        cls.said = {1: speech(11, 469), 2: speech(12, 120), 3: speech(13, 250)}
        cls.original = {1: cls.said[1][:31], 2: list(cls.said[2]), 3: speech(14, 1500)}
        cls.original[2][7] = "wrongword"
        cls.original[3][400:650] = cls.said[3]
        for k in (1, 2, 3):
            make_wav(t / "audio" / ("%d - clip.wav" % k))
            (t / "transcripts").mkdir(exist_ok=True)
            (t / "transcripts" / ("%d.txt" % k)).write_text(" ".join(cls.original[k]))
        (t / "gold").mkdir()
        cfg = Config(t / "config.json")
        cfg.update(audio_dir=str(t / "audio"), transcript_dir=str(t / "transcripts"), workspace_dir=str(t / "ws"), gold_dir=str(t / "gold"))
        cls.ws = Workspace(cfg.resolve("workspace_dir"), cfg.resolve("gold_dir"))
        cls.svc = Service(cfg, cls.ws)
        cls.by_number = {int(p["name"].split(" - ")[0]): p for p in cls.svc.pairs}
        cls.gold_dir = t / "gold"
        for number, pair in cls.by_number.items():
            for k, key in enumerate(MODELS):
                words = list(cls.said[number])
                if k == 1:
                    words[2] = "changed"
                result = {"model": key, "words": [{"w": w, "start": 0.01 * i, "end": 0.01 * i + 0.008, "p": 0.9} for i, w in enumerate(words)],
                          "duration": 0.5, "warnings": [], "timed": True}
                cls.ws.save_model_result(key, pair["id"], result)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tearDown(self):
        for f in self.gold_dir.glob("*.txt"):
            f.unlink()

    def test_the_raw_rate_is_huge_but_it_is_not_shown_as_a_score_and_the_covered_part_is_small(self):
        review = self.svc.review(self.by_number[1])
        self.assertEqual(review["silver"]["kind"], "short")
        self.assertEqual((review["silver"]["orig_words"], review["silver"]["ref_words"], review["silver"]["source"]), (31, 469, "models"))
        for key in MODELS:
            sc = review["scores"][key]
            self.assertGreater(sc["vs_silver"], 10)
            self.assertLessEqual(sc["vs_silver_covered"], 0.05)

    def test_a_normal_original_has_no_flag_and_no_covered_figure(self):
        review = self.svc.review(self.by_number[2])
        self.assertIsNone(review["silver"])
        for key in MODELS:
            self.assertNotIn("vs_silver_covered", review["scores"][key])
            self.assertLess(review["scores"][key]["vs_silver"], 0.1)

    def test_an_original_that_is_the_whole_page_is_flagged_as_too_long(self):
        review = self.svc.review(self.by_number[3])
        self.assertEqual(review["silver"]["kind"], "long")
        for key in MODELS:
            self.assertLessEqual(review["scores"][key]["vs_silver_covered"], 0.01)

    def test_the_gold_transcript_decides_how_many_words_were_said(self):
        (self.gold_dir / "1.txt").write_text(" ".join(self.said[1]))
        review = self.svc.review(self.by_number[1])
        self.assertEqual((review["silver"]["kind"], review["silver"]["source"], review["silver"]["ref_words"]), ("short", "gold", 469))
        (self.gold_dir / "1.txt").write_text(" ".join(self.said[1][:40]))
        review = self.svc.review(self.by_number[1])
        self.assertIsNone(review["silver"])

    def test_the_project_comparison_leaves_flagged_recordings_out_and_lists_them(self):
        result = self.svc.project_compare(ORIGINAL, list(MODELS))
        self.assertEqual(sorted(e["name"].split(" - ")[0] for e in result["left_out"]), ["1", "3"])
        for row in result["rows"]:
            self.assertEqual(row["clips"], 1)
            self.assertLess(row["wer"], 0.1)
        entry = [e for e in result["left_out"] if e["name"].startswith("1 ")][0]
        self.assertEqual(entry["kind"], "short")
        self.assertGreater(entry["raw_wer"]["whisper-large-v3"], 10)

    def test_comparing_against_gold_leaves_nothing_out(self):
        for number in (1, 2, 3):
            (self.gold_dir / ("%d.txt" % number)).write_text(" ".join(self.said[number]))
        result = self.svc.project_compare(GOLD, list(MODELS))
        self.assertEqual(result["left_out"], [])
        self.assertTrue(all(row["clips"] == 3 for row in result["rows"]))

    def test_the_tables_and_the_csv_files_say_what_was_left_out(self):
        tables = compute_tables(self.svc, log=lambda m: None)
        self.assertEqual(len(tables["t1"]["left_out"]), 2)
        self.assertEqual((tables["originals"]["checked"], len(tables["originals"]["short"]), len(tables["originals"]["long"])), (3, 1, 1))
        for row in tables["t1"]["rows"]:
            self.assertLess(row["wer"], 0.1)
        folder = self.ws.root / "tables"
        first = (folder / "table_1.csv").read_text(encoding="utf-8-sig").splitlines()
        self.assertIn("2 recording(s) left out", first[1])
        with open(folder / "per_clip.csv", newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        by_clip = {r["clip"]: r for r in rows}
        flagged = [r for r in rows if r["original_length"] != "ok"]
        self.assertEqual(sorted(r["original_length"] for r in flagged), ["long", "short"])
        short = [r for r in flagged if r["original_length"] == "short"][0]
        self.assertEqual((short["original_words"], short["reference_words"]), ("31", "469"))
        self.assertTrue(float(short["whisper-large-v3_vs_original_left_out"]) > 10)
        self.assertEqual(len(by_clip), 3)


    def test_the_standard_tables_carry_the_counts_beside_the_percentages(self):
        tables = compute_tables(self.svc, log=lambda m: None)
        rows = {r["key"]: r for r in tables["t1"]["rows"]}
        w, q = rows["whisper-large-v3"], rows["qwen3-asr-0.6b"]
        self.assertEqual((w["S"], w["D"], w["I"]), (1, 0, 0))
        self.assertEqual((q["S"], q["D"], q["I"]), (2, 0, 0))
        with open(self.ws.root / "tables" / "table_1.csv", newline="", encoding="utf-8-sig") as f:
            lines = list(csv.reader(f))
        header = [l for l in lines if "misheard_words" in l][0]
        self.assertEqual(header[-4:], ["misheard_words", "skipped_words", "invented_words", "error_words"])
        row = [l for l in lines if l and l[0] == "Qwen3-ASR 0.6B"][0]
        self.assertEqual(row[-4:], ["2", "0", "0", "2"])


class TestThePageShowsBoundedNumbers(unittest.TestCase):
    def setUp(self):
        self.js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
        self.css = (ROOT / "static" / "style.css").read_text(encoding="utf-8")

    def test_no_chip_can_show_more_than_100_percent(self):
        self.assertIn('x > 1 ? "over 100%"', self.js)
        self.assertNotIn('pct(sc.vs_silver) + " different"', self.js)
        self.assertNotIn('pct(sc.vs_gold) + " wrong"', self.js)
        self.assertIn("pctCap(sc.vs_gold)", self.js)
        self.assertIn("pctCap(s.wer)", self.js)

    def test_the_header_shows_only_the_number_of_gold_transcripts(self):
        self.assertIn('pill.textContent = "Gold transcripts: " + S.state.gold;', self.js)
        self.assertNotIn("gold_target", self.js)

    def test_a_cut_short_original_is_named_and_the_covered_part_is_shown(self):
        for text in ("original is cut short", "original is much longer than what was said", "on the part it covers", "left out of this table", "score warn"):
            self.assertIn(text, self.js)
        self.assertIn(".score.warn", self.css)

    def test_the_standard_tables_show_the_counts_in_brackets(self):
        self.assertIn('pct(r.sub_pct) + " (" + n(r.S) + ")"', self.js)
        self.assertIn('pct(r.del_pct) + " (" + n(r.D) + ")"', self.js)
        self.assertIn('pct(r.ins_pct) + " (" + n(r.I) + ")"', self.js)
        self.assertIn('" errors"', self.js)
        self.assertIn("withCount", self.js)

    def test_the_results_page_shows_the_note_under_table_1_and_in_the_project_comparison(self):
        self.assertIn("lengthNote(t.t1.left_out, t.originals)", self.js)
        self.assertIn("lengthNote(r.left_out, null)", self.js)


class TestTheTablesUpdateThemselves(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        for d in ("audio", "transcripts", "gold", "ws"):
            (t / d).mkdir()
        said = speech(31, 60)
        for k in (1, 2):
            make_wav(t / "audio" / ("%d - clip.wav" % k))
            (t / "transcripts" / ("%d.txt" % k)).write_text(" ".join(said))
        cfg = {"audio_dir": str(t / "audio"), "transcript_dir": str(t / "transcripts"), "workspace_dir": str(t / "ws"),
               "gold_dir": str(t / "gold"), "ignore_fillers": True, "settings": {}, "port": 8765}
        (t / "config.json").write_text(json.dumps(cfg))
        os.environ["ASR_COMPARE_CONFIG"] = str(t / "config.json")
        sys.modules.pop("app", None)
        cls.app_mod = importlib.import_module("app")
        cls.client = cls.app_mod.create_app().test_client()
        cls.ws, cls.svc = cls.app_mod.ws, cls.app_mod.svc
        cls.gold_dir = t / "gold"
        for pair in cls.svc.pairs:
            result = {"model": "parakeet-v3", "words": [{"w": w, "start": 0.01 * i, "end": 0.01 * i + 0.008, "p": 0.9} for i, w in enumerate(said)],
                      "duration": 0.5, "warnings": [], "timed": True}
            cls.ws.save_model_result("parakeet-v3", pair["id"], result)
        cls.model_files = sorted((cls.ws.root / "models").rglob("*.json"))
        cls.transcripts = sorted((t / "transcripts").glob("*.txt"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        os.environ.pop("ASR_COMPARE_CONFIG", None)
        sys.modules.pop("app", None)

    def stale(self):
        return self.client.get("/api/tables").get_json()["stale"]

    def set_times(self, files, when):
        for f in files:
            os.utime(f, (when, when))

    def test_there_are_no_tables_at_first_so_they_are_made(self):
        (self.ws.root / "tables.json").unlink(missing_ok=True)
        self.assertEqual(self.client.get("/api/tables").get_json(), {"stale": True})

    def test_tables_are_fresh_until_a_result_a_gold_transcript_or_an_original_changes(self):
        from checker.version import VERSION
        tables = compute_tables(self.svc, log=lambda m: None)
        self.assertEqual(tables["version"], VERSION)
        made = (self.ws.root / "tables.json").stat().st_mtime
        self.set_times(self.model_files + self.transcripts, made - 100)
        self.assertFalse(self.stale())
        self.assertIn("t1", self.client.get("/api/tables").get_json())
        self.set_times(self.model_files[:1], made + 5)
        self.assertTrue(self.stale())
        self.set_times(self.model_files, made - 100)
        self.assertFalse(self.stale())
        gold = self.gold_dir / "1.txt"
        gold.write_text("my corrected transcript")
        self.set_times([gold], made + 5)
        self.assertTrue(self.stale())
        gold.unlink()
        self.assertFalse(self.stale())
        self.set_times(self.transcripts[:1], made + 5)
        self.assertTrue(self.stale())
        self.set_times(self.transcripts, made - 100)
        self.assertFalse(self.stale())

    def test_tables_made_by_another_version_of_the_tool_are_made_again(self):
        compute_tables(self.svc, log=lambda m: None)
        f = self.ws.root / "tables.json"
        made = f.stat().st_mtime
        self.set_times(self.model_files + self.transcripts, made - 100)
        saved = f.read_text(encoding="utf-8")
        try:
            data = json.loads(saved)
            data["version"] = "0"
            f.write_text(json.dumps(data))
            os.utime(f, (made, made))
            self.assertTrue(self.stale())
        finally:
            f.write_text(saved)

    def test_the_page_makes_the_tables_by_itself_and_does_not_loop(self):
        js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
        html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        for text in ("t.stale && !S.tablesAuto && !S.job.running", "S.tablesAuto = true", "S.tablesAuto = false", "Updating the tables for the current results"):
            self.assertIn(text, js)
        self.assertNotIn("Press Recalculate", js)
        self.assertIn("Update tables now", html)


class TestTheRawRateIsStillTheStandardOne(unittest.TestCase):
    def test_the_formula_is_unchanged_and_can_pass_100_percent(self):
        said = speech(21, 469)
        result = compare_words(said[:31], said)
        self.assertEqual((result["S"], result["D"], result["I"]), (0, 0, 438))
        self.assertAlmostEqual(result["wer"], 438 / 31)


if __name__ == "__main__":
    unittest.main()
