import csv
import importlib
import json
import os
import random
import subprocess
import time
import string
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from checker import erroranalysis as E
from checker.align import align_ops
from checker.service import Service
from checker.store import Config, Workspace

KEYS = ("whisper-large-v3", "qwen3-asr-0.6b", "parakeet-v3")
A, B, C = KEYS


def words(seed, n):
    rng = random.Random(seed)
    return ["".join(rng.choices(string.ascii_lowercase, k=6)) for _ in range(n)]


def write_wav(path, parts, seed=0):
    rng = np.random.default_rng(seed)
    chunks = []
    for seconds, loud in parts:
        n = int(16000 * seconds)
        chunks.append(rng.normal(0, 3000, n) if loud else np.zeros(n))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000)
        f.writeframes(np.concatenate(chunks).astype("<i2").tobytes())


def timed(ws_words, indexes):
    out = []
    for w, k in zip(ws_words, indexes):
        start = 0.4 * k if k < 20 else 12 + 0.4 * (k - 20)
        out.append({"w": w, "start": start, "end": start + 0.3, "p": 0.9})
    return out


def result(key, items):
    return {"model": key, "words": items, "duration": 20.0, "warnings": [], "timed": True}


class TestTheBuildingBlocks(unittest.TestCase):
    def test_the_type_of_a_region_follows_its_dominant_error(self):
        self.assertEqual(E.region_type(0, 0, 4, 3), "hallucination")
        self.assertEqual(E.region_type(0, 0, 2, 3), "extra")
        self.assertEqual(E.region_type(0, 5, 0, 3), "missing")
        self.assertEqual(E.region_type(0, 1, 0, 3), "dropped")
        self.assertEqual(E.region_type(3, 0, 0, 3), "wrong")
        self.assertEqual(E.region_type(2, 1, 1, 3), "wrong")
        self.assertEqual(E.region_type(1, 0, 5, 3), "hallucination")
        self.assertEqual(E.region_type(1, 4, 0, 3), "missing")
        self.assertEqual(E.region_type(0, 0, 3, 3), "hallucination")
        self.assertEqual(E.region_type(0, 0, 3, 4), "extra")

    def test_the_alignment_regions_of_a_handmade_example(self):
        gold = ["a%d" % i for i in range(20)]
        hyp = list(gold)
        hyp[2] = "x"
        del hyp[7:10]
        hyp[13:13] = ["in1", "in2", "in3", "in4"]
        regions = [(t, i1, i2, j1, j2) for t, i1, i2, j1, j2 in align_ops(gold, hyp) if t != "equal"]
        self.assertEqual(len(regions), 3)
        info = E.analyse_model(gold, hyp, [None] * len(hyp), [None] * len(hyp), None, 10.0, 3)
        kinds = Counter_of(info["regions"])
        self.assertEqual(kinds, {"wrong": 1, "missing": 1, "hallucination": 1})
        self.assertEqual((info["sub"], info["del"], info["ins"]), (1, 3, 4))
        self.assertFalse(info["timed"])

    def test_pauses_and_levels_are_measured_from_the_audio(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "a.wav"
        write_wav(path, [(8, True), (4, False), (8, True)])
        from checker.audio import load_audio
        f = E.features_of(load_audio(path))
        self.assertAlmostEqual(f["duration"], 20.0, places=1)
        self.assertAlmostEqual(f["pause_share"], 0.2, places=2)
        self.assertAlmostEqual(f["longest_pause"], 4.0, places=1)
        self.assertGreater(f["level_spread_db"], 50)
        mask = E.mask_of(f)
        self.assertGreater(E.quiet_share(mask, 8.5, 11.5), 0.95)
        self.assertLess(E.quiet_share(mask, 1.0, 5.0), 0.05)
        self.assertIsNone(E.quiet_share(mask, None, 3.0))
        self.assertIsNone(E.quiet_share(None, 1.0, 3.0))

    def test_short_gaps_between_words_are_not_pauses(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "b.wav"
        write_wav(path, [(0.6, True), (0.3, False)] * 10)
        from checker.audio import load_audio
        f = E.features_of(load_audio(path))
        self.assertEqual(f["pause_share"], 0.0)
        self.assertAlmostEqual(f["longest_pause"], 0.3, places=1)

    def test_a_recording_with_no_real_quiet_part_has_no_pauses_at_all(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "c.wav"
        write_wav(path, [(10, True)])
        from checker.audio import load_audio
        f = E.features_of(load_audio(path))
        self.assertLess(f["level_spread_db"], E.MIN_SPREAD_DB)
        self.assertEqual((f["pause_share"], f["longest_pause"], f["quiet_runs"]), (0.0, 0.0, []))
        self.assertEqual(E.quiet_share(E.mask_of(f), 1.0, 5.0), 0.0)

    def test_spearman_and_kappa_against_known_values(self):
        self.assertAlmostEqual(E.spearman([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]), 1.0)
        self.assertAlmostEqual(E.spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]), -1.0)
        self.assertAlmostEqual(E.spearman([1, 2, 2, 4], [1, 2, 2, 4]), 1.0)
        self.assertIsNone(E.spearman([1, 1, 1, 1], [1, 2, 3, 4]))
        self.assertIsNone(E.spearman([1, 2], [1, 2]))
        rho, lo, hi = E.spearman_ci(list(range(30)), [v + (v % 3) for v in range(30)])
        self.assertGreater(rho, 0.9)
        self.assertLessEqual(lo, rho)
        self.assertGreaterEqual(hi, rho)
        self.assertAlmostEqual(E.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)
        self.assertAlmostEqual(E.cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]), 0.0)
        self.assertAlmostEqual(E.cohen_kappa([1, 1, 0, 0], [0, 0, 1, 1]), -1.0)
        self.assertEqual(E.cohen_kappa([0, 0, 0], [0, 0, 0]), 1.0)


def Counter_of(regions):
    out = {}
    for g in regions:
        out[g["type"]] = out.get(g["type"], 0) + 1
    return out


class TestADesignedProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        (t / "gold").mkdir()
        (t / "transcripts").mkdir()
        cls.gold1 = words(1, 40)
        gold = {1: cls.gold1, 2: words(2, 30), 3: words(3, 25)}
        for k in (1, 2, 3):
            write_wav(t / "audio" / ("%d - clip.wav" % k), [(8, True), (4, False), (8, True)] if k == 1 else [(10, True)], seed=k)
            (t / "gold" / ("%d.txt" % k)).write_text(" ".join(gold[k]))
            (t / "transcripts" / ("%d.txt" % k)).write_text(" ".join(gold[k]))
        cfg = Config(t / "config.json")
        cfg.update(audio_dir=str(t / "audio"), transcript_dir=str(t / "transcripts"), workspace_dir=str(t / "ws"), gold_dir=str(t / "gold"))
        cls.ws = Workspace(cfg.resolve("workspace_dir"), cfg.resolve("gold_dir"))
        cls.svc = Service(cfg, cls.ws)
        cls.by_number = {int(p["name"].split(" - ")[0]): p for p in cls.svc.pairs}
        g = list(cls.gold1)
        a_words = list(g)
        a_words[5] = "zzz"
        a_items = timed(a_words[:20], range(20)) + [{"w": w, "start": 9.0 + 0.5 * n, "end": 9.3 + 0.5 * n, "p": 0.3} for n, w in enumerate(["thank", "you", "for", "watching"])] + timed(a_words[20:], range(20, 40))
        b_words = list(g)
        b_words[5] = "yyy"
        b_words[12] = "qqq"
        keep_b = [k for k in range(40) if not 25 <= k <= 29]
        c_words = list(g)
        c_words[5] = "zzz"
        cls.ws.save_model_result(A, cls.by_number[1]["id"], result(A, a_items))
        cls.ws.save_model_result(B, cls.by_number[1]["id"], result(B, timed([b_words[k] for k in keep_b], keep_b)))
        cls.ws.save_model_result(C, cls.by_number[1]["id"], result(C, timed(c_words, range(40))))
        for k in (2, 3):
            items = [{"w": w, "start": 0.3 * n, "end": 0.3 * n + 0.2, "p": 0.9} for n, w in enumerate(gold[k])]
            for key in KEYS:
                if k == 3 and key == C:
                    continue
                cls.ws.save_model_result(key, cls.by_number[k]["id"], result(key, items))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_analysis(self, run=3):
        return E.compute(self.svc, list(KEYS), run=run)

    def table(self, result, tid):
        return [t for t in result["tables"] if t["id"] == tid][0]

    def test_only_recordings_with_gold_and_every_model_are_used(self):
        result = self.run_analysis()
        self.assertEqual(result["info"]["recordings"], 2)
        self.assertEqual(result["info"]["not_used_missing_model"], 1)
        self.assertEqual(result["info"]["missing_by_model"], {A: 0, B: 0, C: 1})
        self.assertEqual(result["info"]["gold_recordings"], 3)

    def type_row(self, result, name):
        return [r for r in self.table(result, "by_type")["rows"] if r["type"].startswith(name)][0]

    def test_errors_by_type_match_the_designed_errors_exactly(self):
        result = self.run_analysis()
        columns = [c["label"] for c in self.table(result, "by_type")["columns"]]
        self.assertEqual(columns[:3], ["Error type", "Whisper large-v3: runs", "Whisper large-v3: words"])
        hall, miss, wrong = self.type_row(result, "Hallucination"), self.type_row(result, "Missing"), self.type_row(result, "Wrong")
        self.assertEqual((hall["n0"], hall["w0"], hall["n1"], hall["n2"]), (1, 4, 0, 0))
        self.assertEqual((miss["n0"], miss["n1"], miss["w1"], miss["n2"]), (0, 1, 5, 0))
        self.assertEqual((wrong["n0"], wrong["n1"], wrong["n2"]), (1, 2, 1))

    def test_runs_per_hour_use_the_length_of_the_recordings(self):
        rows = {r["model"]: r for r in self.table(self.run_analysis(), "runs_per_hour")["rows"]}
        hours = (20.0 + 10.0) / 3600.0
        self.assertAlmostEqual(rows["Whisper large-v3"]["hours"], round(hours, 2), places=2)
        self.assertAlmostEqual(rows["Whisper large-v3"]["halluc_per_hour"], 1 / hours, places=3)
        self.assertEqual(rows["Qwen3-ASR 0.6B"]["halluc"], 0)
        self.assertAlmostEqual(rows["Qwen3-ASR 0.6B"]["missing_per_hour"], 1 / hours, places=3)

    def test_word_errors_by_model_match_the_standard_counts(self):
        rows = {r["model"]: r for r in self.table(self.run_analysis(), "by_rate")["rows"]}
        total = 40 + 30
        a, b, c = rows["Whisper large-v3"], rows["Qwen3-ASR 0.6B"], rows["Parakeet TDT 0.6B v3"]
        self.assertEqual(a["n_ref"], total)
        self.assertAlmostEqual(a["wer"], (1 + 0 + 4) / total)
        self.assertAlmostEqual(b["wer"], (2 + 5) / total)
        self.assertAlmostEqual(c["wer"], 1 / total)
        self.assertAlmostEqual(a["ins_pct"], 4 / total)
        self.assertAlmostEqual(b["del_pct"], 5 / total)
        self.assertEqual(a["recordings"], 2)

    def test_the_columns_and_words_follow_the_nist_summary(self):
        result = self.run_analysis()
        table = self.table(result, "by_rate")
        labels = [c["label"] for c in table["columns"]]
        self.assertEqual(labels[3:10], ["Reference words", "Hypothesis words", "Correct words", "Misheard", "Skipped", "Invented", "Word error rate"])
        self.assertEqual(labels[-1], "Word accuracy")
        rows = {r["model"]: r for r in table["rows"]}
        a, b, c = rows["Whisper large-v3"], rows["Qwen3-ASR 0.6B"], rows["Parakeet TDT 0.6B v3"]
        self.assertEqual((a["n_ref"], a["n_hyp"]), (70, 74))
        self.assertEqual((b["n_ref"], b["n_hyp"]), (70, 65))
        self.assertAlmostEqual(a["correct_pct"], 69 / 70)
        self.assertAlmostEqual(b["correct_pct"], 63 / 70)
        self.assertAlmostEqual(c["correct_pct"], 69 / 70)
        for row in (a, b, c):
            self.assertAlmostEqual(row["acc_pct"], 1 - row["wer"])
            self.assertAlmostEqual(row["correct_pct"] + row["sub_pct"] + row["del_pct"], 1.0)

    def test_the_labels_use_the_simple_names_and_no_informal_or_personal_wording(self):
        result = self.run_analysis()
        labels = [c["label"] for t in result["tables"] for c in t["columns"]]
        text = json.dumps([[t["title"], t["note"], [c["label"] for c in t["columns"]]] for t in result["tables"]])
        for simple in ("Misheard", "Skipped", "Invented", "Reference words", "Hypothesis words"):
            self.assertIn(simple, labels)
        for nist in ("Substitutions", "Deletions", "Insertions"):
            self.assertNotIn(nist, labels)
        for old in ("Gold words", "gold words", "Hallucinated runs", "Missing runs", "Dropped words", "Extra words", ": regions", " your ", " you ", " my "):
            self.assertNotIn(old, text)
        self.assertIn("NIST", text)

    def test_the_run_length_decides_what_counts_as_a_hallucination(self):
        result = self.run_analysis(run=5)
        self.assertEqual((self.type_row(result, "Hallucination")["n0"], self.type_row(result, "Short invented")["n0"]), (0, 1))
        self.assertEqual((self.type_row(result, "Missing")["n1"], self.type_row(result, "Short skipped")["n1"]), (1, 0))
        result = self.run_analysis(run=6)
        self.assertEqual((self.type_row(result, "Missing")["n1"], self.type_row(result, "Short skipped")["n1"]), (0, 1))

    def test_shared_errors_are_counted_once_and_attributed_to_the_models_that_make_them(self):
        result = self.run_analysis()
        counts = {r["made_by"]: r for r in self.table(result, "sharing_counts")["rows"]}
        self.assertEqual(counts["one model only"]["positions"], 6)
        self.assertEqual(counts["2 models"]["positions"], 0)
        self.assertEqual(counts["all 3 models"]["positions"], 1)
        self.assertAlmostEqual(counts["one model only"]["share"], 6 / 7)
        per = {r["model"]: r for r in self.table(result, "sharing_models")["rows"]}
        self.assertEqual((per["Whisper large-v3"]["errors"], per["Whisper large-v3"]["alone"]), (1, 0))
        self.assertEqual((per["Qwen3-ASR 0.6B"]["errors"], per["Qwen3-ASR 0.6B"]["alone"]), (7, 6))
        self.assertEqual((per["Parakeet TDT 0.6B v3"]["errors"], per["Parakeet TDT 0.6B v3"]["alone"]), (1, 0))
        self.assertAlmostEqual(per["Parakeet TDT 0.6B v3"]["shared_all_pct"], 1.0)

    def test_a_models_own_positions_are_exactly_its_misheard_plus_skipped_words(self):
        result = self.run_analysis()
        rate = {r["model"]: r for r in self.table(result, "by_rate")["rows"]}
        per = {r["model"]: r for r in self.table(result, "sharing_models")["rows"]}
        for model in rate:
            self.assertEqual(per[model]["errors"], rate[model]["sub_n"] + rate[model]["del_n"], model)
        self.assertEqual(per["Whisper large-v3"]["errors"], 1)
        self.assertEqual(rate["Whisper large-v3"]["ins_n"], 4)

    def test_counts_sit_beside_the_percentages_in_table_1(self):
        result = self.run_analysis()
        table = self.table(result, "by_rate")
        counted = {c["key"]: c["count"] for c in table["columns"] if c.get("count")}
        self.assertEqual(counted, {"correct_pct": "correct_n", "sub_pct": "sub_n", "del_pct": "del_n", "ins_pct": "ins_n", "wer": "err_n"})
        a = [r for r in table["rows"] if r["model"] == "Whisper large-v3"][0]
        self.assertEqual((a["correct_n"], a["sub_n"], a["del_n"], a["ins_n"], a["err_n"]), (69, 1, 0, 4, 5))
        self.assertAlmostEqual(a["sub_pct"], a["sub_n"] / a["n_ref"])
        self.assertAlmostEqual(a["wer"], a["err_n"] / a["n_ref"])
        text = E.format_text(result)
        self.assertIn("(5)", text)
        self.assertIn("(69)", text)

    def test_the_csv_of_table_1_has_a_count_column_beside_each_percentage(self):
        self.run_analysis()
        with open(self.ws.root / "error_analysis" / "by_rate.csv", newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        header = rows[1]
        for label in ("Misheard", "Skipped", "Invented", "Word error rate", "Correct words"):
            i = header.index(label + " (%)")
            self.assertEqual(header[i + 1], label + " (count)")
        row = [r for r in rows[2:] if r[0] == "Whisper large-v3"][0]
        self.assertEqual(row[header.index("Invented (count)")], "4")
        self.assertEqual(row[header.index("Word error rate (count)")], "5")

    def test_the_reconciliation_table_connects_words_runs_and_positions(self):
        result = self.run_analysis()
        table = self.table(result, "reconciliation")
        labels = [c["label"] for c in table["columns"]]
        self.assertEqual(labels[:3], ["Model", "Reference words", "Misheard words"])
        self.assertFalse([l for l in labels if l.startswith("Check")])
        rows = {r["model"]: r for r in table["rows"]}
        for row in rows.values():
            self.assertEqual(row["run_words"], row["err_n"], row["model"])
            self.assertEqual(row["positions"], row["sub_n"] + row["del_n"], row["model"])
            self.assertEqual(row["n_hyp"], row["n_ref"] - row["del_n"] + row["ins_n"], row["model"])
            self.assertEqual(row["err_n"], row["sub_n"] + row["del_n"] + row["ins_n"])
        a, b, c = rows["Whisper large-v3"], rows["Qwen3-ASR 0.6B"], rows["Parakeet TDT 0.6B v3"]
        self.assertEqual((a["sub_n"], a["del_n"], a["ins_n"], a["err_n"], a["run_words"], a["runs"], a["positions"], a["n_hyp"]), (1, 0, 4, 5, 5, 2, 1, 74))
        self.assertEqual((b["sub_n"], b["del_n"], b["ins_n"], b["err_n"], b["run_words"], b["runs"], b["positions"], b["n_hyp"]), (2, 5, 0, 7, 7, 3, 7, 65))
        self.assertEqual((c["err_n"], c["runs"], c["positions"]), (1, 1, 1))

    def test_kappa_and_the_same_wrong_word_between_pairs(self):
        pairs = {r["pair"]: r for r in self.table(self.run_analysis(), "sharing_pairs")["rows"]}
        ac = pairs["Whisper large-v3 and Parakeet TDT 0.6B v3"]
        self.assertAlmostEqual(ac["kappa"], 1.0)
        self.assertEqual((ac["both_substituted"], ac["same_wrong_word"]), (1, 1))
        ab = pairs["Whisper large-v3 and Qwen3-ASR 0.6B"]
        self.assertEqual((ab["both_wrong"], ab["only_first"], ab["only_second"]), (1, 0, 6))
        self.assertEqual((ab["both_substituted"], ab["same_wrong_word"]), (1, 0))
        self.assertLess(ab["kappa"], 1.0)
        self.assertGreater(ab["kappa"], 0.0)

    def test_hallucinations_are_placed_in_the_pause_and_misses_where_there_was_sound(self):
        rows = {r["model"]: r for r in self.table(self.run_analysis(), "location")["rows"]}
        a, b = rows["Whisper large-v3"], rows["Qwen3-ASR 0.6B"]
        self.assertEqual((a["halluc"], a["halluc_timed"]), (1, 1))
        self.assertAlmostEqual(a["halluc_quiet_pct"], 1.0)
        self.assertLess(a["baseline_quiet_pct"], 0.05)
        self.assertEqual((b["missing"], b["missing_timed"]), (1, 1))
        self.assertAlmostEqual(b["missing_sound_pct"], 1.0)

    def test_conditions_and_position_tables_cover_every_recording_once(self):
        result = self.run_analysis()
        conditions = self.table(result, "conditions")["rows"]
        groups = {(r["group"], r["model"]): r for r in conditions if r["factor"] == "Clip length"}
        self.assertEqual(groups[("under 30 s", "Whisper large-v3")]["recordings"], 2)
        self.assertNotIn(("2 to 5 min", "Whisper large-v3"), groups)
        self.assertEqual(sum(r["recordings"] for r in conditions if r["factor"] == "Clip length" and r["model"] == "Whisper large-v3"), 2)
        self.assertEqual([r for r in conditions if r["factor"] != "Clip length"], [])
        position = [r for r in self.table(result, "position")["rows"] if r["model"] == "Whisper large-v3"]
        self.assertEqual(sum(r["n_ref"] for r in position), 70)
        self.assertEqual([r["part"] for r in position], list(E.THIRDS))
        self.assertEqual(self.table(result, "association")["rows"], [])

    def test_examples_name_the_recording_the_time_and_the_words(self):
        result = self.run_analysis()
        halluc = [x for x in result["examples"] if x["type"] == "hallucination"]
        self.assertEqual(len(halluc), 1)
        self.assertEqual(halluc[0]["heard"], "thank you for watching")
        self.assertEqual(halluc[0]["gold"], "")
        self.assertAlmostEqual(halluc[0]["at"], 9.0)
        self.assertEqual(halluc[0]["model"], "Whisper large-v3")
        miss = [x for x in result["examples"] if x["type"] == "missing"][0]
        self.assertEqual(miss["words"], 5)
        self.assertEqual(miss["gold"], " ".join(self.gold1[25:30]))
        self.assertEqual(miss["heard"], "")
        self.assertGreater(miss["to"], miss["at"])
        self.assertTrue(all(x["type"] not in ("extra", "dropped") for x in result["examples"]))

    def test_the_csv_files_are_written_with_the_same_numbers(self):
        result = self.run_analysis()
        folder = self.ws.root / "error_analysis"
        names = sorted(p.name for p in folder.glob("*.csv"))
        for expected in ("by_rate.csv", "by_type.csv", "runs_per_hour.csv", "reconciliation.csv", "sharing_counts.csv", "sharing_models.csv", "sharing_pairs.csv", "location.csv", "conditions.csv", "position.csv", "examples_all.csv", "recordings.csv"):
            self.assertIn(expected, names)
        with open(folder / "by_rate.csv", newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        self.assertTrue(rows[0][0].startswith("# Word recognition performance by model"))
        self.assertIn("Word error rate (%)", rows[1])
        a = [r for r in rows[2:] if r[0] == "Whisper large-v3"][0]
        self.assertAlmostEqual(float(a[rows[1].index("Word error rate (%)")]), 100 * 5 / 70, places=1)
        with open(folder / "examples_all.csv", newline="", encoding="utf-8-sig") as f:
            all_rows = list(csv.DictReader(f))
        self.assertEqual(len(all_rows), result["n_examples"])
        self.assertTrue(any(r["type"] == "extra" or r["type"] == "dropped" or r["type"] == "wrong" for r in all_rows))
        self.assertTrue((self.ws.root / "error_analysis.json").exists())
        self.assertEqual(json.loads((self.ws.root / "error_analysis.json").read_text(encoding="utf-8"))["settings"]["run"], 3)

    def test_the_plain_text_summary_and_the_zip(self):
        result = self.run_analysis()
        text = E.format_text(result)
        self.assertIn("Recordings analysed: 2", text)
        self.assertIn("Error runs by type", text)
        self.assertIn("Whisper large-v3", text)
        import io
        import zipfile
        data = E.zip_csvs(self.ws.root / "error_analysis")
        self.assertIn("by_type.csv", zipfile.ZipFile(io.BytesIO(data)).namelist())

    def test_audio_features_are_cached_and_reused(self):
        self.run_analysis()
        folder = self.ws.root / "error_features"
        files = sorted(folder.glob("*.json"))
        self.assertEqual(len(files), 2)
        first = files[0].stat().st_mtime_ns
        self.run_analysis()
        self.assertEqual(files[0].stat().st_mtime_ns, first)


class TestTheErrorsPage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        (t / "gold").mkdir()
        (t / "transcripts").mkdir()
        gold1 = words(1, 40)
        gold2 = words(2, 30)
        for k, gold in ((1, gold1), (2, gold2)):
            write_wav(t / "audio" / ("%d - clip.wav" % k), [(8, True), (4, False), (8, True)] if k == 1 else [(10, True)], seed=k)
            (t / "gold" / ("%d.txt" % k)).write_text(" ".join(gold))
            (t / "transcripts" / ("%d.txt" % k)).write_text(" ".join(gold))
        cls.config_path = t / "config.json"
        cls.config = {"audio_dir": str(t / "audio"), "transcript_dir": str(t / "transcripts"), "workspace_dir": str(t / "ws"), "gold_dir": str(t / "gold"),
                      "ignore_fillers": True, "settings": {}, "port": 8765}
        cls.config_path.write_text(json.dumps(cls.config))
        os.environ["ASR_COMPARE_CONFIG"] = str(cls.config_path)
        sys.modules.pop("app", None)
        cls.app_mod = importlib.import_module("app")
        cls.client = cls.app_mod.create_app().test_client()
        cls.ws, cls.svc = cls.app_mod.ws, cls.app_mod.svc
        by_number = {int(p["name"].split(" - ")[0]): p for p in cls.svc.pairs}
        cls.model_files = []
        for key in KEYS:
            heard = list(gold1)
            if key == A:
                heard[5] = "zzz"
            cls.ws.save_model_result(key, by_number[1]["id"], result(key, timed(heard, range(40))))
            cls.ws.save_model_result(key, by_number[2]["id"], result(key, [{"w": w, "start": 0.3 * n, "end": 0.3 * n + 0.2, "p": 0.9} for n, w in enumerate(gold2)]))
        cls.model_files = sorted((cls.ws.root / "models").rglob("*.json"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        os.environ.pop("ASR_COMPARE_CONFIG", None)
        sys.modules.pop("app", None)

    def wait_for_the_job(self):
        for _ in range(200):
            job = self.client.get("/api/state").get_json()["job"]
            if not job["running"]:
                return job
            time.sleep(0.1)
        self.fail("the job did not finish")

    def make(self):
        self.assertEqual(self.client.post("/api/errors/recalculate", json={}).status_code, 200)
        return self.wait_for_the_job()

    def test_01_nothing_exists_at_first_so_the_page_asks_for_the_analysis(self):
        self.assertEqual(self.client.get("/api/errors").get_json(), {"stale": True})
        self.assertEqual(self.client.get("/api/errors.zip").status_code, 404)

    def test_02_the_job_makes_the_analysis_and_the_files(self):
        job = self.make()
        self.assertEqual(job["errors"], [])
        data = self.client.get("/api/errors").get_json()
        self.assertFalse(data["stale"])
        self.assertEqual(data["info"]["recordings"], 2)
        self.assertEqual([t["id"] for t in data["tables"]][:3], ["by_rate", "by_type", "runs_per_hour"])
        self.assertEqual(data["settings"], {"run": 3, "models": list(KEYS)})
        zipped = self.client.get("/api/errors.zip")
        self.assertEqual(zipped.status_code, 200)
        import io
        import zipfile
        self.assertIn("examples_all.csv", zipfile.ZipFile(io.BytesIO(zipped.data)).namelist())

    def test_03_it_is_made_again_when_a_result_a_gold_transcript_the_version_or_the_settings_change(self):
        self.make()
        f = self.ws.root / "error_analysis.json"
        made = f.stat().st_mtime
        stale = lambda: self.client.get("/api/errors").get_json()["stale"]
        for path in self.model_files + sorted((Path(self.config["transcript_dir"])).glob("*.txt")):
            os.utime(path, (made - 100, made - 100))
        self.assertFalse(stale())
        os.utime(self.model_files[0], (made + 5, made + 5))
        self.assertTrue(stale())
        os.utime(self.model_files[0], (made - 100, made - 100))
        self.assertFalse(stale())
        gold = Path(self.config["gold_dir"]) / "1.txt"
        os.utime(gold, (made + 5, made + 5))
        self.assertTrue(stale())
        os.utime(gold, (made - 100, made - 100))
        self.assertFalse(stale())
        saved = f.read_text(encoding="utf-8")
        data = json.loads(saved)
        data["version"] = "0"
        f.write_text(json.dumps(data))
        os.utime(f, (made, made))
        self.assertTrue(stale())
        f.write_text(saved)
        os.utime(f, (made, made))
        self.assertFalse(stale())
        data = json.loads(saved)
        data["settings"]["run"] = 5
        f.write_text(json.dumps(data))
        os.utime(f, (made, made))
        self.assertTrue(stale())
        f.write_text(saved)

    def test_04_a_second_job_is_refused_while_one_is_running(self):
        self.app_mod._job["running"] = True
        try:
            self.assertEqual(self.client.post("/api/errors/recalculate", json={}).status_code, 409)
        finally:
            self.app_mod._job["running"] = False

    def test_05_the_command_line_script_prints_the_tables_and_writes_the_files(self):
        out = Path(self.tmp.name) / "cli_out"
        run = subprocess.run([sys.executable, str(ROOT / "error_analysis.py"), "--config", str(self.config_path), "--out", str(out), "--run", "4"], capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("Recordings analysed: 2", run.stdout)
        self.assertIn("Error runs by type", run.stdout)
        self.assertTrue((out / "error_analysis" / "by_type.csv").exists())
        self.assertEqual(json.loads((out / "error_analysis.json").read_text(encoding="utf-8"))["settings"]["run"], 4)
        bad = subprocess.run([sys.executable, str(ROOT / "error_analysis.py"), "--config", str(self.config_path), "--models", "nonsense"], capture_output=True, text=True, cwd=str(ROOT))
        self.assertEqual(bad.returncode, 2)
        self.assertIn("Unknown model", bad.stdout)

    def test_06_the_page_offers_the_analysis_and_makes_it_by_itself(self):
        js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
        html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn('<option value="errors">Error analysis', html)
        for text in ("async function showErrors", "t.stale && !S.errorsAuto && !S.job.running", "S.errorsAuto = true", "S.errorsAuto = false", "openClipAt", "/api/errors.zip",
                     "Examples to listen to and quote", "Analysing the errors", 'if (p === "errors") return showErrors();', "Terms and where they come from", "NIST Scoring Toolkit",
                     "Bisani and Ney (2004)", "arXiv:2510.06961", "no standard definition", "British and American spelling made equal"):
            self.assertIn(text, js)

    def test_07_with_no_gold_recording_it_says_what_is_missing(self):
        for f in Path(self.config["gold_dir"]).glob("*.txt"):
            f.rename(f.with_suffix(".hold"))
        try:
            result = E.compute(self.svc, list(KEYS))
            self.assertEqual(result["tables"], [])
            self.assertEqual(result["info"]["gold_recordings"], 0)
        finally:
            for f in Path(self.config["gold_dir"]).glob("*.hold"):
                f.rename(f.with_suffix(".txt"))


class TestWithManyRecordings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        (t / "gold").mkdir()
        rng = random.Random(5)
        for k in range(1, 15):
            gold = words(100 + k, 40)
            pause = 1.0 + 0.4 * k
            write_wav(t / "audio" / ("%d - clip.wav" % k), [(6, True), (pause, False), (6, True)], seed=k)
            (t / "gold" / ("%d.txt" % k)).write_text(" ".join(gold))
        (t / "transcripts").mkdir()
        for k in range(1, 15):
            (t / "transcripts" / ("%d.txt" % k)).write_text(" ".join(words(100 + k, 40)))
        cfg = Config(t / "config.json")
        cfg.update(audio_dir=str(t / "audio"), transcript_dir=str(t / "transcripts"), workspace_dir=str(t / "ws"), gold_dir=str(t / "gold"))
        cls.ws = Workspace(cfg.resolve("workspace_dir"), cfg.resolve("gold_dir"))
        cls.svc = Service(cfg, cls.ws)
        for p in cls.svc.pairs:
            k = int(p["name"].split(" - ")[0])
            gold = words(100 + k, 40)
            for key in KEYS:
                heard = list(gold)
                for j in rng.sample(range(40), min(40, k // 2 + (1 if key == A else 0))):
                    heard[j] = "bad"
                items = [{"w": w, "start": 0.25 * n, "end": 0.25 * n + 0.2, "p": 0.9} for n, w in enumerate(heard)]
                cls.ws.save_model_result(key, p["id"], result(key, items))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_quarters_and_associations_appear_with_enough_recordings(self):
        result = E.compute(self.svc, list(KEYS))
        tables = {t["id"]: t for t in result["tables"]}
        factors = {r["factor"] for r in tables["conditions"]["rows"]}
        self.assertEqual(factors, {"Clip length", "Share of the recording in pauses", "Speech level above the noise"})
        for model_rows in (r for r in tables["conditions"]["rows"] if r["factor"] == "Share of the recording in pauses"):
            self.assertGreater(model_rows["recordings"], 0)
        quarters = [r for r in tables["conditions"]["rows"] if r["factor"] == "Share of the recording in pauses" and r["model"] == "Whisper large-v3"]
        self.assertEqual(sum(r["recordings"] for r in quarters), 14)
        rows = tables["association"]["rows"]
        self.assertEqual(len(rows), 3 * 3 * 3)
        for r in rows:
            self.assertEqual(r["n"], 14)
            if r["rho"] is not None:
                self.assertTrue(-1.0 <= r["rho"] <= 1.0)
        pause_wer = [r for r in rows if r["feature"] == "Share of the recording in pauses" and r["outcome"] == "Word error rate" and r["model"] == "Whisper large-v3"][0]
        self.assertGreater(pause_wer["rho"], 0.5)


if __name__ == "__main__":
    unittest.main()
