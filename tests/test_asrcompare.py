import importlib
import json
import os
import random
import subprocess
import sys
import tempfile
import types
import unittest
import wave
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from checker import models as M
from checker.align import align_many, align_ops, edit_counts, units
from checker.audio import SR, chunk_audio, split_in_two
from checker.metrics import aggregate, bootstrap_ci, compare_words, words_of
from checker.review import build_alignment, compose_tokens, default_weights, vote
from checker.timing import frame_db, refine_times


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j - 1] + (x != y), prev[j] + 1, cur[j - 1] + 1))
        prev = cur
    return prev[-1]



def compare_texts(ref_text, hyp_text, ignore_fillers=True):
    return compare_words(words_of(ref_text, ignore_fillers), words_of(hyp_text, ignore_fillers))


def compose_text(alignment, voted, picks=None):
    return " ".join(t for t, _ in compose_tokens(alignment, voted, picks))

class TestAlignment(unittest.TestCase):
    def test_pairwise_matches_textbook_edit_distance(self):
        rnd = random.Random(1)
        for _ in range(150):
            a = [rnd.choice("abcd") for _ in range(rnd.randint(0, 12))]
            b = [rnd.choice("abcd") for _ in range(rnd.randint(0, 12))]
            s, d, i = edit_counts(align_ops(a, b))
            self.assertEqual(s + d + i, lev(a, b))

    def test_repeated_blocks_are_not_misaligned(self):
        block = "we went to the shop and then we came home again".split()
        a, b = block * 5, block * 5
        b = b[:20] + b[26:]
        self.assertEqual(sum(edit_counts(align_ops(a, b))), 6)

    def test_many_way_columns(self):
        a = "we went to the shop and then we left".split()
        b = "we went to a shop then we left today".split()
        c = "we went to the shop and then left".split()
        cols = align_many({"A": a, "B": b, "C": c}, ["A", "B", "C"])
        word = lambda k, col: None if col[k] is None else {"A": a, "B": b, "C": c}[k][col[k]]
        row = [(word("A", x), word("B", x), word("C", x)) for x in cols]
        self.assertIn(("the", "a", "the"), row)
        self.assertIn(("and", None, "and"), row)
        self.assertIn((None, "today", None), row)

    def test_every_word_of_every_source_appears_exactly_once(self):
        rnd = random.Random(2)
        for _ in range(60):
            seqs = {k: [rnd.choice("abcde") for _ in range(rnd.randint(0, 15))] for k in "XYZ"}
            cols = align_many(seqs, list("XYZ"))
            for k in "XYZ":
                used = [c[k] for c in cols if c[k] is not None]
                self.assertEqual(used, list(range(len(seqs[k]))))

    def test_normalisation_makes_harmless_differences_disappear(self):
        w, owner = units("Gonna be 3 o'clock, um, Mrs. Smith.".split())
        self.assertEqual(w[:3], ["going", "to", "be"])
        self.assertNotIn("um", w)
        self.assertIn("three", w)


class TestVoting(unittest.TestCase):
    def setUp(self):
        mk = lambda key, role, text: {"key": key, "label": key, "role": role, "tokens": text.split()}
        self.src = [mk("m1", "model", "we went to the shop"), mk("m2", "model", "we went to a shop"),
                    mk("original", "original", "we went to the shop today"), mk("gold", "gold", "we went to the shop")]
        self.al = build_alignment(self.src)
        self.roles = {s["key"]: s["role"] for s in self.src}

    def test_majority_wins_and_gold_does_not_vote(self):
        v = vote(self.al["columns"], self.al["keys"], default_weights(self.al["keys"], self.roles))
        words = [x["word"] for x in v]
        self.assertEqual(words[:5], ["we", "went", "to", "the", "shop"])
        self.assertIsNone(words[5])
        self.assertAlmostEqual(v[3]["score"], 2 / 3, places=2)
        self.assertEqual(v[3]["colour"], "amber")
        self.assertEqual(v[0]["colour"], "green")

    def test_weights_change_the_winner(self):
        w = default_weights(self.al["keys"], self.roles)
        w["m2"] = 10.0
        v = vote(self.al["columns"], self.al["keys"], w)
        self.assertEqual(v[3]["word"], "a")

    def test_zero_weight_everywhere_is_safe(self):
        v = vote(self.al["columns"], self.al["keys"], {k: 0.0 for k in self.al["keys"]})
        self.assertTrue(all(x["score"] == 0.0 for x in v))

    def test_thresholds(self):
        v = vote(self.al["columns"], self.al["keys"], default_weights(self.al["keys"], self.roles), {"green": 0.5, "amber": 0.1})
        self.assertEqual(v[3]["colour"], "green")

    def test_text_keeps_the_capitals_and_punctuation_of_the_sources(self):
        src = [{"key": "original", "label": "o", "role": "original", "tokens": "Hello, world.".split()},
               {"key": "m1", "label": "m", "role": "model", "tokens": "hello world".split()}]
        al = build_alignment(src)
        v = vote(al["columns"], al["keys"], default_weights(al["keys"], {"original": "original", "m1": "model"}))
        self.assertEqual(compose_text(al, v), "Hello, world.")

    def test_a_pick_overrides_the_vote(self):
        v = vote(self.al["columns"], self.al["keys"], default_weights(self.al["keys"], self.roles))
        self.assertIn("a shop", compose_text(self.al, v, {3: "a"}))
        self.assertNotIn("shop today", compose_text(self.al, v))

    def test_times_are_filled_in(self):
        src = [{"key": "m1", "label": "m", "role": "model", "tokens": "a b c d".split(), "times": [(0.0, 0.2, False), None, None, (1.5, 1.8, False)]},
               {"key": "original", "label": "o", "role": "original", "tokens": "a b c d".split()}]
        al = build_alignment(src)
        s = [c["s"] for c in al["columns"]]
        self.assertEqual(s[0], 0.0)
        self.assertEqual(s[3], 1.5)
        self.assertTrue(0.0 < s[1] < s[2] < 1.5)


class TestMetrics(unittest.TestCase):
    def test_counts(self):
        r = compare_texts("we went to the shop and then we left", "we went to a shop then we left today")
        self.assertEqual((r["S"], r["D"], r["I"]), (1, 1, 1))
        self.assertAlmostEqual(r["wer"], 3 / 9)

    def test_kappa(self):
        self.assertAlmostEqual(compare_texts("a b c d e", "a b c d e")["kappa"], 1.0)
        self.assertLess(compare_texts("a b c d e", "v w x y z")["kappa"], 0.01)

    def test_fillers_and_punctuation_are_ignored(self):
        self.assertEqual(compare_texts("Well, um, it's FINE.", "well it's fine")["errors"], 0)

    def test_confidence_interval_contains_the_estimate(self):
        errs, n = [2, 5, 1, 8, 3, 4, 2, 6], [50, 60, 40, 70, 55, 65, 45, 80]
        lo, hi = bootstrap_ci(errs, n)
        self.assertLess(lo, sum(errs) / sum(n))
        self.assertGreater(hi, sum(errs) / sum(n))
        self.assertEqual(bootstrap_ci(errs, n), bootstrap_ci(errs, n))

    def test_aggregate(self):
        rows = [compare_texts("a b c d", "a b c x"), compare_texts("a b", "a b")]
        a = aggregate(rows)
        self.assertEqual((a["clips"], a["ref_words"], a["S"]), (2, 6, 1))
        self.assertAlmostEqual(a["wer"], 1 / 6)


class TestAudio(unittest.TestCase):
    def test_chunks_cover_everything_and_cut_in_pauses(self):
        rng = np.random.default_rng(0)
        parts = []
        for _ in range(12):
            parts += [rng.normal(0, 0.1, SR * 4), rng.normal(0, 0.0005, SR)]
        audio = np.concatenate(parts).astype(np.float32)
        ch = chunk_audio(audio, SR, max_s=28.0)
        self.assertTrue(all(b - a <= 28.0 + 1e-6 for a, b in ch))
        self.assertAlmostEqual(ch[0][0], 0.0)
        self.assertAlmostEqual(ch[-1][1], len(audio) / SR, places=3)
        for (a, b), (c, d) in zip(ch, ch[1:]):
            self.assertAlmostEqual(b, c)
        for a, b in ch[:-1]:
            self.assertGreater((b % 5.0), 3.9)

    def test_short_audio_is_one_piece(self):
        self.assertEqual(len(chunk_audio(np.zeros(SR * 10, dtype=np.float32))), 1)

    def test_split_in_two(self):
        rng = np.random.default_rng(1)
        audio = np.concatenate([rng.normal(0, 0.1, SR * 5), rng.normal(0, 0.0003, SR), rng.normal(0, 0.1, SR * 5)]).astype(np.float32)
        a, b = split_in_two(audio, 0.0, 11.0)
        self.assertAlmostEqual(a[1], 5.5, delta=0.7)


class FakeBackend(M.Backend):
    """Stands in for a model: says what it is told to say for each piece, and counts the calls."""
    def __init__(self, script, key="parakeet-v3"):
        super().__init__(key, {"level_audio": False, "parakeet_tail_pad_s": 0.0, "parakeet_recover_gaps": False})
        self.script, self.calls = script, []

    def transcribe_pieces(self, wavs):
        out = []
        for w in wavs:
            self.calls.append(len(w) / SR)
            out.append(self.script(len(w) / SR))
        return out


def speechy(seconds, rng=np.random.default_rng(3)):
    return rng.normal(0, 0.1, int(seconds * SR)).astype(np.float32)


def words_for(n, dur):
    return [{"w": "w%d" % i, "start": i * dur / n, "end": i * dur / n + 0.1, "p": 0.9} for i in range(n)]


class TestDriver(unittest.TestCase):
    def test_times_are_shifted_to_the_recording(self):
        audio = np.concatenate([speechy(20), np.zeros(SR * 2, dtype=np.float32) + 1e-4, speechy(20)])
        b = FakeBackend(lambda d: words_for(int(d * 2.5), d))
        r = M.transcribe_file(b, audio)
        self.assertGreater(r["pieces"], 1)
        self.assertTrue(all(r["words"][i]["start"] <= r["words"][i + 1]["start"] for i in range(len(r["words"]) - 1)))
        self.assertGreater(r["words"][-1]["start"], 20)
        self.assertEqual(r["warnings"], [])

    def test_silent_pieces_are_not_given_to_the_model(self):
        audio = np.zeros(SR * 10, dtype=np.float32) + 1e-5
        b = FakeBackend(lambda d: [{"w": "hallucination", "start": 0, "end": 1, "p": 0.5}])
        r = M.transcribe_file(b, audio)
        self.assertEqual(r["words"], [])
        self.assertEqual(b.calls, [])

    def test_an_empty_piece_is_retried_in_halves(self):
        audio = speechy(20)
        b = FakeBackend(lambda d: [] if d > 15 else words_for(int(d * 2.5), d))
        r = M.transcribe_file(b, audio)
        self.assertGreater(len(r["words"]), 30)
        self.assertEqual(r["warnings"], [])

    def test_a_model_that_stays_silent_gets_a_warning(self):
        r = M.transcribe_file(FakeBackend(lambda d: []), speechy(20))
        self.assertEqual([w["type"] for w in r["warnings"]], ["empty"])

    def test_too_few_words_gets_a_warning(self):
        r = M.transcribe_file(FakeBackend(lambda d: words_for(3, d)), speechy(20))
        self.assertEqual([w["type"] for w in r["warnings"]], ["sparse"])

    def test_models_without_word_times_get_spread_times(self):
        def script(d):
            return [{"w": w, "start": None, "end": None, "p": None} for w in "a bb ccc dddd".split()]
        r = M.transcribe_file(FakeBackend(script, "qwen3-asr-1.7b"), speechy(8))
        self.assertTrue(all(w["approx"] for w in r["words"]))
        self.assertTrue(all(0 <= w["start"] < w["end"] <= 8.01 for w in r["words"]))


class TestModelHelpers(unittest.TestCase):
    def test_tokens_to_words(self):
        toks = [" You", " add", "ress", ",", " he", " said"]
        times = [0.4, 0.64, 0.8, 0.9, 1.0, 1.2]
        lps = [-0.1, -0.2, -0.1, -0.0, -0.0, -0.0]
        w = M.tokens_to_words(toks, times, lps)
        self.assertEqual([x["w"] for x in w], ["You", "address,", "he", "said"])
        self.assertAlmostEqual(w[1]["start"], 0.64)
        self.assertAlmostEqual(w[1]["p"], round(2.718281828 ** -0.3, 3), places=3)
        self.assertLessEqual(w[0]["end"], w[1]["start"])

    def test_language_codes(self):
        self.assertEqual(M.language_code("English"), "en")
        self.assertEqual(M.language_code("fr"), "fr")
        self.assertIsNone(M.language_code(""))

    def test_registry_has_the_requested_models_and_the_fallback_and_not_parakeet_v2(self):
        self.assertEqual(list(M.REGISTRY), ["whisper-large-v3", "parakeet-v3", "qwen3-asr-1.7b", "whisper-large-v3-turbo", "qwen3-asr-0.6b", "granite-speech-4.1-2b"])
        self.assertEqual(M.REGISTRY["whisper-large-v3"]["repo"], "openai/whisper-large-v3")
        self.assertEqual(M.REGISTRY["parakeet-v3"]["repo"], "nvidia/parakeet-tdt-0.6b-v3")
        self.assertEqual(M.REGISTRY["qwen3-asr-1.7b"]["repo"], "Qwen/Qwen3-ASR-1.7B")


class TestQwenCallShape(unittest.TestCase):
    """The Qwen3-ASR package is large, so these tests check, with a stand-in, that it is called as its documentation says."""

    def setUp(self):
        self.calls = {}
        calls = self.calls

        class FakeModel:
            @classmethod
            def from_pretrained(cls, name, **kw):
                calls["load"] = (name, kw)
                return cls()

            def transcribe(self, audio, language=None, return_time_stamps=False, **kw):
                calls["transcribe"] = (audio, language, return_time_stamps)
                out = []
                for _ in audio:
                    r = types.SimpleNamespace(text="hello there world", language="English")
                    if return_time_stamps:
                        r.time_stamps = [types.SimpleNamespace(text=t, start_time=i * 0.5, end_time=i * 0.5 + 0.4) for i, t in enumerate(["hello", "there", "world"])]
                    out.append(r)
                return out

        torch = types.ModuleType("torch")
        torch.bfloat16, torch.float32, torch.float16 = "bf16", "f32", "f16"
        torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
        qa = types.ModuleType("qwen_asr")
        qa.Qwen3ASRModel = FakeModel
        self._saved = {k: sys.modules.get(k) for k in ("torch", "qwen_asr")}
        sys.modules["torch"], sys.modules["qwen_asr"] = torch, qa

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    def test_plain_call(self):
        b = M.make_backend("qwen3-asr-1.7b", {"device": "cpu"})
        b.load()
        name, kw = self.calls["load"]
        self.assertEqual(name, "Qwen/Qwen3-ASR-1.7B")
        self.assertEqual(kw["max_new_tokens"], 512)
        self.assertNotIn("forced_aligner", kw)
        out = b.transcribe_pieces([np.zeros(SR, dtype=np.float32)] * 2)
        audio, lang, ts = self.calls["transcribe"]
        self.assertEqual(len(audio), 2)
        self.assertEqual(audio[0][1], SR)
        self.assertEqual(lang, ["English", "English"])
        self.assertFalse(ts)
        self.assertEqual([w["w"] for w in out[0]], ["hello", "there", "world"])
        self.assertIsNone(out[0][0]["start"])

    def test_memory_saving_precision_can_be_chosen(self):
        M.make_backend("qwen3-asr-0.6b", {"device": "cpu"}).load()
        self.assertEqual(self.calls["load"][0], "Qwen/Qwen3-ASR-0.6B")
        self.assertEqual(self.calls["load"][1]["dtype"], "f32")
        M.make_backend("qwen3-asr-0.6b", {"device": "cpu", "qwen_dtype": "bfloat16"}).load()
        self.assertEqual(self.calls["load"][1]["dtype"], "bf16")

    def test_with_word_times(self):
        b = M.make_backend("qwen3-asr-1.7b", {"device": "cpu", "qwen_timestamps": True})
        b.load()
        self.assertEqual(self.calls["load"][1]["forced_aligner"], "Qwen/Qwen3-ForcedAligner-0.6B")
        out = b.transcribe_pieces([np.zeros(SR, dtype=np.float32)])
        self.assertEqual(out[0][1]["start"], 0.5)


def make_wav(path, seconds=3.0):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000)
        f.writeframes((np.random.default_rng(0).normal(0, 3000, int(16000 * seconds))).astype("<i2").tobytes())


class TestTiming(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        sil = lambda s: rng.normal(0, 0.0004, int(s * SR))
        sp = lambda s: rng.normal(0, 0.1, int(s * SR))
        self.audio = np.concatenate([sil(1.0), sp(0.5), sil(2.0), sp(0.6), sil(1.0)]).astype(np.float32)
        self.db = frame_db(self.audio)

    def test_a_word_started_early_in_a_pause_is_moved_to_the_sound(self):
        out = refine_times([{"start": 0.2, "end": 1.5}, {"start": 3.5, "end": 4.1}], self.db)
        self.assertAlmostEqual(out[0][0], 1.0, delta=0.06)
        self.assertAlmostEqual(out[1][0], 3.5, delta=0.06)

    def test_a_word_stretched_across_a_pause_is_cut_back(self):
        out = refine_times([{"start": 1.0, "end": 3.4}], self.db)
        self.assertAlmostEqual(out[0][1], 1.5, delta=0.1)

    def test_words_inside_continuous_speech_are_left_alone(self):
        words = [{"start": 1.0, "end": 1.2}, {"start": 1.2, "end": 1.5}]
        self.assertEqual(refine_times(words, self.db), [(1.0, 1.2), (1.2, 1.5)])

    def test_order_is_kept_and_nothing_is_shorter_than_60_ms(self):
        out = refine_times([{"start": 0.0, "end": 0.5}, {"start": 0.5, "end": 0.9}, {"start": 1.0, "end": 1.05}], self.db)
        self.assertTrue(all(e - s >= 0.059 for s, e in out))
        self.assertTrue(all(out[i][0] <= out[i + 1][0] + 1e-9 for i in range(len(out) - 1)))

    def test_no_words_or_very_short_audio(self):
        self.assertEqual(refine_times([], self.db), [])
        self.assertEqual(refine_times([{"start": 0, "end": 1}], np.zeros(3)), [(0, 1)])


class TestGraniteCallShape(unittest.TestCase):
    """Checked with a stand-in, because the real model is 2 billion parameters."""

    class T:
        def __init__(self, shape): self.shape = shape
        def unsqueeze(self, i): return TestGraniteCallShape.T((1,) + tuple(self.shape))
        def __getitem__(self, k): return TestGraniteCallShape.T((self.shape[-1] - (k[1].start or 0),))

    def setUp(self):
        T, outer = self.T, self
        outer.seen = {}

        class Inputs(dict):
            def to(self, d): return self

        class Tok:
            def apply_chat_template(self, chat, tokenize, add_generation_prompt):
                outer.seen["chat"] = chat
                return "PROMPT:" + chat[0]["content"]
            def batch_decode(self, new, add_special_tokens, skip_special_tokens): return ["Hello there, world."]

        class Proc:
            tokenizer = Tok()
            @classmethod
            def from_pretrained(cls, name): outer.seen["proc"] = name; return cls()
            def __call__(self, prompt, wav, device=None, return_tensors=None):
                outer.seen["prompt"], outer.seen["wav_shape"] = prompt, tuple(wav.shape)
                return Inputs(input_ids=T((1, 10)))

        class Model:
            @classmethod
            def from_pretrained(cls, name, device_map=None, torch_dtype=None): outer.seen["model"] = name; return cls()
            def generate(self, **kw): outer.seen["gen"] = {k: v for k, v in kw.items() if k != "input_ids"}; return T((1, 25))

        torch = types.ModuleType("torch")
        torch.bfloat16, torch.float32 = "bf16", "f32"
        torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
        torch.from_numpy = lambda a: T(a.shape)
        tf = types.ModuleType("transformers")
        tf.AutoProcessor, tf.AutoModelForSpeechSeq2Seq = Proc, Model
        self._saved = {k: sys.modules.get(k) for k in ("torch", "transformers")}
        sys.modules["torch"], sys.modules["transformers"] = torch, tf

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v

    def test_it_follows_the_model_card(self):
        b = M.make_backend("granite-speech-4.1-2b", {"device": "cpu"})
        b.load()
        out = b.transcribe_pieces([np.zeros(SR * 2, dtype=np.float32)])
        self.assertEqual(self.seen["model"], "ibm-granite/granite-speech-4.1-2b")
        self.assertIn("<|audio|>transcribe the speech with proper punctuation and capitalization.", self.seen["prompt"])
        self.assertEqual(self.seen["wav_shape"], (1, SR * 2))
        self.assertEqual(self.seen["gen"]["num_beams"], 1)
        self.assertFalse(self.seen["gen"]["do_sample"])
        self.assertEqual([w["w"] for w in out[0]], ["Hello", "there,", "world."])

    def test_availability_is_checked_without_importing_the_big_packages(self):
        import time
        before = set(sys.modules)
        t0 = time.time()
        M.available_backends()
        self.assertLess(time.time() - t0, 2.0)
        self.assertEqual({"qwen_asr", "torch", "transformers"} & (set(sys.modules) - before), set())

    def test_it_is_the_optional_replacement_not_a_default(self):
        self.assertTrue(M.REGISTRY["granite-speech-4.1-2b"]["optional"])
        from checker.store import DEFAULTS
        self.assertNotIn("granite-speech-4.1-2b", DEFAULTS["requested"])
        self.assertEqual(DEFAULTS["requested"], ["whisper-large-v3", "qwen3-asr-0.6b", "parakeet-v3"])
        self.assertEqual(M.REGISTRY["granite-speech-4.1-2b"]["repo"], "ibm-granite/granite-speech-4.1-2b")


class TestSmallerModelsAndKeepLoaded(unittest.TestCase):
    def test_the_smaller_alternatives_exist_and_are_not_run_unless_chosen(self):
        for key, repo in (("qwen3-asr-0.6b", "Qwen/Qwen3-ASR-0.6B"), ("whisper-large-v3-turbo", "openai/whisper-large-v3-turbo")):
            self.assertEqual(M.REGISTRY[key]["repo"], repo)
            self.assertTrue(M.REGISTRY[key]["optional"])
        self.assertEqual(M.REGISTRY["qwen3-asr-1.7b"]["smaller"], "qwen3-asr-0.6b")
        self.assertEqual(M.REGISTRY["whisper-large-v3"]["smaller"], "whisper-large-v3-turbo")

    def test_download_sizes_are_stated_honestly(self):
        for key in ("qwen3-asr-1.7b", "qwen3-asr-0.6b", "granite-speech-4.1-2b", "whisper-large-v3", "whisper-large-v3-turbo", "parakeet-v3"):
            self.assertRegex(M.REGISTRY[key]["download"], r"about [\d.]+ GB")
        self.assertNotIn("several GB", " ".join(v["download"] for v in M.REGISTRY.values()))

    def test_whisper_turbo_uses_its_own_weights_and_large_v3_uses_the_setting(self):
        seen = []
        fw = types.ModuleType("faster_whisper")
        fw.WhisperModel = lambda name, **kw: seen.append(name) or object()
        saved = sys.modules.get("faster_whisper")
        sys.modules["faster_whisper"] = fw
        try:
            M.make_backend("whisper-large-v3-turbo", {"device": "cpu", "whisper_model": "small.en"}).load()
            M.make_backend("whisper-large-v3", {"device": "cpu", "whisper_model": "small.en"}).load()
        finally:
            if saved is None: sys.modules.pop("faster_whisper", None)
            else: sys.modules["faster_whisper"] = saved
        self.assertEqual(seen, ["large-v3-turbo", "small.en"])

    def test_models_stay_loaded_between_recordings_and_can_be_freed(self):
        from checker import runner
        loads, closes = [], []

        class FB(M.Backend):
            def load(self): loads.append(self.key)
            def close(self): closes.append(self.key)
        real = runner.make_backend
        runner.make_backend = lambda key, s: FB(key, s)
        runner.release_models()
        try:
            for _ in range(3):
                runner.get_backend("parakeet-v3", {}, keep=2, log=lambda m: None)
            self.assertEqual(loads, ["parakeet-v3"])
            runner.get_backend("whisper-large-v3", {}, keep=2, log=lambda m: None)
            runner.get_backend("qwen3-asr-1.7b", {}, keep=2, log=lambda m: None)
            self.assertEqual(closes, ["parakeet-v3"])
            self.assertEqual(runner.release_models(), 2)
            self.assertEqual(sorted(closes), ["parakeet-v3", "qwen3-asr-1.7b", "whisper-large-v3"])
            before = len(loads)
            runner.get_backend("parakeet-v3", {}, keep=0, log=lambda m: None)
            runner.get_backend("parakeet-v3", {}, keep=0, log=lambda m: None)
            self.assertEqual(len(loads) - before, 2)
        finally:
            runner.make_backend = real
            runner.release_models()


class TestPageScript(unittest.TestCase):
    """A guard against a broken page: every function the page calls must exist, and every element it looks up must be in the HTML."""

    def setUp(self):
        base = Path(__file__).resolve().parent.parent / "static"
        self.js = (base / "app.js").read_text(encoding="utf-8")
        self.html = (base / "index.html").read_text(encoding="utf-8")

    def test_every_called_function_is_defined(self):
        import re
        code = re.sub(r"/\*.*?\*/", "", self.js, flags=re.S)
        code = re.sub(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|`(?:\\.|[^`\\])*`', '""', code)
        code = re.sub(r"//[^\n]*", "", code)
        defined = set(re.findall(r"function\s+([A-Za-z_$][\w$]*)\s*\(", code)) | set(re.findall(r"(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=", code))
        builtin = {"if", "for", "while", "switch", "catch", "function", "return", "typeof", "alert", "confirm", "fetch", "setTimeout", "requestAnimationFrame",
                   "parseInt", "parseFloat", "isNaN", "String", "Math", "Object", "Array", "Set", "JSON", "Promise", "Error", "Number", "Boolean", "Date", "Blob", "FormData", "async", "await"}
        called = set(re.findall(r"(?<![.\w$])([A-Za-z_$][\w$]*)\(", code)) - builtin
        self.assertEqual(sorted(c for c in called if c not in defined), [])

    def test_every_looked_up_element_exists_in_the_page(self):
        import re
        ids = set(re.findall(r'\$\("#([\w-]+)"\)', self.js))
        in_html = set(re.findall(r'id="([\w-]+)"', self.html))
        made_in_script = {"audio", "tip", "res-clips", "rm-", "colab-dl", "colab-dl-msg", "colab-file", "colab-msg", "next-n", "next-gold", "next-finish"}
        self.assertEqual(sorted(i for i in ids if i not in in_html and i not in made_in_script), [])


class TestEndOfAudioFix(unittest.TestCase):
    def test_room_tone_comes_from_the_recordings_own_quiet_and_has_no_clicks(self):
        rng = np.random.default_rng(0)
        a = np.concatenate([rng.normal(0, 0.1, SR * 3), rng.normal(0, 0.001, SR), rng.normal(0, 0.1, SR * 3)]).astype(np.float32)
        tone = M.room_tone(a, M.block_db(a), 1.5)
        self.assertEqual(len(tone), int(1.5 * SR))
        self.assertLess(float(np.sqrt(np.mean(tone ** 2))), 0.003)
        self.assertLess(float(np.max(np.abs(np.diff(tone)))), 0.02)

    def test_no_quiet_part_means_no_room_tone(self):
        a = np.random.default_rng(1).normal(0, 0.1, SR * 6).astype(np.float32)
        self.assertIsNone(M.room_tone(a, M.block_db(a), 1.5))

    def test_the_tail_is_added_and_words_heard_inside_it_are_dropped(self):
        rng = np.random.default_rng(2)
        audio = np.concatenate([rng.normal(0, 0.1, SR * 5), rng.normal(0, 0.0004, SR * 2)]).astype(np.float32)
        seen = []

        class Tail(M.Backend):
            def __init__(self):
                super().__init__("parakeet-v3", {"level_audio": False, "parakeet_recover_gaps": False, "parakeet_tail_pad_s": 1.5})
            def transcribe_pieces(self, wavs):
                seen.append(len(wavs[0]) / SR)
                return [[{"w": "real", "start": 1.0, "end": 1.3, "p": 0.9}, {"w": "invented", "start": len(wavs[0]) / SR - 0.5, "end": len(wavs[0]) / SR - 0.2, "p": 0.5}]]
        r = M.transcribe_file(Tail(), audio)
        self.assertAlmostEqual(seen[0], 7.0 + 1.5, places=1)
        self.assertEqual([w["w"] for w in r["words"]], ["real"])

    def test_no_model_gets_any_extra_processing_by_default(self):
        for k in M.REGISTRY:
            be = M.make_backend(k)
            self.assertEqual(be.tail_pad, 0.0, k)
            self.assertEqual(be.lookahead, 0.0, k)
            self.assertFalse(be.recover_gaps, k)
        self.assertEqual(M.make_backend("parakeet-v3", {"parakeet_tail_pad_s": 1.5}).tail_pad, 1.5)


class TestPageHasWhatWasAskedFor(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parent.parent / "static"
        self.html = (base / "index.html").read_text(encoding="utf-8")
        self.js = (base / "app.js").read_text(encoding="utf-8")

    def test_a_button_checks_just_the_open_recording(self):
        self.assertIn('id="btn-check-clip"', self.html)
        self.assertIn("Check this clip again", self.html)
        self.assertIn('$("#btn-check-clip").onclick = checkClipAgain', self.js)
        self.assertIn('runForClip(ready.map(m => m.key), true)', self.js)

    def test_the_filter_has_compared_and_not_compared(self):
        self.assertIn('<option value="compared">', self.html)
        self.assertIn('<option value="notcompared">', self.html)
        self.assertIn('fh === "compared" && !c.compared', self.js)

    def test_the_colab_steps_are_shown_with_the_notebook_cells(self):
        for text in ("Download the package", "Unzip it", "Open Colab", "graphics card", "Run cell 1", "Run cell 2", "If Colab stops half way", "Bring the results back", "Download it again", "Transcribe next 100"):
            self.assertIn(text, self.js + self.html)
        from checker import colab
        code = [c for c in colab.notebook(["parakeet-v3"])["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code), 2)
        self.assertNotIn("Transcribe next 50", self.js + self.html)

    def test_the_help_window_is_a_full_walkthrough(self):
        for text in ("What goes where", "Get the models&#x27; transcripts" if False else "Get the models", "Read one recording", "Compare (Compare tab", "All recordings (Results and comparisons)", "A sensible order of work", "Google Colab, step by step"):
            self.assertIn(text, self.html)


class TestProgramAndPageMatch(unittest.TestCase):
    """A page that is newer than the running program caused a bare 404 on the Colab download. The two now check each other."""

    def test_the_page_and_the_program_have_the_same_version(self):
        import re
        from checker.version import VERSION
        js = (Path(__file__).resolve().parent.parent / "static" / "app.js").read_text(encoding="utf-8")
        self.assertEqual(re.search(r'const PAGE_VERSION = "([^"]+)"', js).group(1), VERSION)

    def test_a_mismatch_is_announced_in_plain_words_and_the_download_explains_a_404(self):
        js = (Path(__file__).resolve().parent.parent / "static" / "app.js").read_text(encoding="utf-8")
        html = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="version-warning"', html)
        self.assertIn("different versions", js)
        self.assertIn("close the black Command Prompt window", js)
        self.assertIn("r.status === 404", js)
        self.assertIn("it is an older copy than this page", js)


class TestDeepCheck(unittest.TestCase):
    """An installed package that cannot be loaded (a version clash, as with huggingface-hub) must not be reported as ready."""

    def test_a_package_that_imports_is_fine_and_one_that_fails_is_described(self):
        self.assertIsNone(M._import_problem("json"))
        d = tempfile.mkdtemp()
        (Path(d) / "broken_pkg_for_test.py").write_text("from huggingface_hub import a_name_that_is_not_there_in_this_version\n")
        sys.path.insert(0, d)
        try:
            problem = M._import_problem("broken_pkg_for_test")
        finally:
            sys.path.remove(d)
            sys.modules.pop("broken_pkg_for_test", None)
        self.assertIn("cannot import name", problem)
        self.assertLess(len(problem), 400)

    def test_deep_check_marks_a_model_that_cannot_be_loaded_as_not_ready(self):
        real = M._import_problem
        M._import_problem = lambda name: "ImportError: cannot import name 'x' from 'huggingface_hub'" if name == "faster_whisper" else real(name)
        try:
            quick, deep = M.available_backends(), M.available_backends(deep=True)
        finally:
            M._import_problem = real
        if M._has_package("faster_whisper"):
            self.assertTrue(quick["whisper-large-v3"]["ok"])
            self.assertFalse(deep["whisper-large-v3"]["ok"])
            self.assertIn("huggingface_hub", deep["whisper-large-v3"]["error"])
            self.assertIn("faster-whisper", deep["whisper-large-v3"]["install"])

    def test_the_command_line_check_runs_and_names_every_model(self):
        root = Path(__file__).resolve().parent.parent
        p = subprocess.run([sys.executable, "-W", "ignore", "run_models.py", "--check"], cwd=root, capture_output=True, text=True, timeout=240)
        for key in M.REGISTRY:
            self.assertIn(M.REGISTRY[key]["label"], p.stdout)
        self.assertIn("Graphics card", p.stdout)
        self.assertTrue(all(w in p.stdout for w in ("ready", "not installed")) or "ready" in p.stdout)


class TestGpuLibraries(unittest.TestCase):
    def test_the_usual_cuda_library_errors_get_a_plain_explanation(self):
        for msg in ("Library libcublas.so.12 is not found or cannot be loaded", "Could not load library libcudnn_ops.so.9", "CUDA failed: library not found"):
            self.assertIn("nvidia-cublas-cu12", M.gpu_library_hint(msg))
        self.assertEqual(M.gpu_library_hint("file not found: x.wav"), "")
        self.assertEqual(M.gpu_library_hint(""), "")

    def _fake_faster_whisper(self, transcribe):
        fw = types.ModuleType("faster_whisper")
        class Model:
            def __init__(self, name, **kw): self.name, self.kw = name, kw
            def transcribe(self, *a, **k): return transcribe()
        fw.WhisperModel = Model
        self._saved = sys.modules.get("faster_whisper")
        sys.modules["faster_whisper"] = fw

    def tearDown(self):
        if hasattr(self, "_saved"):
            if self._saved is None: sys.modules.pop("faster_whisper", None)
            else: sys.modules["faster_whisper"] = self._saved

    def test_whisper_on_the_gpu_is_tried_at_load_and_a_missing_library_is_explained(self):
        def boom(): raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
        self._fake_faster_whisper(boom)
        with self.assertRaises(RuntimeError) as cm:
            M.make_backend("whisper-large-v3", {"device": "cuda"}).load()
        text = str(cm.exception)
        self.assertIn("could not use the graphics card", text)
        self.assertIn("libcublas.so.12", text)
        self.assertIn("LD_LIBRARY_PATH", text)

    def test_whisper_on_the_gpu_works_when_the_libraries_are_there(self):
        self._fake_faster_whisper(lambda: (iter([]), None))
        b = M.make_backend("whisper-large-v3", {"device": "cuda"}); b.load()
        self.assertEqual(b.device, "cuda")
        self.assertEqual(b.model.kw["compute_type"], "float16")

    def test_the_script_prepares_the_libraries_and_works_without_them(self):
        import colab_run
        calls = []
        real_pip = colab_run.pip
        colab_run.pip = lambda *packages, required=True: calls.append(packages) or True
        try:
            colab_run.install()
        finally:
            colab_run.pip = real_pip
        flat = [p for call in calls for p in call]
        self.assertIn("nvidia-cublas-cu12", flat)
        self.assertIn("nvidia-cudnn-cu12==9.*", flat)
        self.assertLess(flat.index("faster-whisper"), flat.index("qwen-asr"))
        self.assertEqual([c for c in calls if "qwen-asr" in c], [("qwen-asr",)])
        saved = os.environ.get("LD_LIBRARY_PATH")
        try:
            os.environ.pop("LD_LIBRARY_PATH", None)
            self.assertNotIn("nvidia", colab_run.runtime_environment().get("LD_LIBRARY_PATH", ""))
            d = Path(tempfile.mkdtemp())
            for sub in ("cublas", "cudnn"):
                (d / "nvidia" / sub / "lib").mkdir(parents=True)
            sys.path.insert(0, str(d))
            try:
                env = colab_run.runtime_environment()
            finally:
                sys.path.remove(str(d))
                for k in [k for k in sys.modules if k == "nvidia" or k.startswith("nvidia.")]:
                    sys.modules.pop(k, None)
            self.assertIn("cublas", env["LD_LIBRARY_PATH"])
            self.assertIn("cudnn", env["LD_LIBRARY_PATH"])
            self.assertNotIn("nvidia", os.environ.get("LD_LIBRARY_PATH", ""))
        finally:
            if saved is None: os.environ.pop("LD_LIBRARY_PATH", None)
            else: os.environ["LD_LIBRARY_PATH"] = saved


class TestGapRecovery(unittest.TestCase):
    """Speech that the model skipped is found and transcribed again on its own."""

    def audio(self):
        rng = np.random.default_rng(5)
        quiet = lambda s: rng.normal(0, 0.0005, int(s * SR))
        loud = lambda s: rng.normal(0, 0.1, int(s * SR))
        return np.concatenate([quiet(1.0), loud(10.0), quiet(1.0)]).astype(np.float32)

    class GivesUp(M.Backend):
        """Like a model that writes words for the first few seconds of a long input and then stops, but copes with a short input."""
        def __init__(self, recover=True):
            super().__init__("parakeet-v3", {"level_audio": False, "parakeet_tail_pad_s": 0.0, "parakeet_recover_gaps": recover})
        def load(self): pass
        def transcribe_pieces(self, wavs):
            out = []
            for w in wavs:
                n = len(w) / SR
                times = [1.2, 2.2, 3.2, 4.2] if n > 8 else [0.6 + i for i in range(int(n - 1))]
                out.append([{"w": "w", "start": t, "end": t + 0.3, "p": 0.9} for t in times])
            return out

    def test_the_stretch_after_the_model_gave_up_is_transcribed_again(self):
        r = M.transcribe_file(self.GivesUp(recover=True), self.audio())
        starts = [w["start"] for w in r["words"]]
        self.assertGreater(max(starts), 8.0)
        self.assertEqual(starts, sorted(starts))
        self.assertEqual(len(starts), len(set(round(s, 2) for s in starts)))
        rec = [w for w in r["warnings"] if w["type"] == "recovered"]
        self.assertEqual(len(rec), 1)
        self.assertGreater(rec[0]["end"] - rec[0]["start"], 5.0)
        self.assertIn("transcribed again on its own", rec[0]["note"])

    def test_with_recovery_off_nothing_is_added(self):
        r = M.transcribe_file(self.GivesUp(recover=False), self.audio())
        self.assertEqual(len(r["words"]), 4)
        self.assertEqual([w for w in r["warnings"] if w["type"] == "recovered"], [])

    def test_nothing_is_added_when_the_words_already_cover_the_speech(self):
        db = np.full(120, -70.0); db[10:110] = -25.0
        words = [{"start": i * 0.5, "end": i * 0.5 + 0.3} for i in range(2, 22)]
        self.assertEqual(M.uncovered_speech(db, -70.0, words), [])

    def test_a_stretch_with_sound_and_no_words_is_found_and_short_ones_are_ignored(self):
        db = np.full(120, -70.0); db[10:110] = -25.0
        found = M.uncovered_speech(db, -70.0, [{"start": 1.0, "end": 1.4}, {"start": 4.5, "end": 5.0}])
        self.assertEqual(len(found), 2)
        self.assertAlmostEqual(found[1][1], 11.0, delta=0.2)
        self.assertEqual(M.uncovered_speech(db, -70.0, [{"start": i * 0.5, "end": i * 0.5 + 0.3} for i in range(2, 21)]), [])
        self.assertEqual(M.uncovered_speech(np.array([]), -70.0, []), [])





class _Cfg(dict):
    def model_settings(self): return dict(M.DEFAULT_SETTINGS)


class TestScrollAndRunButtons(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parent.parent / "static"
        self.js = (base / "app.js").read_text(encoding="utf-8")
        self.html = (base / "index.html").read_text(encoding="utf-8")

    def test_manual_scrolling_switches_scroll_along_off(self):
        self.assertIn('id="scroll-note"', self.html)
        for text in ("youScrolled", '"wheel"', '"touchmove"', "Scroll along is off because the page was scrolled", '"PageDown"'):
            self.assertIn(text, self.js)

    def test_recovered_stretches_are_shown_apart_from_possible_gaps(self):
        self.assertIn("Recovered automatically", self.js)
        self.assertIn('w.type === "recovered"', self.js)


class TestCountResults(unittest.TestCase):
    """count_results.py reports which recordings have results and changes nothing."""

    def test_it_counts_recordings_with_results_and_gold_and_changes_nothing(self):
        root = Path(__file__).resolve().parent.parent
        tmp = tempfile.TemporaryDirectory()
        t = Path(tmp.name) / "p"
        import shutil
        shutil.copytree(root, t, ignore=shutil.ignore_patterns("tests", "__pycache__", "data", "workspace", "gold_transcripts", ".venv"))
        if not (t / "config.json").exists():
            (t / "config.json").write_text("{}")
        for n in ("501", "993", "1001"):
            make_wav(t / "data" / "audio" / "spk" / ("%s - Title.wav" % n))
            (t / "data" / "transcripts" / "spk").mkdir(parents=True, exist_ok=True)
            (t / "data" / "transcripts" / "spk" / ("%s.txt" % n)).write_text("hello there")
        (t / "gold_transcripts" / "spk").mkdir(parents=True)
        (t / "gold_transcripts" / "spk" / "501.txt").write_text("hello there friend")
        (t / "gold_transcripts" / "spk" / "1001.txt").write_text("hello again")
        res = {"words": [{"w": "x", "start": 0.1, "end": 0.3}], "warnings": [], "duration": 1.0}
        for key, ids in (("whisper-large-v3", ["spk__501_-_Title", "spk__993_-_Title"]), ("parakeet-v3", ["spk__501_-_Title"])):
            (t / "workspace" / "models" / key).mkdir(parents=True, exist_ok=True)
            for i in ids:
                (t / "workspace" / "models" / key / (i + ".json")).write_text(json.dumps(res))
        before = sorted((str(p.relative_to(t)), p.stat().st_size) for p in t.rglob("*") if p.is_file() and "__pycache__" not in str(p))
        env = {k: v for k, v in os.environ.items() if k != "ASR_COMPARE_CONFIG"}
        out = subprocess.run([sys.executable, "-W", "ignore", "count_results.py"], cwd=t, capture_output=True, text=True, env=env).stdout
        self.assertIn("Recordings found: 3", out)
        self.assertIn("'Compared' filter shows): 2", out)
        self.assertIn("with a gold transcript: 1    without it: 1", out)
        self.assertIn("with a result from ALL of", out)
        self.assertIn("Gold transcripts: 2 in total, 1 of them have model results, 1 still have none.", out)
        self.assertIn("spk/501 - Title", out)
        after = sorted((str(p.relative_to(t)), p.stat().st_size) for p in t.rglob("*") if p.is_file() and "__pycache__" not in str(p))
        self.assertEqual(after, before)
        tmp.cleanup()


class TestParakeetPunctuation(unittest.TestCase):
    def test_a_full_stop_stamped_after_a_pause_does_not_stretch_the_word(self):
        w = M.tokens_to_words([" end", ".", " Next"], [1.0, 4.0, 4.1], [-0.1, -0.1, -0.1])
        self.assertEqual(w[0]["w"], "end.")
        self.assertLess(w[0]["end"], 1.5)


class TestServiceAndServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        for d in ("audio", "transcripts", "gold", "ws"):
            (t / d).mkdir()
        for name in ("rec1", "rec2"):
            make_wav(t / "audio" / (name + ".wav"))
        (t / "transcripts" / "rec1.txt").write_text("We went to the shop, and then we left.")
        (t / "transcripts" / "rec2.txt").write_text("Hello there everyone.")
        cls.t = t
        cfg = {"audio_dir": str(t / "audio"), "transcript_dir": str(t / "transcripts"), "workspace_dir": str(t / "ws"),
               "gold_dir": str(t / "gold"), "ignore_fillers": True, "models": list(M.REGISTRY), "settings": {}, "port": 8765}
        (t / "config.json").write_text(json.dumps(cfg))
        os.environ["ASR_COMPARE_CONFIG"] = str(t / "config.json")
        sys.modules.pop("app", None)
        cls.app_mod = importlib.import_module("app")
        cls.client = cls.app_mod.create_app().test_client()
        cls.ws, cls.svc = cls.app_mod.ws, cls.app_mod.svc
        cls.cid = [p["id"] for p in cls.svc.pairs if p["name"] == "rec1"][0]

        def res(key, text):
            ws = [{"w": w, "start": i * 0.4, "end": i * 0.4 + 0.3, "p": 0.9} for i, w in enumerate(text.split())]
            return {"model": key, "words": ws, "duration": 3.0, "warnings": [], "timed": True}
        cls.ws.save_model_result("whisper-large-v3", cls.cid, res("whisper-large-v3", "We went to the shop and then we left"))
        cls.ws.save_model_result("qwen3-asr-1.7b", cls.cid, res("qwen3-asr-1.7b", "We went to a shop and then we left"))
        cls.ws.save_model_result("parakeet-v3", cls.cid, dict(res("parakeet-v3", "We went to the shop then we left"),
                                                             warnings=[{"type": "sparse", "start": 0.0, "end": 3.0, "note": "few words"}]))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        os.environ.pop("ASR_COMPARE_CONFIG", None)
        sys.modules.pop("app", None)

    def setUp(self):
        self.ws.release_waiting()

    def tearDown(self):
        self.ws.release_waiting()

    def review(self, **body):
        return self.client.post("/api/clip/%s/review" % self.cid, json=body).get_json()

    def test_clip_list_and_state(self):
        rows = self.client.get("/api/clips").get_json()
        self.assertEqual(len(rows), 2)
        r1 = [r for r in rows if r["name"] == "rec1"][0]
        self.assertEqual(len(r1["models"]), 3)
        self.assertNotIn("status", r1)
        st = self.client.get("/api/state").get_json()
        self.assertEqual([m["key"] for m in st["models"]][:3], ["whisper-large-v3", "qwen3-asr-0.6b", "parakeet-v3"])
        self.assertEqual(sorted(m["key"] for m in st["models"]), sorted(M.REGISTRY))
        self.assertNotIn("gold_target", st)
        self.assertTrue([m for m in st["models"] if m["key"] == "granite-speech-4.1-2b"][0]["optional"])

    def test_review_shows_every_source_with_its_name(self):
        r = self.review()
        self.assertEqual([s["key"] for s in r["sources"]], ["whisper-large-v3", "parakeet-v3", "qwen3-asr-1.7b", "original"])
        self.assertEqual(r["sources"][0]["label"], "Whisper large-v3")
        self.assertEqual(r["sources"][0]["repo"], "openai/whisper-large-v3")
        text = " ".join(t for t, _ in r["consensus_tokens"])
        self.assertIn("the shop", text)
        self.assertIn("parakeet-v3", r["warnings"])
        r2 = self.review(weights={"qwen3-asr-1.7b": 20})
        self.assertIn("a shop", " ".join(t for t, _ in r2["consensus_tokens"]))

    def test_word_times_never_run_backwards(self):
        s = [c["s"] for c in self.review()["alignment"]["columns"]]
        self.assertTrue(all(a <= b for a, b in zip(s, s[1:])))

    def test_swapping_one_requested_model_for_another_from_the_page(self):
        st = self.client.get("/api/state").get_json()
        q = [m for m in st["models"] if m["key"] == "qwen3-asr-0.6b"][0]
        self.assertFalse(q["optional"])
        self.assertTrue([m for m in st["models"] if m["key"] == "qwen3-asr-1.7b"][0]["optional"])
        self.assertEqual([m for m in st["models"] if m["key"] == "qwen3-asr-1.7b"][0]["smaller"], "qwen3-asr-0.6b")
        try:
            r = self.client.post("/api/requested", json={"replace": "qwen3-asr-0.6b", "with": "qwen3-asr-1.7b"}).get_json()
            self.assertEqual(r["requested"], ["whisper-large-v3", "qwen3-asr-1.7b", "parakeet-v3"])
            st = self.client.get("/api/state").get_json()
            self.assertFalse([m for m in st["models"] if m["key"] == "qwen3-asr-1.7b"][0]["optional"])
            self.assertEqual(self.client.post("/api/requested", json={"replace": "granite-speech-4.1-2b", "with": "qwen3-asr-0.6b"}).status_code, 400)
        finally:
            (self.ws.root / "requested.json").unlink()
        self.assertEqual(self.ws.requested(self.app_mod.cfg), ["whisper-large-v3", "qwen3-asr-0.6b", "parakeet-v3"])
        self.assertEqual(self.client.post("/api/release", json={}).get_json(), {"released": 0})

    def test_there_is_nothing_to_save(self):
        self.assertEqual(self.client.post("/api/clip/%s/save" % self.cid, json={}).status_code, 404)
        self.assertEqual(self.client.post("/api/clip/%s/status" % self.cid, json={}).status_code, 404)
        r = self.review()
        self.assertNotIn("draft", r)

    def test_gold_is_read_from_the_folder_and_never_votes(self):
        (self.t / "gold" / "rec1.txt").write_text("We went to the shop and then we left.")
        try:
            r = self.review()
            self.assertIn("gold", [s["key"] for s in r["sources"]])
            self.assertEqual(r["weights"]["gold"], 0.0)
            self.assertEqual(self.client.get("/api/state").get_json()["gold"], 1)
            d = self.client.post("/api/clip/%s/compare" % self.cid, json={"a": "gold", "b": "original"}).get_json()
            self.assertEqual(d["stats"]["wer"], 0.0 + d["stats"]["errors"] / d["stats"]["n_ref"])
        finally:
            (self.t / "gold" / "rec1.txt").unlink()

    def test_compare_any_two(self):
        for a, b in (("original", "whisper-large-v3"), ("qwen3-asr-1.7b", "parakeet-v3"), ("consensus", "original")):
            d = self.client.post("/api/clip/%s/compare" % self.cid, json={"a": a, "b": b}).get_json()
            self.assertGreaterEqual(d["stats"]["wer"], 0)
        bad = self.client.post("/api/clip/%s/compare" % self.cid, json={"a": "gold", "b": "original"})
        self.assertEqual(bad.status_code, 400)

    def test_every_source_scored_against_a_chosen_reference(self):
        d = self.client.post("/api/clip/%s/reference" % self.cid, json={"ref": "original"}).get_json()
        self.assertEqual(d["ref_label"], "Original (silver)")
        self.assertEqual([r["key"] for r in d["rows"]], ["whisper-large-v3", "parakeet-v3", "qwen3-asr-1.7b", "consensus"])
        self.assertTrue(all("wer" in r and "kappa" in r for r in d["rows"]))
        self.assertEqual(self.client.post("/api/clip/%s/reference" % self.cid, json={"ref": "gold"}).status_code, 400)

    def test_matrix(self):
        m = self.client.post("/api/clip/%s/matrix" % self.cid, json={}).get_json()
        self.assertEqual(len(m["rows"]), len(m["keys"]))
        self.assertIsNone(m["rows"][0][0])

    def test_playback_copy_has_exactly_the_same_length_as_the_recording(self):
        p = self.svc.playback_file(self.svc.by_id[self.cid])
        with wave.open(p) as f:
            self.assertEqual(f.getframerate(), 16000)
            self.assertAlmostEqual(f.getnframes() / 16000, 3.0, places=2)

    def test_audio_supports_seeking(self):
        self.assertEqual(self.client.get("/api/clip/%s/audio" % self.cid, headers={"Range": "bytes=0-99"}).status_code, 206)

    def test_standard_tables(self):
        from checker.tables import compute_tables
        t = compute_tables(self.svc, log=lambda m: None)
        self.assertEqual(len(t["t1"]["rows"]), 3)
        self.assertTrue(all(r["clips"] == 1 for r in t["t1"]["rows"]))
        self.assertTrue((self.ws.root / "tables" / "table_1.csv").exists())
        self.assertEqual(self.client.get("/api/tables.csv").status_code, 200)

    def test_project_wide_comparison_of_anything_with_anything(self):
        r = self.svc.project_compare("original", ["whisper-large-v3", "qwen3-asr-1.7b"])
        self.assertEqual([x["key"] for x in r["rows"]], ["whisper-large-v3", "qwen3-asr-1.7b"])
        self.assertEqual(r["rows"][0]["clips"], 1)
        self.assertEqual(r["ref_label"], "Original (silver)")
        self.assertEqual(len(r["clips"]["qwen3-asr-1.7b"]), 1)
        self.assertEqual(self.svc.project_compare("original", ["granite-speech-4.1-2b"])["rows"], [])
        c = self.svc.project_compare("original", ["consensus_models", "consensus_all"])
        self.assertEqual(len(c["rows"]), 2)

    def test_project_comparison_runs_as_a_job(self):
        import time
        self.assertEqual(self.client.post("/api/project_compare", json={"ref": "original", "hyps": ["qwen3-asr-1.7b"]}).get_json(), {"started": True})
        for _ in range(60):
            time.sleep(0.2)
            if not self.client.get("/api/progress").get_json()["running"]:
                break
        res = self.client.get("/api/project_compare/result").get_json()
        self.assertEqual(res["rows"][0]["key"], "qwen3-asr-1.7b")
        self.assertEqual(self.client.get("/api/project_compare/csv").status_code, 200)
        self.assertEqual(self.client.post("/api/project_compare", json={"ref": "nonsense", "hyps": ["x"]}).status_code, 400)

    def test_review_gives_scores_for_the_box_headers_and_counts_voters(self):
        r = self.review()
        self.assertEqual(r["voters"], 4)
        self.assertIn("vs_silver", r["scores"]["whisper-large-v3"])
        self.assertNotIn("vs_gold", r["scores"]["whisper-large-v3"])
        (self.t / "gold" / "rec1.txt").write_text("We went to the shop and then we left.")
        try:
            r2 = self.review()
            self.assertIn("vs_gold", r2["scores"]["whisper-large-v3"])
            self.assertIn("vs_gold", r2["scores"]["original"])
        finally:
            (self.t / "gold" / "rec1.txt").unlink()

    def test_a_recording_with_no_model_results_still_works(self):
        rec2 = [p["id"] for p in self.svc.pairs if p["name"] == "rec2"][0]
        r = self.client.post("/api/clip/%s/review" % rec2, json={}).get_json()
        self.assertEqual([s["key"] for s in r["sources"]], ["original"])
        self.assertEqual(r["voters"], 1)
        self.assertEqual(self.client.get("/api/state").get_json()["models"][0]["count"], 1)

    def test_installing_a_model_runs_pip_and_reports_back(self):
        import time
        calls = []
        from checker import installer
        real = installer.subprocess.Popen

        class FakePopen:
            def __init__(self, args, **kw):
                calls.append(args)
                import io
                self.stdout = io.StringIO("Collecting faster-whisper\nRequirement already satisfied\n")
            def wait(self): return 0
            def terminate(self): pass
        installer.subprocess.Popen = FakePopen
        try:
            self.assertEqual(self.client.post("/api/install", json={"model": "whisper-large-v3"}).get_json(), {"started": True})
            for _ in range(60):
                time.sleep(0.1)
                if not self.client.get("/api/progress").get_json()["running"]:
                    break
            j = self.client.get("/api/progress").get_json()
            self.assertEqual(j["errors"], [])
            self.assertIn("Requirement already satisfied", j["message"])
            self.assertEqual(calls[0][1:5], ["-m", "pip", "install", "-U"])
            self.assertEqual(calls[0][5:], ["faster-whisper"])
        finally:
            installer.subprocess.Popen = real
        self.assertEqual(self.client.post("/api/install", json={"model": "nonsense"}).status_code, 400)

    def test_a_failed_install_is_reported(self):
        from checker import installer
        real = installer.subprocess.Popen

        class Bad:
            def __init__(self, args, **kw):
                import io
                self.stdout = io.StringIO("ERROR: no matching distribution\n")
            def wait(self): return 1
            def terminate(self): pass
        installer.subprocess.Popen = Bad
        try:
            ok, msg = installer.install_model("qwen3-asr-1.7b", log=lambda m: None)
            self.assertFalse(ok)
            self.assertIn("error", msg)
        finally:
            installer.subprocess.Popen = real

    def test_unknown_recording(self):
        self.assertEqual(self.client.post("/api/clip/nope/review", json={}).status_code, 404)

    def test_compared_means_a_model_has_transcribed_it_and_the_list_fills_in_agreement(self):
        rows = {r["name"]: r for r in self.client.get("/api/clips").get_json()}
        self.assertTrue(rows["rec1"]["compared"])
        self.assertFalse(rows["rec2"]["compared"])
        self.assertEqual(rows["rec2"]["n_sources"], 1)
        self.assertEqual(rows["rec1"]["n_sources"], 4)
        self.assertIsNotNone(rows["rec1"]["agreement"])
        sums = self.svc._summaries_file()
        saved = sums.read_text(encoding="utf-8")
        sums.write_text("{}", encoding="utf-8")
        try:
            again = {r["name"]: r for r in self.client.get("/api/clips").get_json()}
            self.assertIsNotNone(again["rec1"]["agreement"])
        finally:
            sums.write_text(saved, encoding="utf-8")

    def test_importing_from_colab_makes_the_recording_show_as_compared_with_its_agreement(self):
        import io as _io
        rec2 = [p["id"] for p in self.svc.pairs if p["name"] == "rec2"][0]
        good = {"model": "parakeet-v3", "duration": 3.0, "warnings": [],
                "words": [{"w": "hello", "start": 0.1, "end": 0.4, "p": 0.9}, {"w": "there", "start": 0.5, "end": 0.8, "p": 0.9}]}
        buf = _io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("workspace/models/parakeet-v3/%s.json" % rec2, json.dumps(good))
        saved = self.svc._summaries_file().read_text(encoding="utf-8")
        try:
            self.assertEqual(self.client.post("/api/colab/import", data={"file": (_io.BytesIO(buf.getvalue()), "r.zip")}, content_type="multipart/form-data").get_json()["imported"], 1)
            row = [r for r in self.client.get("/api/clips").get_json() if r["name"] == "rec2"][0]
            self.assertTrue(row["compared"])
            self.assertIsNotNone(row["agreement"])
        finally:
            self.ws.model_path("parakeet-v3", rec2).unlink(missing_ok=True)
            self.svc._summaries_file().write_text(saved, encoding="utf-8")

    def test_recordings_are_taken_in_name_order_with_numbers_as_numbers(self):
        from checker.service import Service
        svc = Service.__new__(Service)
        svc.pairs = [{"name": "agnes/1001 - b"}, {"name": "agnes/501 - a"}, {"name": "agnes/93 - c"}, {"name": "agnes/501 - A2"}]
        self.assertEqual([p["name"] for p in svc.natural_order()], ["agnes/93 - c", "agnes/501 - a", "agnes/501 - A2", "agnes/1001 - b"])

    def test_next_pending_never_takes_a_recording_that_a_model_has_already_transcribed(self):
        rec1, rec2 = self.cid, [p["id"] for p in self.svc.pairs if p["name"] == "rec2"][0]
        ids = lambda *a, **k: [p["id"] for p in self.svc.next_pending(*a, **k)]
        three = ["whisper-large-v3", "qwen3-asr-0.6b", "parakeet-v3"]
        self.assertEqual(ids(50, ["whisper-large-v3"]), [rec2])
        self.assertEqual(ids(50, ["whisper-large-v3", "qwen3-asr-0.6b"]), [rec2])
        self.assertEqual(ids(1, three), [rec2])
        self.assertEqual(ids(50, ["parakeet-v3"]), [rec2])
        self.assertEqual(ids(50, three, finish_partial=True), [rec1, rec2])
        old = self.ws.model_result("parakeet-v3", rec1)
        self.ws.save_model_result("parakeet-v3", rec1, old)
        try:
            self.assertEqual(ids(50, ["parakeet-v3"], finish_partial=True), [rec2])
        finally:
            self.ws.save_model_result("parakeet-v3", rec1, old)
        self.assertEqual(self.svc.pending_count(["whisper-large-v3"]), 1)
        self.assertEqual(self.svc.batch_counts(three), {"never": 1, "partial": 1, "waiting": 0})

    def test_transcribe_next_runs_as_a_job_on_the_right_recordings(self):
        import time
        r = self.client.post("/api/run", json={"models": ["granite-speech-4.1-2b"], "next": 1}).get_json()
        self.assertEqual(r["started"], 1)
        self.assertIn("gold", r)
        for _ in range(100):
            time.sleep(0.1)
            if not self.client.get("/api/progress").get_json()["running"]:
                break
        self.assertTrue(any("transformers" in e or "Granite" in e for e in self.client.get("/api/progress").get_json()["errors"]))
        self.client.post("/api/run", json={"models": ["whisper-large-v3"], "next": 0})
        for _ in range(100):
            time.sleep(0.1)
            if not self.client.get("/api/progress").get_json()["running"]:
                break

    def test_gold_recordings_can_be_done_first(self):
        rec1, rec2 = self.cid, [p["id"] for p in self.svc.pairs if p["name"] == "rec2"][0]
        (self.t / "gold" / "rec2.txt").write_text("hello there everyone")
        try:
            self.assertEqual([p["id"] for p in self.svc.next_pending(50, ["whisper-large-v3"], gold_only=True)], [rec2])
            self.assertEqual([p["id"] for p in self.svc.next_pending(50, ["whisper-large-v3"])], [rec2])
            self.assertEqual([p["id"] for p in self.svc.next_pending(50, ["qwen3-asr-0.6b"], gold_only=True)], [rec2])
            self.assertIn(rec1, [p["id"] for p in self.svc.next_pending(50, ["qwen3-asr-0.6b"])])
            self.assertEqual([p["id"] for p in self.svc.next_pending(50, ["qwen3-asr-0.6b"])], [rec2, rec1])
            self.assertEqual([p["id"] for p in self.svc.next_pending(1, ["qwen3-asr-0.6b"])], [rec2])
            self.assertEqual(self.svc.pending_count(["qwen3-asr-0.6b"], gold_only=True), 1)
            self.assertEqual(self.client.get("/api/state").get_json()["gold_pending"], 1)
            chk = self.client.get("/api/colab/export?check=1&gold_only=1&n=50").get_json()
            self.assertEqual(chk["count"], 1)
            self.assertEqual(self.client.get("/api/colab/export?check=1&n=50").get_json()["count"], 1)
            self.assertEqual(self.client.get("/api/colab/export?check=1&n=50&finish_partial=1").get_json()["count"], 2)
            import io as _io
            z = zipfile.ZipFile(_io.BytesIO(self.client.get("/api/colab/export?gold_only=1&n=50").data))
            self.assertEqual([n.split("/")[-1] for n in z.namelist() if n.endswith(".wav")], ["rec2.wav"])
        finally:
            (self.t / "gold" / "rec2.txt").unlink()
        self.ws.release_waiting()
        self.assertEqual(self.svc.pending_count(["qwen3-asr-0.6b"], gold_only=True), 0)
        self.assertEqual(self.client.get("/api/colab/export?check=1&gold_only=1&n=50").status_code, 400)

    def test_the_state_reports_the_programs_version(self):
        from checker.version import VERSION
        self.assertEqual(self.client.get("/api/state").get_json()["version"], VERSION)

    def test_the_download_can_be_checked_before_it_is_made(self):
        r = self.client.get("/api/colab/export?check=1&n=1")
        self.assertEqual(r.status_code, 200)
        j = r.get_json()
        self.assertEqual(j["count"], 1)
        self.assertGreater(j["mb"], 0)
        self.assertEqual(self.client.get("/api/colab/export?check=1&n=50").get_json()["count"], 1)
        self.assertEqual(self.client.get("/api/colab/export?check=1&n=50&finish_partial=1").get_json()["count"], 2)
        self.assertEqual(self.ws.waiting_batches(), [])

    def test_the_colab_package_has_the_audio_the_code_the_script_and_a_notebook(self):
        import io as _io
        r = self.client.get("/api/colab/export?n=50&finish_partial=1")
        self.assertEqual(r.status_code, 200)
        z = zipfile.ZipFile(_io.BytesIO(r.data))
        names = z.namelist()
        self.assertIn("colab_package/data/audio/rec1.wav", names)
        self.assertIn("colab_package/data/audio/rec2.wav", names)
        self.assertIn("colab_package/run_models.py", names)
        self.assertIn("colab_package/colab_run.py", names)
        self.assertIn("colab_run.py", names)
        self.assertIn("colab_package/checker/models.py", names)
        self.assertIn("colab_package.ipynb", names)
        cfg = json.loads(z.read("colab_package/config.json"))
        self.assertEqual(cfg["requested"], ["whisper-large-v3", "qwen3-asr-0.6b", "parakeet-v3"])
        self.assertEqual(cfg["audio_dir"], "data/audio")
        nb = json.loads(z.read("colab_package.ipynb"))
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code), 2)
        self.assertIn("files.upload()", code[0]); self.assertIn("%cd colab_package", code[0])
        self.assertEqual(code[1].strip(), "%run colab_run.py")
        script = z.read("colab_package/colab_run.py").decode("utf-8")
        self.assertIn("files.download(path)", script); self.assertIn("run_models.py", script)
        self.assertNotIn("transcripts/", " ".join(n for n in names if n.endswith(".txt") and "README" not in n))
        self.ws.release_waiting()
        self.assertEqual(self.client.get("/api/colab/export?n=1").status_code, 200)

    def test_the_colab_package_carries_existing_results_so_they_are_not_done_twice(self):
        import io as _io
        z = zipfile.ZipFile(_io.BytesIO(self.client.get("/api/colab/export?n=50&finish_partial=1").data))
        names = z.namelist()
        self.assertIn("colab_package/workspace/models/whisper-large-v3/%s.json" % self.cid, names)
        self.assertIn("colab_package/workspace/models/parakeet-v3/%s.json" % self.cid, names)
        self.assertNotIn("colab_package/workspace/models/qwen3-asr-1.7b/%s.json" % self.cid, names)
        self.assertTrue(json.loads(z.read("colab_package/workspace/models/whisper-large-v3/%s.json" % self.cid))["words"])

    def test_importing_results_from_colab_is_checked_and_safe(self):
        import io as _io
        rec2 = [p["id"] for p in self.svc.pairs if p["name"] == "rec2"][0]
        good = {"model": "parakeet-v3", "duration": 3.0, "warnings": [],
                "words": [{"w": "hello", "start": 0.1, "end": 0.4, "p": 0.9}, {"w": "there", "start": 0.5, "end": 0.8, "p": 0.9}]}
        buf = _io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("workspace/models/parakeet-v3/%s.json" % rec2, json.dumps(good))
            z.writestr("workspace/models/parakeet-v3/not-a-recording.json", json.dumps(good))
            z.writestr("workspace/models/some-other-model/%s.json" % rec2, json.dumps(good))
            z.writestr("workspace/models/../../evil/%s.json" % rec2, json.dumps(good))
            z.writestr("workspace/models/qwen3-asr-0.6b/%s.json" % rec2, "this is not json")
            z.writestr("workspace/models/qwen3-asr-1.7b/%s.json" % rec2, json.dumps({"words": "nope"}))
            z.writestr("something/else.txt", "ignored")
        raw = buf.getvalue()
        fresh = lambda: _io.BytesIO(raw)
        try:
            r = self.client.post("/api/colab/import", data={"file": (fresh(), "results.zip")}, content_type="multipart/form-data")
            res = r.get_json()
            self.assertEqual(res["imported"], 1)
            self.assertEqual(res["unknown_recording"], 1)
            self.assertEqual(res["unknown_model"], 1)
            self.assertEqual(res["invalid"], 2)
            self.assertTrue(self.ws.model_path("parakeet-v3", rec2).exists())
            self.assertEqual([m for m in self.ws.present_models(rec2)], ["parakeet-v3"])
            self.assertFalse((Path(self.tmp.name) / "evil").exists())
            again = self.client.post("/api/colab/import", data={"file": (fresh(), "results.zip")}, content_type="multipart/form-data").get_json()
            self.assertEqual((again["imported"], again["skipped_existing"]), (0, 1))
            forced = self.client.post("/api/colab/import", data={"file": (fresh(), "results.zip"), "overwrite": "1"}, content_type="multipart/form-data").get_json()
            self.assertEqual(forced["imported"], 1)
        finally:
            self.ws.model_path("parakeet-v3", rec2).unlink(missing_ok=True)
        self.assertEqual(self.client.post("/api/colab/import", data={"file": (_io.BytesIO(b"not a zip"), "x.zip")}, content_type="multipart/form-data").status_code, 400)
        self.assertEqual(self.client.post("/api/colab/import", data={}, content_type="multipart/form-data").status_code, 400)

    def test_cache_is_refreshed_when_a_model_result_changes(self):
        before = self.review()["alignment"]["tokens"]["qwen3-asr-1.7b"]
        ws = [{"w": w, "start": i * 0.4, "end": i * 0.4 + 0.3, "p": 0.9} for i, w in enumerate("We went to a big shop and then we left".split())]
        original = self.ws.model_result("qwen3-asr-1.7b", self.cid)
        self.ws.save_model_result("qwen3-asr-1.7b", self.cid, {"model": "qwen3-asr-1.7b", "words": ws, "duration": 3.0, "warnings": []})
        after = self.review()["alignment"]["tokens"]["qwen3-asr-1.7b"]
        self.assertEqual(len(after), len(before) + 1)
        self.ws.save_model_result("qwen3-asr-1.7b", self.cid, original)


class TestTheNextHundred(unittest.TestCase):
    N = 130

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        for d in ("audio", "transcripts", "gold", "ws"):
            (t / d).mkdir()
        for k in range(1, cls.N + 1):
            make_wav(t / "audio" / ("%04d - clip.wav" % k), seconds=0.5)
            (t / "transcripts" / ("%04d.txt" % k)).write_text("hello there")
        for k in range(121, 126):
            (t / "gold" / ("%04d.txt" % k)).write_text("hello there friend")
        cfg = {"audio_dir": str(t / "audio"), "transcript_dir": str(t / "transcripts"), "workspace_dir": str(t / "ws"),
               "gold_dir": str(t / "gold"), "ignore_fillers": True, "settings": {}, "port": 8765}
        (t / "config.json").write_text(json.dumps(cfg))
        os.environ["ASR_COMPARE_CONFIG"] = str(t / "config.json")
        sys.modules.pop("app", None)
        cls.app_mod = importlib.import_module("app")
        cls.client = cls.app_mod.create_app().test_client()
        cls.ws, cls.svc = cls.app_mod.ws, cls.app_mod.svc

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        os.environ.pop("ASR_COMPARE_CONFIG", None)
        sys.modules.pop("app", None)

    def setUp(self):
        self.ws.release_waiting()

    def tearDown(self):
        self.ws.release_waiting()

    def package_clips(self, query=""):
        import io as _io
        r = self.client.get("/api/colab/export" + query)
        self.assertEqual(r.status_code, 200)
        names = zipfile.ZipFile(_io.BytesIO(r.data)).namelist()
        return [n.split("/")[-1] for n in names if n.endswith(".wav")]

    def result(self, key, cid):
        return {"model": key, "words": [{"w": "hello", "start": 0.0, "end": 0.3, "p": 0.9}], "duration": 0.5, "warnings": [], "timed": True}

    def test_the_button_takes_100_by_default_and_the_next_one_takes_different_recordings(self):
        self.assertEqual(self.client.get("/api/state").get_json()["counts"]["never"], self.N)
        self.assertEqual(self.client.get("/api/colab/export?check=1").get_json()["count"], 100)
        first = self.package_clips()
        self.assertEqual(len(first), 100)
        for k in range(121, 126):
            self.assertIn("%04d - clip.wav" % k, first)
        self.assertEqual(sorted(first)[:3], ["0001 - clip.wav", "0002 - clip.wav", "0003 - clip.wav"])
        self.assertEqual(self.client.get("/api/colab/export?check=1").get_json()["count"], 30)
        second = self.package_clips()
        self.assertEqual(len(second), 30)
        self.assertEqual(set(first) & set(second), set())
        self.assertEqual(len(set(first) | set(second)), self.N)
        gone = self.client.get("/api/colab/export?check=1")
        self.assertEqual(gone.status_code, 400)
        self.assertIn("waiting for results from Colab", gone.get_json()["error"])

    def test_a_package_waits_until_its_results_come_back_and_can_be_downloaded_again_or_released(self):
        first = self.package_clips()
        state = self.client.get("/api/state").get_json()
        self.assertEqual([(b["id"], b["count"], b["of"]) for b in state["waiting"]], [(1, 100, 100)])
        self.assertEqual(state["counts"]["waiting"], 100)
        self.assertEqual(sorted(self.package_clips("?batch=1")), sorted(first))
        self.assertEqual(len(self.ws.waiting_batches()), 1)
        self.assertEqual(self.client.get("/api/colab/export?batch=9&check=1").status_code, 404)
        released = self.client.post("/api/colab/release", json={"batch": 1}).get_json()
        self.assertEqual(released, {"released": 1})
        self.assertEqual(self.client.get("/api/colab/export?check=1").get_json()["count"], 100)
        self.package_clips()
        by_name = {p["name"]: p["id"] for p in self.svc.pairs}
        written = []
        try:
            for name in first:
                for key in ("whisper-large-v3", "qwen3-asr-0.6b", "parakeet-v3"):
                    self.ws.save_model_result(key, by_name[name[:-4]], self.result(key, by_name[name[:-4]]))
                    written.append((key, by_name[name[:-4]]))
            self.assertEqual(self.ws.waiting_batches(), [])
        finally:
            for key, cid in written:
                self.ws.model_path(key, cid).unlink(missing_ok=True)

    def test_a_recording_that_any_model_has_done_is_never_taken_unless_finishing_is_requested(self):
        cid = [p["id"] for p in self.svc.pairs if p["name"] == "0001 - clip"][0]
        self.ws.save_model_result("whisper-large-v3", cid, self.result("whisper-large-v3", cid))
        try:
            default = [p["id"] for p in self.svc.next_pending(200, self.ws.requested(self.app_mod.cfg))]
            self.assertNotIn(cid, default)
            self.assertEqual(len(default), self.N - 1)
            finishing = [p["id"] for p in self.svc.next_pending(200, self.ws.requested(self.app_mod.cfg), finish_partial=True)]
            self.assertIn(cid, finishing)
            self.assertEqual(self.client.get("/api/state").get_json()["counts"]["partial"], 1)
        finally:
            self.ws.model_path("whisper-large-v3", cid).unlink()

    def test_the_page_offers_100_and_the_waiting_packages(self):
        js = (Path(__file__).resolve().parent.parent / "static" / "app.js").read_text(encoding="utf-8")
        html = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn('value: "100", id: "next-n"', js)
        self.assertIn("Transcribe next 100</button>", html)
        for text in ("never taken again", "Waiting for results from Colab", "Download it again", "Release", "next-finish", "finish_partial"):
            self.assertIn(text, js)


class TestGoldPriority(unittest.TestCase):
    N = 300

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        for d in ("audio", "transcripts", "gold", "ws"):
            (t / d).mkdir()
        cls.numbers = list(range(90, 90 + cls.N))
        for k in cls.numbers:
            make_wav(t / "audio" / ("%d - clip.wav" % k), seconds=0.5)
            (t / "transcripts" / ("%d.txt" % k)).write_text("hello there")
        cfg = {"audio_dir": str(t / "audio"), "transcript_dir": str(t / "transcripts"), "workspace_dir": str(t / "ws"),
               "gold_dir": str(t / "gold"), "ignore_fillers": True, "settings": {}, "port": 8765}
        (t / "config.json").write_text(json.dumps(cfg))
        os.environ["ASR_COMPARE_CONFIG"] = str(t / "config.json")
        sys.modules.pop("app", None)
        cls.app_mod = importlib.import_module("app")
        cls.client = cls.app_mod.create_app().test_client()
        cls.ws, cls.svc = cls.app_mod.ws, cls.app_mod.svc
        cls.by_number = {int(p["name"].split(" - ")[0]): p["id"] for p in cls.svc.pairs}
        cls.gold_dir = t / "gold"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        os.environ.pop("ASR_COMPARE_CONFIG", None)
        sys.modules.pop("app", None)

    def setUp(self):
        self.clean()

    def tearDown(self):
        self.clean()

    def clean(self):
        self.ws.release_waiting()
        for f in self.gold_dir.glob("*.txt"):
            f.unlink()
        for f in (self.ws.root / "models").rglob("*.json"):
            f.unlink()

    def numbers_in(self, response):
        import io as _io
        names = zipfile.ZipFile(_io.BytesIO(response.data)).namelist()
        return [int(n.split("/")[-1].split(" - ")[0]) for n in names if n.endswith(".wav")]

    def test_gold_pasted_after_the_tool_started_is_taken_first_in_every_batch(self):
        preview = self.client.get("/api/next/preview?n=100").get_json()
        self.assertEqual((preview["gold"], preview["others"]), (0, 100))
        rng = random.Random(7)
        gold = sorted(rng.sample(self.numbers, 200))
        others = [n for n in self.numbers if n not in gold]
        done_gold, done_other = gold[::13][:15], others[::7][:15]
        for k in done_gold + done_other:
            cid = self.by_number[k]
            self.ws.save_model_result("parakeet-v3", cid, {"model": "parakeet-v3", "words": [{"w": "x", "start": 0.0, "end": 0.2, "p": 0.9}], "duration": 0.5, "warnings": [], "timed": True})
        for k in gold:
            (self.gold_dir / ("%d.txt" % k)).write_text("my corrected transcript")
        empty = others[20:23]
        for k in empty[:2]:
            (self.gold_dir / ("%d.txt" % k)).write_text("")
        (self.gold_dir / ("%d.txt" % empty[2])).write_text("  \n ")
        self.assertEqual(self.client.get("/api/state").get_json()["gold"], 200)
        eligible = [k for k in gold if k not in done_gold]
        self.assertEqual(len(eligible), 185)
        preview = self.client.get("/api/next/preview?n=100").get_json()
        self.assertEqual(preview, {"count": 100, "gold": 100, "others": 0, "gold_left": 85})
        self.assertEqual(self.client.get("/api/colab/export?check=1").get_json()["gold"], 100)
        first = self.numbers_in(self.client.get("/api/colab/export"))
        self.assertEqual(first, eligible[:100])
        preview = self.client.get("/api/next/preview?n=100").get_json()
        self.assertEqual((preview["count"], preview["gold"], preview["others"], preview["gold_left"]), (100, 85, 15, 0))
        second = self.numbers_in(self.client.get("/api/colab/export"))
        self.assertEqual(second[:85], eligible[100:])
        tail = second[85:]
        self.assertEqual(len(tail), 15)
        self.assertTrue(all(k in others and k not in done_other for k in tail))
        self.assertEqual(tail, sorted(tail))
        self.assertEqual(set(first) & set(second), set())
        self.assertFalse(set(second) & set(done_gold + done_other))

    def test_an_empty_or_blank_gold_file_does_not_count_as_gold(self):
        (self.gold_dir / "100.txt").write_text("")
        (self.gold_dir / "101.txt").write_text("   \n")
        (self.gold_dir / "389.txt").write_text("real corrected text")
        self.assertEqual(self.svc.gold_count(), 1)
        first = [p["name"] for p in self.svc.next_pending(2, ["parakeet-v3"])]
        self.assertEqual(first[0], "389 - clip")
        self.assertEqual(first[1], "90 - clip")
        self.assertEqual([p["name"] for p in self.svc.next_pending(5, ["parakeet-v3"], gold_only=True)], ["389 - clip"])
        self.assertEqual(self.client.get("/api/state").get_json()["gold"], 1)

    def test_the_gold_only_choice_leaves_the_others_out_and_the_preview_says_so(self):
        for k in (150, 200, 250):
            (self.gold_dir / ("%d.txt" % k)).write_text("corrected")
        preview = self.client.get("/api/next/preview?n=100&gold_only=1").get_json()
        self.assertEqual((preview["count"], preview["gold"], preview["others"]), (3, 3, 0))
        self.assertEqual(self.numbers_in(self.client.get("/api/colab/export?gold_only=1")), [150, 200, 250])


class TestOldResultFiles(unittest.TestCase):
    def test_a_result_that_carries_an_old_pipeline_marker_is_treated_like_any_other_result(self):
        from checker.store import Workspace
        tmp = tempfile.TemporaryDirectory()
        ws = Workspace(Path(tmp.name) / "ws", Path(tmp.name) / "gold")
        ws.save_model_result("parakeet-v3", "x", {"words": [], "warnings": [], "duration": 1.0, "pipeline": 1})
        self.assertFalse(ws.needs_run("parakeet-v3", "x"))
        self.assertTrue(ws.needs_run("parakeet-v3", "y"))
        self.assertTrue(ws.model_result("parakeet-v3", "x") is not None)
        tmp.cleanup()

    def test_the_page_no_longer_mentions_results_from_an_older_version(self):
        root = Path(__file__).resolve().parent.parent
        for name in ("app.js", "index.html"):
            text = (root / "static" / name).read_text(encoding="utf-8")
            for gone in ("older version", "stale_only", 'value="stale"', "out of date"):
                self.assertNotIn(gone, text, name)


if __name__ == "__main__":
    unittest.main()
