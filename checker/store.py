"""Settings, and the folders where results are kept. Nothing is written next to the source data."""
import json
import os
import threading
from pathlib import Path

from .models import DEFAULT_SETTINGS, REGISTRY

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "audio_dir": "data/audio",
    "transcript_dir": "data/transcripts",
    "workspace_dir": "workspace",
    "gold_dir": "gold_transcripts",
    "error_run_length": 3,
    "ignore_fillers": True,
    "playback_wav": True,
    "requested": ["whisper-large-v3", "qwen3-asr-0.6b", "parakeet-v3"],
    "keep_models_loaded": 2,
    "settings": {},
    "host": "127.0.0.1",
    "port": 8765,
}


class Config(dict):
    def __init__(self, path=None):
        super().__init__(DEFAULTS)
        self.path = Path(path or os.environ.get("ASR_COMPARE_CONFIG") or ROOT / "config.json")
        if self.path.exists():
            self.update(json.loads(self.path.read_text(encoding="utf-8")))
        else:
            self.path.write_text(json.dumps(DEFAULTS, indent=2), encoding="utf-8")

    def resolve(self, key):
        p = Path(self[key])
        return p if p.is_absolute() else ROOT / p

    def model_settings(self):
        return dict(DEFAULT_SETTINGS, **(self.get("settings") or {}))


def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class Workspace:
    def __init__(self, root, gold_root):
        self.root = Path(root)
        self.gold_root = Path(gold_root)
        for sub in ("models", "review", "logs", "playback"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self._cache = {}

    def model_path(self, key, cid):
        return self.root / "models" / key / (cid + ".json")

    def model_result(self, key, cid):
        p = self.model_path(key, cid)
        if not p.exists():
            return None
        sig = (p.stat().st_mtime_ns, p.stat().st_size)
        hit = self._cache.get(p)
        if hit and hit[0] == sig:
            return hit[1]
        data = json.loads(p.read_text(encoding="utf-8"))
        self._cache[p] = (sig, data)
        return data

    def needs_run(self, key, cid):
        return not self.model_path(key, cid).exists()

    def present_models(self, cid):
        return [k for k in REGISTRY if self.model_path(k, cid).exists()]

    def save_model_result(self, key, cid, data):
        atomic_write(self.model_path(key, cid), json.dumps(data))

    def gold_path(self, pair):
        rel = pair.get("transcript_rel") or (pair["id"] + ".txt")
        return self.gold_root / Path(rel).with_suffix(".txt")

    def read_gold(self, pair):
        p = self.gold_path(pair)
        if not p.exists():
            return None
        t = p.read_text(encoding="utf-8-sig", errors="replace")
        return t if t.strip() else None

    def _waiting_file(self):
        return self.root / "colab_waiting.json"

    def waiting_batches(self):
        """The packages that were made for Colab and whose recordings still lack their results. A recording stops waiting as soon as its results are imported."""
        f = self._waiting_file()
        try:
            batches = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
        except Exception:
            batches = []
        live = []
        for b in batches:
            left = [c for c in b.get("clips", []) if any(self.needs_run(k, c) for k in b.get("models", []) if k in REGISTRY)]
            if left:
                live.append(dict(b, waiting=left))
        return live

    def waiting_ids(self):
        return {c for b in self.waiting_batches() for c in b["waiting"]}

    def add_waiting(self, clips, models, when):
        with self.lock:
            batches = [{k: v for k, v in b.items() if k != "waiting"} for b in self.waiting_batches()]
            number = max([b.get("id", 0) for b in batches] + [0]) + 1
            batches.append({"id": number, "created": when, "clips": list(clips), "models": list(models)})
            atomic_write(self._waiting_file(), json.dumps(batches))
        return number

    def release_waiting(self, number=None):
        """Let the recordings of one package (or of every package) be taken again."""
        with self.lock:
            batches = [{k: v for k, v in b.items() if k != "waiting"} for b in self.waiting_batches()]
            keep = [b for b in batches if number is not None and b.get("id") != number]
            atomic_write(self._waiting_file(), json.dumps(keep))
            return len(batches) - len(keep)

    def requested(self, cfg):
        f = self.root / "requested.json"
        if f.exists():
            try:
                keys = json.loads(f.read_text(encoding="utf-8"))
                if isinstance(keys, list) and keys and all(k in REGISTRY for k in keys):
                    return keys
            except Exception:
                pass
        return [k for k in cfg.get("requested", []) if k in REGISTRY]

    def set_requested(self, keys):
        atomic_write(self.root / "requested.json", json.dumps(keys))

    def review_cache(self, cid): return self.root / "review" / (cid + ".json")
    def playback_path(self, cid): return self.root / "playback" / (cid + ".wav")
