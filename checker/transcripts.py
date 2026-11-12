"""Find audio files, find transcripts, and match them up. Also reads the common transcript formats."""
import hashlib
import json
import re
from pathlib import Path

AUDIO_EXT = {".mp3", ".wav", ".m4a", ".mp4", ".aac", ".ogg", ".oga", ".flac", ".webm", ".opus", ".wma"}
TEXT_EXT = [".txt", ".md", ".srt", ".vtt", ".json", ".docx"]

_TIME_LINE = re.compile(r"^\s*\d{1,2}:\d{2}(:\d{2})?([.,]\d+)?\s*(-->|--|-)?\s*(\d{1,2}:\d{2}(:\d{2})?([.,]\d+)?)?\s*$")
_LEADING_STAMP = re.compile(r"^\s*[\[(]?\d{1,2}:\d{2}(:\d{2})?([.,]\d+)?[\])]?\s*[-:]?\s*")
_VTT_CUE = re.compile(r"^\s*\d{1,2}:\d{2}[:.\d,]*\s*-->\s*\d{1,2}:\d{2}[:.\d,]*")


def _read_text(path):
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def load_transcript(path):
    """Return the transcript as plain text. Time stamps and cue numbers are removed."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".docx":
        from docx import Document
        return "\n".join(par.text for par in Document(str(p)).paragraphs).strip()
    text = _read_text(p)
    if ext == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            for key in ("text", "transcript", "transcription", "content"):
                if isinstance(data.get(key), str):
                    return data[key].strip()
            for key in ("segments", "results", "utterances", "cues"):
                if isinstance(data.get(key), list):
                    data = data[key]
                    break
        if isinstance(data, list):
            parts = []
            for seg in data:
                if isinstance(seg, str):
                    parts.append(seg)
                elif isinstance(seg, dict):
                    parts.append(str(seg.get("text") or seg.get("transcript") or ""))
            return " ".join(x.strip() for x in parts if x.strip())
        return text.strip()
    if ext in (".srt", ".vtt"):
        lines = []
        for line in text.splitlines():
            s = line.strip()
            if not s or s.upper().startswith("WEBVTT") or s.isdigit() or _VTT_CUE.match(s) or s.upper().startswith("NOTE"):
                continue
            lines.append(re.sub(r"<[^>]+>", "", s))
        return " ".join(lines).strip()
    out = []
    for line in text.splitlines():
        if _TIME_LINE.match(line) and line.strip():
            continue
        out.append(_LEADING_STAMP.sub("", line) if _LEADING_STAMP.match(line) else line)
    return "\n".join(out).strip()


def _key(p):
    return re.sub(r"[^a-z0-9]", "", str(p).lower())


def make_id(rel):
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(rel).replace("\\", "/").replace("/", "__"))
    return s.strip("._") or "clip"


def make_label(rel):
    """A stable anonymous code for a clip, so that shared results do not contain speaker names."""
    stem = Path(str(rel)).name
    if re.fullmatch(r"clip_[0-9a-f]{8}", stem):
        return stem
    return "clip_" + hashlib.sha1(str(rel).replace("\\", "/").lower().encode("utf-8")).hexdigest()[:8]


def _info(path, root):
    rel = path.relative_to(root).with_suffix("")
    parent = rel.parent.name if str(rel.parent) != "." else ""
    return {"path": path, "rel": rel, "rel_key": _key(rel.as_posix()), "stem": _key(rel.name), "name": rel.name.lower().strip(),
            "parent": _key(parent), "folder": _key(rel.parent.as_posix()) if parent else ""}


def _best(cands):
    return sorted(cands, key=lambda x: TEXT_EXT.index(x["path"].suffix.lower()) if x["path"].suffix.lower() in TEXT_EXT else 99)[0]


def discover(audio_dir, transcript_dir):
    """Match audio files with transcripts. Returns (pairs, unmatched_transcripts).

    It never guesses between several possibilities: a transcript is paired with an audio file only when
    the match is unambiguous, and each pair says how it was matched. Rules, in order:
      1 same path and name        (Jane/rec1.mp3 and Jane/rec1.txt)
      2 same folder name and name (works even if the two roots are nested differently)
      3 same file name, only one such audio file and one such transcript
      4 transcript named after the speaker folder (Jane/recording.mp3 and Jane.txt)
      5 same folder name, one audio file and one transcript in it (Jane/audio.mp3 and Jane/transcript.txt)
      6 one name starts with the other's whole name plus a separator (10009 - Title.mp3 and 10009.txt), only if unique
    """
    audio_dir, transcript_dir = Path(audio_dir), Path(transcript_dir)
    A = [_info(p, audio_dir) for p in sorted(audio_dir.rglob("*")) if p.is_file() and p.suffix.lower() in AUDIO_EXT] if audio_dir.exists() else []
    T = [_info(p, transcript_dir) for p in sorted(transcript_dir.rglob("*")) if p.is_file() and p.suffix.lower() in TEXT_EXT] if transcript_dir.exists() else []
    match = {}
    used = set()

    def free_a(): return [a for a in A if id(a) not in match]
    def free_t(): return [t for t in T if id(t) not in used]

    def groups(items, keyfn):
        g = {}
        for x in items:
            k = keyfn(x)
            if k:
                g.setdefault(k, []).append(x)
        return g

    def stage(keyfn_a, keyfn_t, how):
        ga, gt = groups(free_a(), keyfn_a), groups(free_t(), keyfn_t)
        for k, al in ga.items():
            tl = gt.get(k, [])
            if len(al) == 1 and tl:
                if len({t["rel_key"] for t in tl}) == 1:
                    t = _best(tl)
                    match[id(al[0])] = (t, how)
                    used.update(id(x) for x in tl)

    stage(lambda x: x["rel_key"], lambda x: x["rel_key"], "same path and name")
    stage(lambda x: (x["parent"], x["stem"]) if x["parent"] else None, lambda x: (x["parent"], x["stem"]) if x["parent"] else None, "same folder name and file name")
    stage(lambda x: x["stem"], lambda x: x["stem"], "same file name")
    stage(lambda x: x["parent"], lambda x: x["stem"], "transcript named after the speaker folder")
    stage(lambda x: x["folder"], lambda x: x["folder"], "same folder, one audio file and one transcript")
    SEP = " -_.(["

    def prefixes(name):
        return [name[:i] for i, ch in enumerate(name) if ch in SEP and i >= 1]

    def index(items):
        by_name, by_prefix = {}, {}
        for x in items:
            by_name.setdefault(x["name"], []).append(x)
            for p in prefixes(x["name"]):
                by_prefix.setdefault(p, []).append(x)
        return by_name, by_prefix

    t_name, t_prefix = index(T)
    a_name, a_prefix = index(A)

    def texts_related(a):
        out = []
        for p in prefixes(a["name"]):
            out += t_name.get(p, [])
        return out + t_prefix.get(a["name"], [])

    def audios_related(t):
        out = []
        for p in prefixes(t["name"]):
            out += a_name.get(p, [])
        return out + a_prefix.get(t["name"], [])

    fa, ft = free_a(), free_t()
    fa_ids, ft_ids = {id(x) for x in fa}, {id(x) for x in ft}
    for a in fa:
        cands = [t for t in texts_related(a) if id(t) in ft_ids]
        if len({t["rel_key"] for t in cands}) == 1:
            t = cands[0]
            back = [x for x in audios_related(t) if id(x) in fa_ids]
            if len(back) == 1:
                match[id(a)] = (_best(cands), "file name starts with the transcript's name")
                used.update(id(x) for x in cands)

    pairs, ids = [], set()
    for a in A:
        t, how = match.get(id(a), (None, None))
        note = ""
        if t is None:
            same = [x for x in T if x["stem"] == a["stem"] and a["stem"]] + texts_related(a)
            if same:
                note = "%d transcript(s) could belong to this audio but the match is ambiguous" % len({x["rel_key"] for x in same})
        cid = make_id(a["rel"].as_posix())
        base, n = cid, 2
        while cid in ids:
            cid = "%s_%d" % (base, n); n += 1
        ids.add(cid)
        pairs.append({"id": cid, "name": a["rel"].as_posix(), "label": make_label(a["rel"].as_posix()),
                      "audio": str(a["path"]), "transcript": str(t["path"]) if t else None,
                      "transcript_rel": t["path"].relative_to(transcript_dir).as_posix() if t else "",
                      "match": how or "", "note": note})
    return pairs, [str(t["path"]) for t in T if id(t) not in used]
