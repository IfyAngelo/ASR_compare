"use strict";
const PAGE_VERSION = "18";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === false || v == null) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) { if (c == null) continue; e.append(c.nodeType ? c : document.createTextNode(String(c))); }
  return e;
}
async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  let j = null;
  try { j = await r.json(); } catch (e) { }
  if (!r.ok) throw new Error((j && (j.error || j.message)) || r.statusText || "Request failed");
  return j;
}
const pct = (x, d = 1) => (x == null ? "-" : (100 * x).toFixed(d) + "%");
const pctCap = (x, d = 1) => (x == null ? "-" : x > 1 ? "over 100%" : pct(x, d));
function fmtTime(s) { s = Math.max(0, s || 0); const m = Math.floor(s / 60); return m + ":" + (s - 60 * m).toFixed(1).padStart(4, "0"); }
const CLS = { green: "g", amber: "a", red: "r" };
const dot = c => el("i", { style: "background:" + c });
function prettyName(name) {
  const parts = name.split("/"), base = parts.pop(), m = base.match(/^(\d+)\s*-\s*(.+)$/);
  return { speaker: parts.join("/").replace(/-/g, " "), id: m ? m[1] : "", title: (m ? m[2] : base).replace(/_/g, " ") };
}

const S = {
  state: null, clips: [], cur: null, review: null, tab: "transcripts", curCol: -1, nowCol: -1, stopAt: null,
  weights: {}, thr: { green: 0.85, amber: 0.55 }, hidden: {}, colour: true, scroll: true, sync: 0,
  reviewSeq: 0, cmpSeq: 0, matSeq: 0, refSeq: 0, project: null, job: { running: false }, lastDone: -1,
};
try {
  const saved = JSON.parse(localStorage.getItem("asrcompare2") || "{}");
  for (const k of ["weights", "thr", "hidden", "sync"]) if (saved[k] !== undefined) S[k] = saved[k];
} catch (e) { }
const persist = () => { try { localStorage.setItem("asrcompare2", JSON.stringify({ weights: S.weights, thr: S.thr, hidden: S.hidden, sync: S.sync })); } catch (e) { } };

async function init() {
  await loadState();
  await loadClips();
  bind();
  showSync();
  S.job = S.state.job || { running: false };
  if (S.job.running) pollJob();
}

function checkVersion() {
  const w = $("#version-warning");
  if (S.state.version === PAGE_VERSION) { w.hidden = true; return; }
  w.hidden = false;
  w.textContent = "";
  w.append(el("b", { text: "This page and the program that is running are from different versions, so some buttons will not work (for example the Colab download shows a 404 error). " }),
    "Fix: close the black Command Prompt window, start the tool again (", el("code", { text: ".venv\\Scripts\\activate" }), " then ", el("code", { text: "python app.py" }), "), and press Ctrl+F5 in the browser.");
}

async function loadState() {
  S.state = await api("/api/state");
  checkVersion();
  const pill = $("#gold-pill");
  pill.hidden = false;
  pill.textContent = "Gold transcripts: " + S.state.gold;
}

let fillTries = 0;
async function loadClips() {
  S.clips = await api("/api/clips");
  renderList();
  if (S.clips.some(c => c.compared && c.agreement == null && c.n_sources >= 2) && fillTries++ < 40) setTimeout(loadClips, 1500);
  else fillTries = 0;
  $("#empty-text").innerHTML = S.state.n_clips === 0
    ? "No audio found yet. Audio files belong in <code>" + S.state.audio_dir + "</code> and the original transcripts in <code>" + S.state.transcript_dir +
      "</code> (same file names), then press <b>Rescan files</b>. After that press <b>Run models</b> (or use <code>run_models.py</code>)."
    : "Choose a recording on the left. Recordings where the models disagree most come first.";
}

function filtered() {
  const q = $("#q").value.trim().toLowerCase(), fh = $("#f-has").value, nm = S.state.models.filter(m => !m.optional).length;
  let rows = S.clips.filter(c => {
    if (q && !(c.name.toLowerCase().includes(q) || c.label.toLowerCase().includes(q))) return false;
    if (fh === "compared" && !c.compared) return false;
    if (fh === "notcompared" && c.compared) return false;
    if (fh === "gold" && !c.has_gold) return false;
    if (fh === "nogold" && c.has_gold) return false;
    if (fh === "allmodels" && c.models.length < nm) return false;
    if (fh === "somemissing" && c.models.length >= nm) return false;
    return true;
  });
  const sort = $("#sort").value;
  const key = c => (c.agreement == null ? (sort === "easy" ? -1 : 2) : c.agreement);
  if (sort === "name") rows.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  else rows.sort((a, b) => (sort === "diff" ? key(a) - key(b) : key(b) - key(a)) || a.name.localeCompare(b.name, undefined, { numeric: true }));
  return rows;
}

function renderList() {
  const rows = filtered(), ul = $("#list");
  ul.textContent = "";
  $("#count").textContent = rows.length + " of " + S.clips.length + " recordings";
  for (const c of rows.slice(0, 600)) {
    const dots = S.state.models.filter(m => !m.optional || c.models.includes(m.key)).map(m =>
      el("span", { class: "dot" + (c.models.includes(m.key) ? "" : " off"), style: "background:" + m.color, title: m.label + (c.models.includes(m.key) ? "" : " (not run yet)") }));
    const meta = el("div", { class: "meta" }, dots,
      c.has_original ? el("span", { class: "tag", text: "silver" }) : null,
      c.has_gold ? el("span", { class: "tag gold", text: "gold" }) : null,
      c.agreement != null ? el("span", { text: Math.round(100 * c.agreement) + "% agree" }) : el("span", { text: c.compared ? "compared" : "not compared yet" }),
      c.red ? el("span", { class: "tag red", text: c.red + " red" }) : null);
    const pn = prettyName(c.name);
    ul.append(el("li", { class: c.id === S.cur ? "on" : "", onclick: () => openClip(c.id), title: c.name },
      el("div", { class: "nm" }, pn.id ? el("b", { text: pn.id + "  " }) : null, pn.title), pn.speaker ? el("div", { class: "spk", text: pn.speaker }) : null, meta));
  }
  if (rows.length > 600) ul.append(el("li", { class: "muted", text: "Showing the first 600. Use the search box to narrow the list." }));
}

async function openClip(id) {
  S.cur = id; S.curCol = -1; S.nowCol = -1;
  $("#empty").hidden = true; $("#results").hidden = true; $("#clipview").hidden = false;
  hideTip();
  const a = $("#audio");
  a.src = "/api/clip/" + id + "/audio";
  a.load();
  renderList();
  const c = S.clips.find(x => x.id === id);
  const pn = c ? prettyName(c.name) : { id: "", title: id, speaker: "" };
  $("#clip-title").textContent = (pn.id ? pn.id + "  " : "") + pn.title;
  await fetchReview();
  $("#main").scrollTop = 0;
}

async function fetchReview() {
  const seq = ++S.reviewSeq;
  let r;
  try { r = await api("/api/clip/" + S.cur + "/review", { weights: S.weights, thresholds: S.thr }); } catch (e) { alert(e.message); return; }
  if (seq !== S.reviewSeq) return;
  S.review = r;
  renderSourceChips();
  if (!r.alignment) {
    $("#boxes").textContent = ""; $("#warnings").textContent = ""; $("#statline").textContent = ""; $("#weights").textContent = ""; $("#show-chips").textContent = "";
    renderBanner();
    for (const m of requestedModels()) $("#boxes").append(placeholderBox(m));
    return;
  }
  renderShowChips();
  renderCheckButton();
  renderWeights();
  renderWarnings();
  showTab(S.tab);
}

function requestedModels() { return S.state.models.filter(m => !m.optional); }
function missingModels() { const have = new Set(S.review.sources.map(s => s.key)); return requestedModels().filter(m => !have.has(m.key)); }

function renderSourceChips() {
  const r = S.review, box = $("#clip-sources");
  box.textContent = "";
  const have = new Set(r.sources.map(s => s.key));
  for (const s of r.sources) box.append(el("span", { class: "chip" }, dot(s.color), s.label));
  for (const m of requestedModels()) if (!have.has(m.key)) box.append(el("span", { class: "chip missing", title: "Not transcribed yet. Use the button below." }, dot(m.color), m.label + ": not transcribed yet"));
  if (!have.has("original")) box.append(el("span", { class: "chip missing" }, dot("#64748b"), "No original transcript"));
}

function renderShowChips() {
  const r = S.review, box = $("#show-chips");
  box.textContent = "";
  const items = r.sources.map(s => ({ key: s.key, label: s.label, color: s.color })).concat([{ key: "consensus", label: "Consensus (vote)", color: "#7c3aed" }]);
  for (const it of items) {
    const cb = el("input", { type: "checkbox" });
    cb.checked = isShown(it.key);
    cb.addEventListener("change", () => { S.hidden[it.key] = !cb.checked; persist(); renderBoxes(); });
    box.append(el("label", { class: "chip" }, cb, dot(it.color), it.label));
  }
}
function isShown(key) { return key === "consensus" ? S.hidden.consensus === false : !S.hidden[key]; }

function renderWeights() {
  const r = S.review, box = $("#weights");
  box.textContent = "";
  for (const s of r.sources) {
    const inp = el("input", { type: "number", min: "0", max: "20", step: "0.5", value: String(r.weights[s.key]) });
    inp.addEventListener("change", () => { S.weights[s.key] = Math.max(0, parseFloat(inp.value) || 0); persist(); fetchReview(); });
    box.append(el("label", {}, el("span", { class: "chip" }, dot(s.color), s.label), inp));
  }
  $("#thr-g").value = S.thr.green; $("#thr-a").value = S.thr.amber;
  const st = r.stats;
  $("#statline").textContent = r.voters < 2
    ? "Only one source is voting, so there is nothing to compare yet. Transcribe this recording with the models to see which words they agree on."
    : st.columns + " words: " + st.green + " green, " + st.amber + " amber, " + st.red + " red. Overall agreement " + Math.round(100 * st.agreement) + "%.";
}

function setPreset(kind) {
  const r = S.review; if (!r || !r.alignment) return;
  const models = r.sources.filter(s => s.role === "model"), w = {};
  for (const s of r.sources) w[s.key] = s.role === "gold" ? 0 : 1;
  if (kind === "human") w.original = Math.max(1, 4 * models.length);
  if (kind === "models") w.original = 0;
  S.weights = Object.assign({}, S.weights, w); persist(); fetchReview();
}

function renderWarnings() {
  const r = S.review, box = $("#warnings");
  box.textContent = "";
  const gaps = el("div", { class: "warnbox" }, el("b", { text: "Possible gaps. A model may have missed speech here:" }));
  const fixed = el("div", { class: "okbox" }, el("b", { text: "Recovered automatically. A model had skipped speech here and it was transcribed again on its own (listen to check):" }));
  let ng = 0, nf = 0;
  for (const k of Object.keys(r.warnings || {})) {
    const src = r.sources.find(s => s.key === k);
    for (const w of r.warnings[k]) {
      const row = el("div", {}, (src ? src.label : k) + " " + fmtTime(w.start) + " to " + fmtTime(w.end) + ". " + w.note + " ", el("button", { class: "small", onclick: () => playRange(w.start, w.end), text: "Listen" }));
      if (w.type === "recovered") { fixed.append(row); nf++; } else { gaps.append(row); ng++; }
    }
  }
  if (ng) box.append(gaps);
  if (nf) box.append(fixed);
}

function colourFor(share) { return share >= S.review.thresholds.green ? "g" : share >= S.review.thresholds.amber ? "a" : "r"; }

function scoreChips(key) {
  const sc = (S.review.scores || {})[key] || {}, out = [], sv = S.review.silver;
  const over = "A word error rate can pass 100% because every extra word counts as an error. ";
  if (sc.vs_gold != null) out.push(el("span", { class: "score", title: (sc.vs_gold > 1 ? over : "") + "Word error rate against the gold transcript (lower is better)", text: "vs gold: " + pctCap(sc.vs_gold) + " wrong" }));
  if (sc.vs_silver != null && sv) {
    const what = sv.kind === "short" ? "original is cut short" : "original is much longer than what was said";
    const from = sv.source === "gold" ? "the gold transcript" : "the models";
    out.push(el("span", { class: "score warn", title: "The original has " + sv.orig_words + " words, but about " + sv.ref_words + " were said (judged from " + from + "). Its word error rate (" + (100 * sc.vs_silver).toFixed(1) + "%) is not meaningful, so it is not shown as a score.", text: "vs silver: " + what + " (" + sv.orig_words + " words, about " + sv.ref_words + " said)" }));
    if (sc.vs_silver_covered != null) out.push(el("span", { class: "score", title: "Compared only on the stretch of the recording that the original covers, where the original and this model can be compared fairly", text: "on the part it covers: " + pct(sc.vs_silver_covered) + " different" }));
  } else if (sc.vs_silver != null) out.push(el("span", { class: "score", title: (sc.vs_silver > 1 ? over : "") + "Word error rate against the original (silver) transcript (lower is better)", text: "vs silver: " + pctCap(sc.vs_silver) + " different" }));
  return out;
}

function lengthNote(list, originals) {
  if (!list || !list.length) return null;
  const kind = x => (x.kind === "short" ? "cut short" : "much longer than what was said");
  const tbl = el("table", { class: "grid" }, el("thead", {}, el("tr", {}, ["Recording", "Original words", "Words said", "Original is"].map((h, i) => el("th", { class: i && i < 3 ? "num" : "", text: h })))));
  const body = el("tbody");
  for (const x of list.slice(0, 60)) body.append(el("tr", {}, el("td", { class: "win", text: x.name }), el("td", { class: "num", text: String(x.orig_words) }), el("td", { class: "num", text: String(x.ref_words) }), el("td", { text: kind(x) })));
  tbl.append(body);
  const box = el("div", { class: "card" }, el("h3", { text: list.length + " recording(s) left out of this table" }),
    el("p", { class: "muted", text: "Their original transcript has fewer than 60% or more than 160% of the words that were said (judged from the gold transcript, or from the models when there is none). Every skipped or invented word would then count against the models, and the word error rate could pass 100% without saying anything about them. They are listed here and in per_clip.csv, with the rate they would have had." }));
  if (originals && originals.checked) box.append(el("p", { class: "muted", text: "Of " + originals.checked + " recordings that have an original and something to measure it against, " + originals.short.length + " have an original that is cut short and " + originals.long.length + " one that is much longer than what was said." }));
  box.append(el("div", { class: "tablewrap" }, tbl));
  if (list.length > 60) box.append(el("div", { class: "muted", text: "The first 60 are shown; the CSV has them all." }));
  return box;
}

function placeholderBox(m) {
  const running = S.job.running && S.job.kind === "models", installing = S.job.running && S.job.kind === "install";
  const head = el("div", { class: "boxhead" }, dot(m.color), el("b", { text: m.label }), el("span", { class: "muted", text: "|  " + m.repo }));
  const body = el("div", { class: "boxbody placeholder" });
  if (installing) body.append(el("p", { text: "Installing, please wait. The bar at the top shows what is happening." }));
  else if (running) body.append(el("p", { text: "Working on it. This box fills in when this model has finished." }));
  else if (!m.available) {
    body.append(el("p", { text: "This model is not installed on this computer yet." }), el("p", { class: "muted", text: "Download size: " + (m.download || "see the README") + "." }),
      el("button", { class: "primary", onclick: () => installModel(m.key), text: "Install " + m.short }));
  } else {
    body.append(el("p", { text: "This model has not transcribed this recording yet." }), el("p", { class: "muted", text: m.download ? "The first time, it downloads " + m.download + "." : "" }),
      el("button", { class: "primary", onclick: () => runForClip([m.key]), text: "Transcribe with " + m.short }));
  }
  return el("div", { class: "box placeholder-box" }, head, body);
}

function renderBoxes() {
  const r = S.review, al = r.alignment, grid = $("#boxes");
  grid.textContent = "";
  S.nowCol = -1;
  if (!al) return;
  renderBanner();
  const have = new Set(r.sources.map(s => s.key));
  const modelKeys = S.state.models.filter(m => !m.optional || have.has(m.key)).map(m => m.key);
  const order = ["original"].concat(modelKeys).concat(have.has("gold") ? ["gold"] : []).concat(["consensus"]);
  for (const key of order) {
    if (!isShown(key)) continue;
    if (!have.has(key) && key !== "consensus") { const m = S.state.models.find(x => x.key === key); if (m) grid.append(placeholderBox(m)); continue; }
    if (key === "original" && !have.has("original")) continue;
    const para = el("div", { class: "boxbody" });
    let head;
    if (key === "consensus") {
      head = el("div", { class: "boxhead" }, dot("#7c3aed"), el("b", { text: "Consensus (vote of the sources)" }), el("span", { class: "muted", text: r.consensus_tokens.length + " words" }));
      for (const [raw, ci] of r.consensus_tokens) para.append(wordSpan(raw, ci, S.colour ? CLS[r.voted[ci].colour] : "", false), " ");
    } else {
      const s = r.sources.find(x => x.key === key), ki = al.keys.indexOf(key), toks = al.tokens[key];
      const warn = (r.warnings[key] || []).filter(w => w.type !== "recovered").length, fixedN = (r.warnings[key] || []).filter(w => w.type === "recovered").length;
      head = el("div", { class: "boxhead" }, dot(s.color), el("b", { text: s.label }),
        el("span", { class: "muted", text: toks.length + " words" + (s.repo ? "  |  " + s.repo : s.role === "original" ? "  |  the transcript that came with the audio" : "  |  read only") }),
        scoreChips(key), warn ? el("span", { class: "tag amber", text: warn + " possible gap" + (warn > 1 ? "s" : "") }) : null,
        fixedN ? el("span", { class: "tag", title: "Speech the model skipped, transcribed again on its own", text: fixedN + " recovered" }) : null);
      for (const tok of toks) {
        if (!tok[1].length) { para.append(el("span", { class: "w n", title: "Not compared (a hesitation such as um)" }, tok[0]), " "); continue; }
        const ci = tok[1][0], v = r.voted[ci], own = v.own[key];
        para.append(wordSpan(tok[0], ci, S.colour && r.voters >= 2 ? colourFor(own) : "", S.colour && r.voters >= 2 && v.word !== al.columns[ci].c[ki]), " ");
      }
    }
    grid.append(el("div", { class: "box" }, head, para));
  }
}

function renderBanner() {
  const box = $("#model-banner"), r = S.review;
  box.textContent = "";
  const miss = missingModels();
  if (!miss.length) return;
  const busy = S.job.running;
  const ready = miss.filter(m => m.available), blocked = miss.filter(m => !m.available);
  const card = el("div", { class: "banner" }, el("div", { class: "bannertext" },
    el("b", { text: "Not all the models have transcribed this recording yet." }),
    el("div", { class: "muted", text: "Missing: " + miss.map(m => m.label).join(", ") + ". Nothing can be compared until a model has run." })));
  const row = el("div", { class: "btnrow" });
  if (ready.length) row.append(el("button", { class: "primary big", disabled: busy, onclick: () => runForClip(ready.map(m => m.key)),
    text: busy ? "Working ..." : "Transcribe this recording with " + (ready.length === 1 ? ready[0].short : ready.map(m => m.short).join(", ")) }));
  for (const m of blocked) row.append(el("button", { disabled: busy, onclick: () => installModel(m.key), text: "Install " + m.short + " (" + (m.download || "large") + ")" }));
  card.append(row);
  for (const m of miss) {
    const alt = m.smaller && S.state.models.find(x => x.key === m.smaller);
    if (alt && !r.sources.some(s => s.key === alt.key)) card.append(
      el("div", { class: "muted", text: "A smaller alternative to " + m.short + " is " + alt.label + " (" + alt.download + ")." }),
      el("div", { class: "btnrow" }, el("button", { disabled: busy, onclick: () => switchModel(m.key, alt.key), text: "Use " + alt.short + " instead of " + m.short })));
  }
  if (blocked.length) {
    const g = S.state.models.find(m => m.key === "granite-speech-4.1-2b");
    if (g) card.append(el("div", { class: "muted", text: "If " + blocked.map(m => m.short).join(" or ") + " cannot be installed on this computer, use " + g.label + " instead: " + (g.available ? "it is installed. " : "") }),
      el("div", { class: "btnrow" }, g.available
        ? el("button", { disabled: busy, onclick: () => runForClip([g.key]), text: "Transcribe with " + g.short })
        : el("button", { disabled: busy, onclick: () => installModel(g.key), text: "Install " + g.short + " (" + (g.download || "large") + ")" })));
  }
  const slow = ready.find(m => m.key === "whisper-large-v3" || m.key === "qwen3-asr-1.7b");
  if (slow && ready.length) card.append(el("div", { class: "muted", text: "Parakeet takes seconds. Whisper large-v3 and Qwen3-ASR are much slower on a computer without a graphics card: allow several minutes for each recording. The page stays usable while they run." }));
  box.append(card);
}

function renderCheckButton() {
  const b = $("#btn-check-clip");
  if (!b) return;
  const has = S.review && S.review.sources.some(s => s.role === "model");
  b.textContent = S.job.running ? "Working ..." : has ? "Check this clip again" : "Check this clip now";
  b.disabled = !!S.job.running;
  b.title = "Run the installed models on THIS recording only (not a whole batch). An earlier result from the same model for this recording is replaced.";
}

async function checkClipAgain() {
  if (!S.cur || S.job.running) return;
  const ready = requestedModels().filter(m => m.available);
  if (!ready.length) { alert("None of the models is installed yet. Use the Install buttons in the yellow banner on this recording."); return; }
  const have = new Set(S.review ? S.review.sources.map(s => s.key) : []), again = ready.filter(m => have.has(m.key));
  const msg = "Transcribe this recording " + (again.length ? "again " : "") + "with " + ready.map(m => m.label).join(", ") + "?" +
    (again.length ? "\n\nThe earlier result from " + again.map(m => m.short).join(", ") + " for this recording will be replaced." : "") +
    "\n\nWhisper large-v3 and Qwen3-ASR can take several minutes without a graphics card.";
  if (!confirm(msg)) return;
  await runForClip(ready.map(m => m.key), true);
}

async function runForClip(keys, redo) {
  try { await api("/api/run", { models: keys, ids: [S.cur], redo: !!redo }); } catch (e) { alert(e.message); return; }
  S.job = { running: true, kind: "models" }; renderBoxes(); renderCheckButton(); pollJob();
}
async function installModel(key) {
  const m = S.state.models.find(x => x.key === key);
  if (!confirm("Install the packages for " + m.label + "?\n\nThis installs only into this tool's own environment and can take a few minutes. The model itself (" + (m.download || "large") + ") is downloaded the first time it is used for transcription, and kept on this computer after that.")) return;
  try { await api("/api/install", { model: key }); } catch (e) { alert(e.message); return; }
  S.job = { running: true, kind: "install" }; if (S.review) renderBoxes(); pollJob();
}
async function switchModel(oldKey, newKey) {
  try { await api("/api/requested", { replace: oldKey, with: newKey }); } catch (e) { alert(e.message); return; }
  await loadState(); await loadClips(); await fetchReview();
}

function wordSpan(raw, ci, colourClass, differs) {
  return el("span", { class: "w " + colourClass + (differs ? " differs" : ""), "data-col": ci, onclick: () => selectCol(ci, true) }, raw);
}

function flagged() {
  const mode = $("#flag-mode").value, out = [];
  S.review.voted.forEach((v, i) => { if (v.colour === "red" || (mode === "amberred" && v.colour === "amber")) out.push(i); });
  return out;
}
function gotoFlag(dir) {
  if (!S.review || !S.review.alignment || $("#clipview").hidden) return;
  const list = flagged();
  if (!list.length) { alert("No amber or red words. Every source agrees."); return; }
  let ci;
  if (dir > 0) ci = list.find(c => c > S.curCol); else ci = [...list].reverse().find(c => c < S.curCol);
  if (ci == null) ci = dir > 0 ? list[0] : list[list.length - 1];
  selectCol(ci, true);
}

function playRange(s, e) {
  const a = $("#audio");
  a.currentTime = Math.max(0, s - 0.3);
  S.stopAt = e + 0.4;
  a.play().catch(() => { });
}

function selectCol(ci, scroll) {
  const col = S.review.alignment.columns[ci];
  S.curCol = ci;
  $$(".w.cur").forEach(x => x.classList.remove("cur"));
  const els = $$('[data-col="' + ci + '"]');
  els.forEach(x => x.classList.add("cur"));
  playRange(col.s, col.e);
  if (scroll) { const t = els.find(x => x.offsetParent !== null); if (t) t.scrollIntoView({ block: "center", behavior: "smooth" }); }
}

function showTip(target) {
  const ci = parseInt(target.dataset.col, 10), r = S.review;
  if (!r || !r.alignment || isNaN(ci)) return;
  const col = r.alignment.columns[ci], v = r.voted[ci], tip = $("#tip");
  tip.textContent = "";
  tip.append(el("div", { class: "tiphead" }, fmtTime(col.s) + "   " + Math.round(100 * v.score) + "% agree"));
  r.sources.forEach((s, ki) => {
    const w = col.c[ki];
    tip.append(el("div", { class: "tiprow" }, dot(s.color), el("span", { class: "tipname", text: s.label }),
      el("b", { class: w == null ? "none" : (w === v.word ? "win" : "diff"), text: w == null ? "(nothing)" : w })));
  });
  tip.hidden = false;
  const rc = target.getBoundingClientRect(), tr = tip.getBoundingClientRect();
  let left = rc.left, top = rc.bottom + 6;
  if (left + tr.width > window.innerWidth - 8) left = window.innerWidth - tr.width - 8;
  if (top + tr.height > window.innerHeight - 8) top = rc.top - tr.height - 6;
  tip.style.left = Math.max(8, left) + "px"; tip.style.top = Math.max(8, top) + "px";
}
function hideTip() { $("#tip").hidden = true; }

let ticking = false;
function startTicking() { if (ticking) return; ticking = true; requestAnimationFrame(tick); }
function tick() {
  const a = $("#audio");
  followAudio();
  if (!a.paused && !a.ended) requestAnimationFrame(tick); else ticking = false;
}
function followAudio() {
  if (!S.review || !S.review.alignment) return;
  const a = $("#audio");
  if (S.stopAt != null && a.currentTime >= S.stopAt) { a.pause(); S.stopAt = null; }
  const t = a.currentTime - S.sync, cols = S.review.alignment.columns;
  let lo = 0, hi = cols.length - 1, idx = -1;
  while (lo <= hi) { const mid = (lo + hi) >> 1; if (cols[mid].s <= t) { idx = mid; lo = mid + 1; } else hi = mid - 1; }
  if (idx >= 0 && t > cols[idx].e + 0.45) idx = -1;
  if (idx === S.nowCol) return;
  $$(".w.now").forEach(x => x.classList.remove("now"));
  S.nowCol = idx;
  if (idx < 0) return;
  const els = $$('[data-col="' + idx + '"]');
  els.forEach(x => x.classList.add("now"));
  if (S.scroll && !$("#audio").paused) {
    const t0 = els.find(x => x.offsetParent !== null);
    if (t0) { const r = t0.getBoundingClientRect(), m = $("#main").getBoundingClientRect(); if (r.top < m.top + 150 || r.bottom > m.bottom - 40) t0.scrollIntoView({ block: "center", behavior: "smooth" }); }
  }
}
function showSync() { $("#sync-val").textContent = (S.sync > 0 ? "+" : "") + S.sync.toFixed(1) + " s"; }

function showTab(name) {
  S.tab = name;
  $$(".tab").forEach(t => t.classList.toggle("on", t.dataset.tab === name));
  $$(".tabpane").forEach(p => (p.hidden = p.id !== "tab-" + name));
  if (!S.review || !S.review.alignment) return;
  if (name === "transcripts") renderBoxes();
  if (name === "diffs") renderDiffs();
  if (name === "compare") setupCompare();
}

function renderDiffs() {
  const r = S.review, al = r.alignment, mode = $("#diff-mode").value, tbl = $("#diff-table");
  tbl.textContent = "";
  tbl.append(el("thead", {}, el("tr", {}, el("th", { text: "Time" }), r.sources.map(s => el("th", {}, el("span", { class: "chip" }, dot(s.color), s.label))), el("th", { class: "num", text: "Agree" }))));
  const body = el("tbody");
  let shown = 0;
  r.voted.forEach((v, ci) => {
    if (mode === "red" && v.colour !== "red") return;
    if (mode === "amberred" && v.colour === "green") return;
    shown++;
    const cells = al.columns[ci].c.map(w => el("td", { class: w == null ? "no" : (w === v.word ? "win" : ""), text: w == null ? "-" : w }));
    body.append(el("tr", { class: "clickable " + CLS[v.colour], onclick: () => selectCol(ci, false) }, el("td", { text: fmtTime(al.columns[ci].s) }), cells, el("td", { class: "num", text: Math.round(100 * v.score) + "%" })));
  });
  tbl.append(body);
  $("#diff-count").textContent = shown + " of " + r.voted.length + " words. Click a row to listen. Bold is the word that wins the vote.";
}

function sourceOptions() {
  const r = S.review;
  return r.sources.map(s => [s.key, s.label]).concat([["consensus", "Consensus (vote of the sources)"]]);
}
function setupCompare() {
  const r = S.review, a = $("#cmp-a"), b = $("#cmp-b"), opts = sourceOptions();
  const va = a.value, vb = b.value;
  for (const sel of [a, b]) { sel.textContent = ""; for (const [k, l] of opts) sel.append(el("option", { value: k, text: l })); }
  const has = k => opts.some(o => o[0] === k);
  const models = r.sources.filter(s => s.role === "model").map(s => s.key);
  const preset = $("#cmp-preset");
  const need = { silver_gold: has("gold") && has("original"), model_gold: has("gold") && models.length, model_silver: has("original") && models.length, model_model: models.length >= 2, custom: true };
  $$("#cmp-preset option").forEach(o => { o.disabled = !need[o.value]; o.textContent = o.textContent.replace(/ \(not available.*\)$/, "") + (need[o.value] ? "" : " (not available for this recording)"); });
  if (preset.selectedOptions[0] && preset.selectedOptions[0].disabled) preset.value = $$("#cmp-preset option").find(o => !o.disabled).value;
  if (va && has(va)) a.value = va;
  if (vb && has(vb)) b.value = vb;
  const cr = $("#cmp-run");
  cr.textContent = "";
  if (missingModels().length) cr.append(el("p", { class: "muted", text: "Comparisons that involve a model are greyed out because no model has transcribed this recording yet." }),
    el("button", { class: "primary", disabled: S.job.running, onclick: () => runForClip(missingModels().filter(m => m.available).map(m => m.key)), text: "Transcribe this recording with the models" }));
  applyPreset(false);
}
function applyPreset(fromUser) {
  const r = S.review, a = $("#cmp-a"), b = $("#cmp-b"), p = $("#cmp-preset").value;
  const models = r.sources.filter(s => s.role === "model").map(s => s.key), has = k => r.sources.some(s => s.key === k);
  const pickModel = prev => (models.includes(prev) ? prev : models[0]);
  if (p === "silver_gold") { a.value = "gold"; b.value = "original"; }
  else if (p === "model_gold") { a.value = "gold"; b.value = pickModel(b.value); }
  else if (p === "model_silver") { a.value = "original"; b.value = pickModel(b.value); }
  else if (p === "model_model") { a.value = pickModel(a.value); b.value = models.find(m => m !== a.value) || models[0]; }
  else if (!has(a.value) && a.value !== "consensus") a.value = r.sources[0].key;
  const fixed = { silver_gold: [true, true], model_gold: [true, false], model_silver: [true, false], model_model: [false, false], custom: [false, false] }[p];
  a.disabled = fixed[0]; b.disabled = fixed[1];
  $("#cmp-note").textContent = {
    silver_gold: "How far the original (silver) transcript is from the gold transcript. This shows how reliable the silver standard is.",
    model_gold: "Choose the model in B. The reference is the gold transcript, so the score is the model's real error against the corrected transcript.",
    model_silver: "Choose which model in B. The reference is the original (silver) transcript, which is not perfect, so some of the difference is the silver's own mistakes.",
    model_model: "Choose two different models. A is treated as the reference.",
    custom: "Choose any two sources. A is the reference.",
  }[p];
  runCompare(); loadReference(); loadMatrix();
}

async function runCompare() {
  const a = $("#cmp-a").value, b = $("#cmp-b").value, view = $("#cmp-view"), stats = $("#cmp-stats");
  if (!a || !b) return;
  const seq = ++S.cmpSeq;
  if (a === b) { view.textContent = ""; stats.textContent = ""; view.append(el("p", { class: "muted", text: "Choose two different sources." })); return; }
  let d, err = null;
  try { d = await api("/api/clip/" + S.cur + "/compare", { a, b, weights: S.weights }); } catch (e) { err = e; }
  if (seq !== S.cmpSeq) return;
  view.textContent = ""; stats.textContent = "";
  if (err) { view.append(el("p", { class: "muted", text: err.message })); return; }
  const s = d.stats, card = (v, l, t) => el("div", { class: "stat", title: t || "" }, el("b", { text: v }), el("span", { text: l }));
  stats.append(card(pctCap(s.wer), "Word error rate", s.wer > 1 ? "over 100%: B has many more words than A, and every invented word counts as an error" : "(misheard + skipped + invented words) divided by the words in A, the reference"), card(s.S, "Misheard", "Words in A (the reference) that B has as a different word"),
    card(s.D, "Skipped", "Words A has that B does not (missing from B)"), card(s.I, "Invented", "Words B has that A does not (extra in B)"), card(s.n_ref, "Reference words (A)"),
    card(s.kappa == null ? "-" : s.kappa.toFixed(2), "Kappa", "Agreement between A and B beyond chance (1 is perfect)"));
  for (const seg of d.segments) {
    const go = seg.time != null ? () => playRange(seg.time, seg.time + 0.7) : null;
    if (seg.t === "equal") view.append(el("span", { class: "eq", onclick: go }, seg.a), " ");
    else {
      if (seg.a) view.append(el("span", { class: "del", title: "A has this, B does not", onclick: go }, seg.a), " ");
      if (seg.b) view.append(el("span", { class: "ins", title: "B has this, A does not", onclick: go }, seg.b), " ");
    }
  }
}

async function loadReference() {
  const box = $("#reftable"), seq = ++S.refSeq, ref = $("#cmp-a").value;
  let d;
  try { d = await api("/api/clip/" + S.cur + "/reference", { ref, weights: S.weights }); } catch (e) { return; }
  if (seq !== S.refSeq) return;
  box.textContent = "";
  const tbl = el("table", { class: "grid" }, el("thead", {}, el("tr", {}, ["Compared with " + d.ref_label, "Word error rate", "Misheard", "Skipped", "Invented", "Kappa"].map((h, i) => el("th", { class: i ? "num" : "", text: h })))));
  const body = el("tbody"), best = Math.min(...d.rows.map(r => r.wer));
  for (const r of d.rows) {
    body.append(el("tr", { class: "clickable", onclick: () => { $("#cmp-preset").value = "custom"; applyPreset(true); $("#cmp-b").value = r.key; runCompare(); } },
      el("td", {}, el("span", { class: "chip" }, dot(r.color), r.label)),
      [pct(r.wer), r.S, r.D, r.I, r.kappa == null ? "-" : r.kappa.toFixed(2)].map((v, i) => el("td", { class: "num" + (i === 0 && r.wer === best ? " best" : ""), text: String(v) }))));
  }
  tbl.append(body); box.append(tbl);
}

async function loadMatrix() {
  const box = $("#matrix"), seq = ++S.matSeq;
  let m;
  try { m = await api("/api/clip/" + S.cur + "/matrix", { weights: S.weights }); } catch (e) { return; }
  if (seq !== S.matSeq) return;
  box.textContent = "";
  if (!m.keys.length) return;
  const tbl = el("table", { class: "grid" }, el("thead", {}, el("tr", {}, el("th", { text: "Reference \\ compared" }), m.labels.map(l => el("th", { class: "num", text: l })))));
  const body = el("tbody");
  m.rows.forEach((row, i) => body.append(el("tr", {}, el("td", { text: m.labels[i], class: "win" }),
    row.map(v => el("td", { class: "heat", style: v == null ? "" : "background:rgba(220,38,38," + Math.min(0.55, v * 1.6).toFixed(2) + ")", text: v == null ? "-" : (100 * v).toFixed(1) + "%" })))));
  tbl.append(body); box.append(tbl);
}

const SRC_ALL = () => [["original", "Original (silver)"], ["gold", "Gold transcript"]].concat(S.state.models.map(m => [m.key, m.label]))
  .concat([["consensus_models", "Consensus of the models"], ["consensus_all", "Consensus of the models + original"]]);

async function showResults() {
  S.tablesAuto = false;
  S.errorsAuto = false;
  $("#empty").hidden = true; $("#clipview").hidden = true; $("#results").hidden = false;
  hideTip();
  if (!$("#res-a").options.length) {
    for (const sel of [$("#res-a"), $("#res-b")]) for (const [k, l] of SRC_ALL()) sel.append(el("option", { value: k, text: l }));
    $("#res-b").append(el("option", { value: "*models", text: "All models" }));
  }
  applyResPreset();
  if ($("#res-preset").value === "standard") await showStandard();
}

function applyResPreset() {
  const p = $("#res-preset").value, a = $("#res-a"), b = $("#res-b");
  const set = (x, y) => { a.value = x; b.value = y; };
  if (p === "silver_gold") set("gold", "original");
  else if (p === "models_silver") set("original", "*models");
  else if (p === "models_gold") set("gold", "*models");
  else if (p === "consensus_gold") set("gold", "consensus_models");
  else if (p === "model_model") { const m = S.state.models[0].key; set(m, S.state.models[1].key); }
  const std = p === "standard" || p === "errors", fixed = ["silver_gold", "models_silver", "models_gold", "consensus_gold"].includes(p);
  $("#res-a-wrap").hidden = std; $("#res-b-wrap").hidden = std; a.disabled = fixed; b.disabled = fixed;
  $("#res-go").textContent = std ? "Show" : "Calculate";
  $("#res-recalc").hidden = !std;
  $("#res-note").textContent = {
    standard: "The four standard tables. They update automatically when this page is opened after new model results or new gold transcripts.",
    silver_gold: "How far the original (silver) transcripts are from the gold transcripts, over every recording that has both.",
    models_silver: "Every model against the original (silver) transcripts, over every recording that has both.",
    models_gold: "Every model against the gold transcripts, over every recording that has a gold transcript.",
    consensus_gold: "Does the vote of the models agree with the gold transcripts?",
    model_model: "One model against another, over every recording that has both.",
    errors: "The gold transcripts against every model: errors by type, whether the models make the same errors, and how errors relate to pauses, clip length and position. It updates automatically when opened after new results or gold transcripts.",
    custom: "Any source against any other, over every recording that has both. A is the reference.",
  }[p];
}

async function goResults() {
  const p = $("#res-preset").value;
  if (p === "standard") return showStandard();
  if (p === "errors") return showErrors();
  const ref = $("#res-a").value;
  let hyps = $("#res-b").value === "*models" ? S.state.models.filter(m => m.count > 0).map(m => m.key) : [$("#res-b").value];
  hyps = hyps.filter(h => h !== ref);
  if (!hyps.length) { alert("Choose two different sources."); return; }
  try { await api("/api/project_compare", { ref, hyps }); } catch (e) { alert(e.message); return; }
  pollJob();
}

function resultTable(title, subtitle, rows, opts = {}) {
  const tbl = el("table", { class: "grid" }, el("thead", {}, el("tr", {}, ["Compared with the reference", "Recordings", "Reference words", "Word error rate (95% CI)", "Misheard", "Skipped", "Invented", "Kappa"].map((h, i) => el("th", { class: i ? "num" : "", text: h })))));
  const body = el("tbody"), best = rows.length ? Math.min(...rows.map(r => r.wer)) : null;
  for (const r of rows) {
    const ci = r.ci ? " (" + (100 * r.ci[0]).toFixed(1) + " to " + (100 * r.ci[1]).toFixed(1) + ")" : "";
    const n = x => Number(x).toLocaleString("en-GB"), errors = n(r.S + r.D + r.I) + " errors";
    body.append(el("tr", opts.onrow ? { class: "clickable", onclick: () => opts.onrow(r) } : {}, el("td", { class: "win", text: r.name }),
      [r.clips, n(r.ref_words), pct(r.wer) + ci + ", " + errors, pct(r.sub_pct) + " (" + n(r.S) + ")", pct(r.del_pct) + " (" + n(r.D) + ")", pct(r.ins_pct) + " (" + n(r.I) + ")", r.kappa == null ? "-" : r.kappa.toFixed(2)]
        .map((v, i) => el("td", { class: "num" + (i === 2 && r.wer === best && rows.length > 1 ? " best" : ""), text: String(v) }))));
  }
  if (!rows.length) body.append(el("tr", {}, el("td", { colspan: "8", class: "muted", text: "Nothing to show yet. Either a source is missing for every recording, or the models have not been run." })));
  tbl.append(body);
  return el("div", { class: "card res-table" }, el("h3", { text: title }), subtitle ? el("div", { class: "muted", text: subtitle }) : null, el("div", { class: "tablewrap" }, tbl));
}

async function showStandard() {
  const t = await api("/api/tables"), out = $("#res-out");
  out.textContent = "";
  if (t.stale && !S.tablesAuto && !S.job.running) {
    S.tablesAuto = true;
    try { await api("/api/tables/recalculate", {}); S.job = { running: true, kind: "tables" }; pollJob(); } catch (e) { }
  }
  if (t.stale && S.job.running) out.append(el("div", { class: "card muted", text: "Updating the tables for the current results. The bar at the top shows the progress; they appear here when it finishes." }));
  if (!t.t1) {
    if (!S.job.running) out.append(el("div", { class: "card muted", text: "No tables yet: they need the models to have been run, and some also need gold transcripts." }));
    return;
  }
  out.append(el("div", { class: "card muted" }, "Calculated " + t.created + ". Gold transcripts: " + S.state.gold + ". In every table the reference is named first. The word error rate is the share of the reference's words that are wrong, with a 95% confidence interval from resampling whole recordings. Lower is better; the best value in a table is highlighted. ",
    el("a", { class: "btn", href: "/api/tables.csv", text: "Download CSV" })));
  for (const key of ["t1", "t2", "t3", "t4"]) {
    out.append(resultTable(t[key].title, "Reference: " + t[key].ref, t[key].rows));
    if (key === "t1") { const note = lengthNote(t.t1.left_out, t.originals); if (note) out.append(note); }
  }
}

function fmtCell(value, fmt) {
  if (value == null) return "-";
  if (fmt === "pct") return (100 * value).toFixed(1) + "%";
  if (fmt === "num1") return value.toFixed(1);
  if (fmt === "num2") return value.toFixed(2);
  return String(value);
}

function dataTable(t) {
  const head = el("tr", {}, t.columns.map(c => el("th", { class: c.fmt === "text" ? "" : "num", text: c.label })));
  const body = el("tbody");
  const withCount = (c, r) => fmtCell(r[c.key], c.fmt) + (c.count && r[c.count] != null ? " (" + Number(r[c.count]).toLocaleString("en-GB") + ")" : "");
  for (const r of t.rows) body.append(el("tr", {}, t.columns.map(c => el("td", { class: c.fmt === "text" ? "win" : "num", text: withCount(c, r) }))));
  if (!t.rows.length) body.append(el("tr", {}, el("td", { colspan: String(t.columns.length), class: "muted", text: "Nothing to show: this needs more recordings." })));
  return el("div", { class: "card res-table" }, el("h3", { text: t.title }), t.note ? el("div", { class: "muted", text: t.note }) : null,
    el("div", { class: "tablewrap" }, el("table", { class: "grid" }, el("thead", {}, head), body)));
}

const clock = s => (s == null ? "-" : Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0"));

async function openClipAt(id, t) {
  await openClip(id);
  const a = $("#audio"), go = () => { a.currentTime = t; };
  if (a.readyState >= 1) go(); else a.addEventListener("loadedmetadata", go, { once: true });
}

function exampleTable(list, total) {
  const names = { hallucination: "Hallucination", missing: "Missing stretch", wrong: "Wrong transcription" };
  const head = el("tr", {}, ["Recording", "Model", "Type", "At", "Words", "Gold transcript says", "The model wrote"].map((h, i) => el("th", { class: i === 4 ? "num" : "", text: h })));
  const body = el("tbody");
  for (const x of list) body.append(el("tr", {}, el("td", { class: "win" }, el("a", { href: "#", text: x.recording, title: "Open this recording at " + clock(x.at), onclick: ev => { ev.preventDefault(); openClipAt(x.id, x.at || 0); } })),
    el("td", { text: x.model }), el("td", { text: names[x.type] || x.type }), el("td", { text: clock(x.at) + (x.to != null ? " to " + clock(x.to) : "") }), el("td", { class: "num", text: String(x.words) }),
    el("td", { text: x.gold || "(nothing)" }), el("td", { text: x.heard || "(nothing)" })));
  return el("div", { class: "card res-table" }, el("h3", { text: "Examples to listen to and quote" }),
    el("div", { class: "muted", text: "The largest regions of each type for each model. Click a recording to open it at that time. " + (total > list.length ? "The CSV (examples_all.csv) has all " + total + " regions, including short ones." : "") }),
    el("div", { class: "tablewrap" }, el("table", { class: "grid" }, el("thead", {}, head), body)));
}

async function showErrors() {
  const t = await api("/api/errors"), out = $("#res-out");
  out.textContent = "";
  if (t.stale && !S.errorsAuto && !S.job.running) {
    S.errorsAuto = true;
    try { await api("/api/errors/recalculate", {}); S.job = { running: true, kind: "errors" }; pollJob(); } catch (e) { }
  }
  if (t.stale && S.job.running) out.append(el("div", { class: "card muted", text: "Analysing the errors for the current results. The bar at the top shows the progress (the first time it reads the audio of each recording, which takes longer); the tables appear here when it finishes." }));
  const info = t.info;
  if (!info) { if (!S.job.running) out.append(el("div", { class: "card muted", text: "No analysis yet: it needs recordings that have a gold transcript and a result from every model." })); return; }
  if (!t.tables || !t.tables.length) {
    out.append(el("div", { class: "card muted", text: "Nothing to analyse yet. It needs recordings that have a gold transcript and a result from every model: " + info.gold_recordings + " recording(s) have a gold transcript, and " + info.not_used_missing_model + " of them lack a result from at least one model." }));
    return;
  }
  const names = Object.fromEntries((S.state.models || []).map(m => [m.key, m.short || m.label]));
  const missing = Object.entries(info.missing_by_model || {}).filter(([k, v]) => v).map(([k, v]) => v + " without " + (names[k] || k)).join(", ");
  const intro = el("div", { class: "card muted" }, "Calculated " + t.created + ". " + info.recordings + " recordings are analysed: each has a gold-standard (reference) transcript and a result (the hypothesis) from every model (" + info.not_used_missing_model + " recording(s) with a gold transcript are left out because a model has no result for them" + (missing ? ": " + missing : "") + "). Text is normalised before scoring: lower case, no punctuation, numbers as words, British and American spelling made equal, filler words ignored. A hallucination is a run of at least " + t.settings.run + " invented words and a missing stretch a run of at least " + t.settings.run + " skipped words (error_run_length in config.json); these two labels are this tool's own, because there is no standard definition. A pause is a stretch of at least half a second within 9 dB of the recording's noise floor, measured from loudness rather than by a trained voice detector. Everything here is an association, not a proven cause. ",
    el("a", { class: "btn", href: "/api/errors.zip", text: "Download the CSV files" }));
  out.append(intro);
  if (info.models_without_results && info.models_without_results.length) out.append(el("div", { class: "card muted", text: "Left out because they have no results yet: " + info.models_without_results.join(", ") }));
  for (const table of t.tables) out.append(dataTable(table));
  if (t.examples && t.examples.length) out.append(exampleTable(t.examples, t.n_examples));
  out.append(termsCard());
}

function termsCard() {
  const items = [
    ["Reference, hypothesis, correct words, word error rate (total error), word accuracy, and every percentage taken over the reference words. Misheard, skipped and invented are plain names for the substitutions, deletions and insertions of the standard", "NIST Scoring Toolkit (SCTK): the sclite documentation and score reports."],
    ["Normalising the text before scoring (lower case, no punctuation, numbers as words, British and American spelling made equal, filler words ignored)", "As in the Open ASR Leaderboard (Srivastav et al., 2025, arXiv:2510.06961), which follows Whisper's English normaliser, including number normalisation and spelling standardisation."],
    ["95% intervals by resampling recordings", "Bisani and Ney (2004), ICASSP: Bootstrap estimates for confidence intervals in ASR performance evaluation. Recordings from one speaker are not independent; Liu (2019, arXiv:1912.09508) describes a blockwise bootstrap for dependent data."],
    ["Agreement between models (kappa)", "Cohen (1960), Educational and Psychological Measurement 20(1)."],
    ["Pauses and non-vocal share as a factor in hallucination", "Koenecke et al. (2024), Careless Whisper, ACM FAccT. They measured it with voice activity detectors; this tool measures it from loudness."],
    ["Hallucination, missing stretch, wrong transcription", "No standard definition exists. These labels are this tool's own, built from the NIST error types. Compare Baranski et al. (2025, arXiv:2501.11378), who treat any output for audio with no speech as a hallucination."],
  ];
  return el("div", { class: "card res-table" }, el("h3", { text: "Terms and where they come from" }),
    el("ul", { class: "terms" }, items.map(([term, source]) => el("li", {}, el("b", { text: term + ". " }), source))));
}

function showProject() {
  const r = S.project, out = $("#res-out");
  out.textContent = "";
  if (!r || !r.rows) { out.append(el("div", { class: "card muted", text: "No result." })); return; }
  out.append(resultTable("Compared against " + r.ref_label + " (the reference)", "Recordings that have both sources are used. Click a row to see its recordings.", r.rows,
    { onrow: row => showClipsFor(row.key) }));
  const first = r.rows.length ? r.rows[0].key : null;
  const note = lengthNote(r.left_out, null);
  if (note) out.append(note);
  out.append(el("div", { id: "res-clips" }));
  if (first) showClipsFor(first);
  out.append(el("div", { class: "card muted" }, el("a", { class: "btn", href: "/api/project_compare/csv", text: "Download every recording's result (CSV)" })));
}
function showClipsFor(key) {
  const r = S.project, box = $("#res-clips"), rows = (r.clips[key] || []);
  box.textContent = "";
  const label = (r.rows.find(x => x.key === key) || {}).name || key;
  const tbl = el("table", { class: "grid" }, el("thead", {}, el("tr", {}, ["Recording", "Reference words", "Word error rate", "Misheard", "Skipped", "Invented", "Kappa"].map((h, i) => el("th", { class: i ? "num" : "", text: h })))));
  const body = el("tbody");
  for (const c of rows.slice(0, 500)) body.append(el("tr", { class: "clickable", onclick: () => { const cl = S.clips.find(x => x.label === c.clip); if (cl) { openClip(cl.id).then(() => showTab("compare")); } } },
    el("td", { class: "win", text: c.name }), [c.n_ref, pct(c.wer), c.S, c.D, c.I, c.kappa == null ? "-" : c.kappa.toFixed(2)].map(v => el("td", { class: "num", text: String(v) }))));
  tbl.append(body);
  box.append(el("div", { class: "card" }, el("h3", { text: label + ": every recording, worst first" }), el("div", { class: "muted", text: "Click a recording to open it on the Compare tab." }), el("div", { class: "tablewrap" }, tbl)));
}

let polling = false;
async function pollJob() {
  if (polling) return; polling = true;
  const bar = $("#jobbar");
  for (;;) {
    let j;
    try { j = await api("/api/progress"); } catch (e) { break; }
    S.job = j;
    renderCheckButton();
    bar.hidden = !j.running;
    if (j.running) {
      const what = j.kind === "tables" ? "Calculating the tables" : j.kind === "errors" ? "Analysing the errors" : j.kind === "compare" ? "Comparing all recordings" : j.kind === "install" ? "Installing" : "Transcribing";
      $("#job-msg").textContent = what + ": " + (j.message || j.current || "starting") + (j.kind === "models" || j.kind === "compare" ? "  (" + j.done + " of " + j.total + ")" : "");
      $("#job-fill").style.width = (j.kind === "install" ? 100 : (j.total ? Math.round(100 * j.done / j.total) : 0)) + "%";
      $("#job-log").textContent = (j.log || []).slice(-6).join("\n");
      if (j.kind === "models" && j.done !== S.lastDone) { S.lastDone = j.done; if (S.cur && !$("#clipview").hidden) await fetchReview(); }
    } else {
      bar.hidden = true; S.lastDone = -1;
      if (j.errors && j.errors.length) alert("Finished with problems:\n\n" + j.errors.join("\n"));
      await loadState(); await loadClips();
      if (j.kind === "compare") { S.project = await api("/api/project_compare/result"); if (!$("#results").hidden) showProject(); }
      else if (!$("#results").hidden && $("#res-preset").value === "standard") showStandard();
      else if (!$("#results").hidden && $("#res-preset").value === "errors") showErrors();
      if (S.cur && !$("#clipview").hidden) await fetchReview();
      break;
    }
    await new Promise(r => setTimeout(r, 1200));
  }
  polling = false;
}

function bind() {
  for (const id of ["q", "f-has", "sort"]) $("#" + id).addEventListener("input", renderList);
  $("#btn-rescan").onclick = async () => { await api("/api/rescan", {}); await loadState(); await loadClips(); };
  $("#btn-results").onclick = showResults;
  $("#gold-pill").onclick = showResults;
  $("#res-back").onclick = () => { $("#results").hidden = true; if (S.cur) $("#clipview").hidden = false; else $("#empty").hidden = false; };
  $("#res-preset").onchange = () => { applyResPreset(); const v = $("#res-preset").value; if (v === "standard") showStandard(); else if (v === "errors") showErrors(); };
  $("#res-a").onchange = () => { $("#res-preset").value = "custom"; applyResPreset(); };
  $("#res-b").onchange = () => { $("#res-preset").value = "custom"; applyResPreset(); };
  $("#res-go").onclick = goResults;
  $("#res-recalc").onclick = async () => { try { await api($("#res-preset").value === "errors" ? "/api/errors/recalculate" : "/api/tables/recalculate", {}); pollJob(); } catch (e) { alert(e.message); } };
  $("#btn-help").onclick = () => { const s = $("#help-colab"); if (!s.firstChild) s.append(colabSteps(false)); $("#help-dialog").showModal(); };
  $("#help-close").onclick = () => $("#help-dialog").close();
  $("#job-cancel").onclick = () => api("/api/cancel", {});
  $("#btn-run").onclick = openRunDialog;
  $("#btn-next").onclick = openNextDialog;
  $("#next-close").onclick = () => $("#next-dialog").close();
  $("#run-close").onclick = () => $("#run-dialog").close();
  $("#run-release").onclick = async () => { const r = await api("/api/release", {}); alert(r.released ? "Freed the memory used by " + r.released + " loaded model(s)." : "No model is kept in memory."); };
  $("#run-go").onclick = startRun;
  $$(".tab").forEach(t => (t.onclick = () => showTab(t.dataset.tab)));
  $("#prev").onclick = () => stepClip(-1); $("#next").onclick = () => stepClip(1);
  $("#btn-check-clip").onclick = checkClipAgain;
  $("#back3").onclick = () => ($("#audio").currentTime = Math.max(0, $("#audio").currentTime - 3));
  $("#fwd3").onclick = () => ($("#audio").currentTime += 3);
  $$(".speed").forEach(b => (b.onclick = () => { $("#audio").playbackRate = parseFloat(b.dataset.s); $$(".speed").forEach(x => x.classList.toggle("on", x === b)); }));
  $("#sync-plus").onclick = () => { S.sync = Math.round((S.sync + 0.1) * 10) / 10; persist(); showSync(); followAudio(); };
  $("#sync-minus").onclick = () => { S.sync = Math.round((S.sync - 0.1) * 10) / 10; persist(); showSync(); followAudio(); };
  const a = $("#audio");
  a.addEventListener("play", startTicking);
  for (const ev of ["seeked", "timeupdate", "pause"]) a.addEventListener(ev, followAudio);
  a.addEventListener("pause", () => { if (S.stopAt != null && a.currentTime < S.stopAt - 0.15) S.stopAt = null; });
  $("#next-flag").onclick = () => gotoFlag(1); $("#prev-flag").onclick = () => gotoFlag(-1);
  $("#p-equal").onclick = () => setPreset("equal"); $("#p-human").onclick = () => setPreset("human"); $("#p-models").onclick = () => setPreset("models");
  for (const [id, key] of [["thr-g", "green"], ["thr-a", "amber"]]) $("#" + id).addEventListener("change", e => { S.thr[key] = Math.min(1, Math.max(0, parseFloat(e.target.value) || 0)); persist(); fetchReview(); });
  $("#opt-colour").onchange = e => { S.colour = e.target.checked; renderBoxes(); };
  $("#opt-scroll").onchange = e => { S.scroll = e.target.checked; $("#scroll-note").textContent = ""; };
  const youScrolled = () => {
    if (!S.scroll) return;
    S.scroll = false; $("#opt-scroll").checked = false;
    $("#scroll-note").textContent = "  Scroll along is off because the page was scrolled. Tick it to follow the audio again.";
  };
  document.addEventListener("wheel", e => { if (e.target.closest && e.target.closest("#main")) youScrolled(); }, { capture: true, passive: true });
  document.addEventListener("touchmove", e => { if (e.target.closest && e.target.closest("#main")) youScrolled(); }, { capture: true, passive: true });
  document.addEventListener("keydown", e => {
    if (["PageUp", "PageDown", "Home", "End", "ArrowUp", "ArrowDown"].includes(e.key)) {
      const t = e.target, tag = (t.tagName || "").toLowerCase();
      if (tag !== "input" && tag !== "textarea" && tag !== "select") youScrolled();
    }
  }, true);
  document.addEventListener("pointerdown", e => {
    const t = e.target;
    if (t && t.nodeType === 1 && (t.id === "main" || (t.classList && t.classList.contains("boxbody"))) && e.offsetX >= t.clientWidth) youScrolled();
  }, true);
  $("#diff-mode").onchange = renderDiffs;
  $("#cmp-preset").onchange = () => applyPreset(true);
  $("#cmp-a").onchange = () => { if ($("#cmp-preset").value !== "model_model") $("#cmp-preset").value = "custom"; applyPreset(true); };
  $("#cmp-b").onchange = () => { runCompare(); };
  $("#cmp-swap").onclick = () => { const x = $("#cmp-a").value; $("#cmp-preset").value = "custom"; $("#cmp-a").disabled = false; $("#cmp-b").disabled = false; $("#cmp-a").value = $("#cmp-b").value; $("#cmp-b").value = x; runCompare(); loadReference(); };
  document.addEventListener("mouseover", e => { const w = e.target.closest && e.target.closest(".w[data-col]"); if (w) showTip(w); else if (!e.target.closest("#tip")) hideTip(); });
  document.addEventListener("scroll", hideTip, true);
  document.addEventListener("keydown", e => {
    const t = e.target, tag = (t.tagName || "").toLowerCase(), type = (t.type || "").toLowerCase();
    const typing = tag === "textarea" || tag === "select" || (tag === "input" && !["checkbox", "radio", "button"].includes(type));
    if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
    const pressable = tag === "button" || (tag === "input" && ["checkbox", "radio", "button"].includes(type));
    if (e.key === " " && !pressable && !$("#clipview").hidden) { e.preventDefault(); if (a.paused) a.play().catch(() => {}); else a.pause(); }
    else if (e.key === "n" || e.key === "N") gotoFlag(1);
    else if (e.key === "p" || e.key === "P") gotoFlag(-1);
    else if (e.key === "Escape") hideTip();
  });
}

function stepClip(d) {
  const rows = filtered(), i = rows.findIndex(c => c.id === S.cur), t = rows[i + d];
  if (t) openClip(t.id); else if (d > 0) alert("That was the last recording in this list.");
}

function colabSteps(withControls) {
  const li = (...kids) => el("li", {}, ...kids);
  const steps = [
    li(el("b", { text: "Check that uploading is permitted. " }), "Uploading recordings to Colab copies them to Google's servers. Proceed only if the data-sharing agreement and ethics approval allow it (confirm with the supervisor when unsure)."),
    li(el("b", { text: "Download the package. " }), "It holds the audio of the next recordings (no transcripts), this tool's code, the script ", el("code", { text: "colab_run.py" }), " and a notebook. ",
      withControls ? el("span", {}, el("a", { class: "btn", href: "#", id: "colab-dl", text: "Download the package", onclick: downloadColab }), el("span", { id: "colab-dl-msg", class: "muted" })) : "Use the Download button in Transcribe next 100."),
    li(el("b", { text: "Unzip it. " }), "Inside is ", el("code", { text: "colab_package.ipynb" }), " (the notebook). Keep the original zip as well: it is uploaded in step 6."),
    li(el("b", { text: "Open Colab. " }), "Go to ", el("code", { text: "colab.research.google.com" }), " and sign in with a Google account. Choose ", el("b", { text: "File, Upload notebook" }), ", then ", el("b", { text: "Upload" }), " and pick ", el("code", { text: "colab_package.ipynb" }), "."),
    li(el("b", { text: "Switch on the graphics card. " }), "In the menu bar choose ", el("b", { text: "Runtime, Change runtime type" }), ". Under ", el("b", { text: "Hardware accelerator" }), " pick a ", el("b", { text: "GPU" }), " (the free one is called T4 GPU), press ", el("b", { text: "Save" }), ", then press ", el("b", { text: "Connect" }), " at the top right."),
    li(el("b", { text: "Run cell 1. " }), "Press the round play button at the left of the first cell. When ", el("b", { text: "Choose files" }), " appears, pick the package ", el("b", { text: "zip" }), " (the zip itself, not the unzipped folder) and wait for the upload."),
    li(el("b", { text: "Run cell 2. " }), "It runs ", el("code", { text: "colab_run.py" }), ": it installs what the models need (a few minutes; red lines about \"dependency conflicts\" are normal if it carries on), checks that each model loads, transcribes every recording, and downloads ", el("code", { text: "results.zip" }), " when it has finished. Leave the tab open. The graphics card is confirmed in its first lines."),
    li(el("b", { text: "If Colab stops half way " }), "(it can disconnect on the free plan), everything in that session is lost. Start again with the same package: these recordings are still marked as waiting, and the button ", el("b", { text: "Download it again" }), " in this window gives the same package."),
    li(el("b", { text: "Bring the results back here. " }), withControls
      ? el("span", {}, "Choose ", el("code", { text: "results.zip" }), ": ", el("input", { type: "file", accept: ".zip", id: "colab-file" }), " ", el("button", { onclick: importColab, text: "Import results from Colab" }), el("div", { id: "colab-msg", class: "muted" }))
      : "In Transcribe next 100, choose results.zip and press Import results from Colab. The recordings then show as compared in the list."),
  ];
  return el("ol", { class: "steps" }, steps);
}

async function downloadColab(ev) {
  ev.preventDefault();
  const n = Math.max(1, parseInt($("#next-n").value, 10) || 100), msg = $("#colab-dl-msg");
  msg.textContent = "  Preparing ...";
  let r;
  const query = "&n=" + n + ($("#next-gold") && $("#next-gold").checked ? "&gold_only=1" : "") + ($("#next-finish") && $("#next-finish").checked ? "&finish_partial=1" : "");
  try { r = await fetch("/api/colab/export?check=1" + query); } catch (e) { msg.textContent = "  Could not reach the program. Is the black Command Prompt window still open?"; return; }
  if (r.status === 404) { msg.textContent = "  The program that is running does not have this feature: it is an older copy than this page. Close the black Command Prompt window, start the tool again (python app.py), press Ctrl+F5, and try again."; return; }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) { msg.textContent = "  " + (j.error || "Could not make the package."); return; }
  msg.textContent = "  A package of " + j.count + " recording(s) (" + j.gold + " with a gold transcript), up to about " + j.mb + " MB. The browser is downloading it. These recordings are now marked as waiting for results, so the next package takes different ones.";
  window.location.href = "/api/colab/export?" + query.slice(1);
}

async function releaseWaiting(number) {
  if (!confirm("Let these recordings be taken again? Do this only if the results of this package will not be imported, or to start it again from scratch.")) return;
  await api("/api/colab/release", { batch: number });
  await openNextDialog();
}

async function openNextDialog() {
  await loadState();
  const body = $("#next-body"), st = S.state, req = st.models.filter(m => !m.optional), c = st.counts || { never: st.pending, partial: 0, waiting: 0 };
  body.textContent = "";
  const nIn = el("input", { type: "number", min: "1", max: "500", value: "100", id: "next-n", style: "width:80px" });
  const ready = req.filter(m => m.available), blocked = req.filter(m => !m.available);
  body.append(
    el("p", {}, el("b", { text: String(c.never) }), " of the ", String(st.n_clips), " recordings have not been transcribed by any of these models yet:"),
    el("div", { class: "chips" }, req.map(m => el("span", { class: "chip" }, dot(m.color), m.label + (m.available ? "" : " (not installed)")))),
    el("p", { class: "muted", text: "A recording that any of these models has already transcribed, or that is waiting for results from Colab, is never taken again here." + (c.partial ? " Left out for that reason: " + c.partial + " done by some of the models only." : "") }),
    el("p", { class: "muted", text: "Each model is downloaded once, the first time it is used (" + req.map(m => m.short + " " + (m.download || "").replace(/ for the model.*|, plus.*| the first time/, "")).join(", ") + "), and is reused for every recording after that." }),
    el("label", {}, "How many recordings: ", nIn));
  const preview = el("p", { class: "card", id: "next-preview", text: "" });
  body.append(preview);
  const waiting = st.waiting || [];
  if (waiting.length) {
    body.append(el("div", { class: "card" }, el("h3", { text: "Waiting for results from Colab" }),
      ...waiting.map(b => el("div", { class: "btnrow" }, el("span", { text: "Package " + b.id + " (" + b.created + "): " + b.count + " of " + b.of + " recordings are still waiting.  " }),
        el("a", { class: "btn", href: "/api/colab/export?batch=" + b.id, text: "Download it again" }),
        el("button", { class: "small", onclick: () => releaseWaiting(b.id), text: "Release" })))));
  }
  const goldIn = el("input", { type: "checkbox", id: "next-gold" });
  goldIn.checked = false;
  goldIn.disabled = st.gold === 0;
  body.append(el("div", { class: "card" }, el("div", { text: st.gold === 0 ? "There are no gold transcripts yet." : "Recordings with a gold transcript come first, then the rest in name order. There are " + st.gold + " gold transcript(s); " + st.gold_pending + " of them still to be transcribed." }),
    el("label", {}, goldIn, " Only recordings that have a gold transcript (leave out all the others)")));
  const finishIn = el("input", { type: "checkbox", id: "next-finish" });
  finishIn.checked = false;
  finishIn.disabled = !c.partial;
  body.append(el("div", { class: "card" }, el("label", {}, finishIn, " Also finish recordings that only some of the models have done (they are then run again for the missing models)")));
  const here = el("div", { class: "card" }, el("h3", { text: "Transcribe them on this computer" }),
    el("p", { class: "muted", text: "Parakeet takes seconds a recording. Whisper large-v3 and Qwen3-ASR are slow without a graphics card, so 100 recordings can take many hours. The page stays usable meanwhile and Stop is available at any time; finished recordings are kept." }));
  if (blocked.length) here.append(el("p", { text: "Not installed yet, so they will be skipped: " + blocked.map(m => m.label).join(", ") + ". Install them from a recording's page, or use Colab below." }));
  here.append(el("button", { class: "primary big", disabled: !ready.length || S.job.running, text: "Transcribe the next recordings with " + (ready.map(m => m.short).join(", ") || "(nothing is installed)"),
    onclick: () => startNext(ready.map(m => m.key), parseInt(nIn.value, 10) || 100, goldIn.checked, finishIn.checked) }));
  const colab = el("div", { class: "card" }, el("h3", { text: "Or use Google Colab (a graphics card, much faster): the steps" }),
    el("p", { class: "muted", text: "This tool never connects to Colab. A package is downloaded, run in Colab, and the results are brought back." }), colabSteps(true));
  body.append(here, colab);
  const refreshPreview = async () => {
    const n = Math.max(1, parseInt(nIn.value, 10) || 100);
    try {
      const j = await api("/api/next/preview?n=" + n + (goldIn.checked ? "&gold_only=1" : "") + (finishIn.checked ? "&finish_partial=1" : ""));
      preview.textContent = j.count === 0 ? "Nothing is left to take with these choices."
        : "These " + j.count + " recordings would be taken: " + j.gold + " with a gold transcript (always first), " + j.others + " without." + (j.gold_left ? " " + j.gold_left + " more recordings with a gold transcript are still to come after these." : "");
    } catch (e) { preview.textContent = ""; }
  };
  for (const input of [nIn, goldIn, finishIn]) input.oninput = input.onchange = refreshPreview;
  refreshPreview();
  $("#next-dialog").showModal();
}

async function startNext(models, n, goldOnly, finishPartial) {
  if (!models.length) { alert("No model is installed yet."); return; }
  try { const r = await api("/api/run", { models, next: n, gold_only: !!goldOnly, finish_partial: !!finishPartial }); $("#next-dialog").close(); alert("Started: " + r.started + " recordings. The bar at the top shows the progress."); } catch (e) { alert(e.message); return; }
  S.job = { running: true, kind: "models" }; pollJob();
}
async function importColab() {
  const f = $("#colab-file").files[0], msg = $("#colab-msg");
  if (!f) { msg.textContent = "Choose the results.zip file first."; return; }
  const fd = new FormData(); fd.append("file", f);
  msg.textContent = "Importing ...";
  try {
    const r = await fetch("/api/colab/import", { method: "POST", body: fd }), j = await r.json();
    if (!r.ok) { msg.textContent = j.error || "Could not import."; return; }
    msg.textContent = "Imported " + j.imported + " result(s). Skipped " + j.skipped_existing + " already present" + (j.invalid ? ", " + j.invalid + " unreadable" : "") + (j.unknown_recording ? ", " + j.unknown_recording + " for recordings this tool does not have" : "") + ".";
    await loadState(); await loadClips(); if (S.cur && !$("#clipview").hidden) await fetchReview();
  } catch (e) { msg.textContent = "Could not import: " + e.message; }
}

function openRunDialog() {
  const box = $("#run-models");
  box.textContent = "";
  for (const m of S.state.models) {
    const cb = el("input", { type: "checkbox", value: m.key, id: "rm-" + m.key });
    cb.checked = m.available && !m.optional; cb.disabled = !m.available;
    box.append(el("label", {}, cb, el("span", { class: "chip" }, dot(m.color), m.label),
      el("span", { class: "muted", text: (m.optional ? "An alternative model. " : "") + (m.available ? m.count + " of " + S.state.n_clips + " recordings done" : "not installed. Run: " + m.install) })));
  }
  $("#run-dialog").showModal();
}
async function startRun() {
  const models = $$("#run-models input:checked").map(x => x.value);
  const scope = $("input[name=scope]:checked").value, one = scope === "one";
  if (!models.length) { alert("Choose at least one model."); return; }
  if (one && !S.cur) { alert("Open a recording first, or choose another option."); return; }
  try { await api("/api/run", { models, ids: one ? [S.cur] : [], redo: $("#run-redo").checked }); $("#run-dialog").close(); pollJob(); } catch (e) { alert(e.message); }
}

init();
