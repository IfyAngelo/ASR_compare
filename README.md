# ASR Compare

A local tool that **shows** the transcript from each speech model next to the original (silver) transcript and the gold
transcript, **colours the words by how many sources agree**, and **compares any of them** with word error rate, the misheard, skipped
and invented words, and Cohen's kappa. It only reads and displays: there is nothing to save and it never changes a transcript.

| Source | What it is |
|---|---|
| **Whisper large-v3** | `openai/whisper-large-v3` (run through faster-whisper, the same weights converted for speed) |
| **Parakeet TDT 0.6B v3** | `nvidia/parakeet-tdt-0.6b-v3`, run through the light `onnx-asr` package (v2 is not used) |
| **Qwen3-ASR 0.6B** | `Qwen/Qwen3-ASR-0.6B`, run through the official `qwen-asr` package (the 1.7B is available as a larger alternative) |
| **Granite Speech 4.1 2B** | `ibm-granite/granite-speech-4.1-2b`, **the replacement to use if one of the models above cannot be installed or run** (not run by default) |
| **Original (silver)** | the transcript that came with the audio |
| **Gold transcript** | the corrected transcripts, read from the `gold_transcripts` folder |

## Set up (Windows)

1. Install Python 3.10 or newer from python.org (tick "Add Python to PATH").
2. Double-click **`run.bat`**. The first time it creates a private environment and installs the packages (a few minutes), then opens
   the tool at <http://127.0.0.1:8765>. To start it again later: open `cmd` in this folder, then `.venv\Scripts\activate`, then `python app.py`.

`requirements.txt` holds the light packages (Flask, NumPy, PyAV, faster-whisper for Whisper, onnx-asr for Parakeet, and python-docx, which is only needed if some transcripts are .docx files). Qwen3-ASR and Granite also need PyTorch and other packages (the page installs them when Install is pressed; or `pip install -U qwen-asr`).
They are slow without a graphics card, so run them on Google Colab or a server.

## Files

```
data/audio/         the recordings (mp3, wav, m4a, mp4, flac ...)
data/transcripts/   the original (silver) transcripts, with the same file names
gold_transcripts/   the corrected (gold) transcripts (the tool only reads this folder)
workspace/          what the tool calculates (model results, tables). Safe to delete; it is rebuilt.
```

Audio and transcripts are matched by file name. Gold transcripts must have the same file names as the originals.
Press **Rescan files** after adding files; the header shows the number of gold transcripts.

## Using the tool, from start to finish

(The same guide is in the tool: press **?** in the top right.)

**1. Put the files in place.** `data/audio` the recordings; `data/transcripts` the original (silver) transcripts with the same file names; `gold_transcripts` the
corrected (gold) transcripts with the same file names (the tool only reads this folder). Press **Rescan files**.

**2. Get the models' transcripts.**
* **One recording:** open it and press **Check this clip again** (top right of the recording; it says *Check this clip now* if no model has run on it yet). It runs the installed
  models on that recording only, and replaces that recording's earlier result from the same model. A confirmation lists the models that will run.
* **The next 100:** **Transcribe next 100** in the header, here or on Google Colab (steps below). It takes recordings that no model has transcribed yet, never one that was done before.
* **Many recordings, overnight:** `python run_models.py`.

**3. Read one recording (Transcripts tab).** One box per source with the model's name on top. Words are coloured by how many sources agree (green, amber, red). Hover for
what every source heard, click to play, N and P jump between amber and red words. Each box shows its error rate "vs gold" or "vs silver". The **Disagreements** tab lists only
the amber and red words.

**4. Compare (Compare tab).** Pick what to compare from the drop-down (silver against gold, a model against gold, a model against silver, one model against another, anything
against anything). A is always the reference. The result is the word error rate, the misheard, skipped and invented words, and kappa, plus every other source scored against A.

**5. All recordings (Results and comparisons).** Pick the comparison from the drop-down (the four standard tables, all models against gold, and so on) and press Calculate. Rows give the
number of recordings, the word error rate with a 95% confidence interval, and the misheard, skipped and invented words. Download as CSV.

**6. Finding recordings.** The drop-down above the list filters it: *Compared* (a model has transcribed it), *Not compared yet*, *Has a gold transcript*, *No gold transcript yet*,
*All models run*, *Some model not run yet*. The next drop-down sorts, for example most disagreement first.

**A sensible order of work:** run the models on the gold recordings (they come first), then on about 10 others; look at a few to see where the models differ; as recordings are corrected, run *all models against gold* and *silver
against gold*; keep adding gold transcripts; the four standard tables update automatically when the Results page is opened.

## If a button shows "404 Not Found", or a red bar appears at the top

The page and the program must be the same version (this one is version 14). The page files are read fresh each time, but the program keeps running as it was started, so copying new files over
while the black Command Prompt window is still open gives a new page on top of an old program. The old program does not know the new buttons and answers 404.
**Fix:** close the black window, start the tool again (`.venv\Scripts\activate`, then `python app.py`), and press Ctrl+F5 in the browser. The red bar appears automatically when the versions differ.

## Transcribe the next 100 recordings, here or on Colab

The **Transcribe next 100** button (top right) takes the next 100 recordings, in name order with numbers as numbers (501 before 1001), that **no model has transcribed yet**, and transcribes them with all the installed
models at once. The number is adjustable (100 by default). It skips models that are not installed yet, can be stopped at any time (finished recordings are kept), and shows how the recordings stand:
never transcribed, transcribed by some of the models only, and waiting for results from Colab.

**A recording is never taken twice.** A recording that any of the three models has already transcribed is left out, and so is a recording that is **waiting for results from Colab**: when a package is downloaded, its recordings are
marked as waiting until their results are imported, so pressing the button again gives 100 different recordings. In the window, **Download it again** gives the same package (if the package was lost) and **Release** lets those recordings be taken again (if the results will not be imported).
Two boxes change this on purpose: **Only recordings that have a gold transcript**, and **Also finish recordings that only some of the models have done**, which takes recordings that some models have done and runs them again for the missing models only (the package then carries the results that already exist).

**Gold recordings always come first.** Models can only be scored against gold on recordings that have both, so every batch is filled first with the recordings that have a gold transcript (in name order, numbers as numbers),
and only then with the rest. The window shows it before any button is pressed: *These 100 recordings would be taken: 100 with a gold transcript (always first), 0 without*, and how many gold recordings are still to come.
Tick **Only recordings that have a gold transcript** to leave out all the others. A corrected transcript counts only if the file has text in it (an empty or unfinished copy does not).
New corrected transcripts can be added to `gold_transcripts` at any time while the tool runs: the folder is read every time, so nothing needs a restart or rescan (the header counter updates the next time the page loads or Rescan files is pressed).
Results are never deleted by a new run, so the **Compared** filter counts every recording that has a result from at least one model. `python count_results.py` shows the exact breakdown (read-only).

### Google Colab, step by step

This tool never connects to Colab; the two zip files are moved manually.
1. **Check that uploading is permitted.** Uploading recordings to Colab copies them to Google's servers. Proceed only if the data-sharing agreement and ethics approval allow it.
2. **Download the package** (Transcribe next 100, Download the package). It holds the audio of the next recordings (no transcripts), this tool's code, the script `colab_run.py` and a notebook.
3. **Unzip it.** Inside is `colab_package.ipynb`. Keep the original zip too.
4. **Open Colab:** `colab.research.google.com`, sign in, **File, Upload notebook, Upload**, choose `colab_package.ipynb`.
5. **Switch on the graphics card:** **Runtime, Change runtime type**, under **Hardware accelerator** pick a GPU (the free one is called T4 GPU), press **Save**, then **Connect**.
6. **Run cell 1.** When *Choose files* appears, pick the package **zip** (not the unzipped folder).
7. **Run cell 2.** It runs `colab_run.py`, which installs what the models need (a few minutes; red lines about "dependency conflicts" are normal if it carries on), checks that each model loads, transcribes every recording, packs `results.zip` and downloads it. Leave the tab open.
8. **If Colab stops half way,** everything in that session is lost. Start again with the same package: the recordings are still marked as waiting, and **Download it again** gives the same package.
9. **Afterwards, remove the recordings from Colab:** **Runtime, Disconnect and delete runtime**. Keep `results.zip`; delete the notebook from Google Drive when it is no longer needed.
10. **Back in ASR Compare:** Transcribe next 100, choose `results.zip`, **Import results from Colab**. The recordings stop waiting and show as compared.

**Without the notebook:** upload `colab_run.py` (it is also at the top of the package zip) to Colab and run `%run colab_run.py` in a cell. It asks for the package zip. On any other computer with a graphics card:
`python colab_run.py --zip asr_compare_colab_next100.zip`. Options: `--check` (only check the models and the graphics card), `--models parakeet-v3 qwen3-asr-0.6b` (only these), `--skip-install`, `--allow-cpu`.
It stops with a clear message if no graphics card is visible, and delivers whatever finished even if one model failed.

**Data protection.** Uploading recordings to Colab copies them to Google's servers. Many data-sharing agreements and ethics approvals (and the project plan's
data-governance checklist, which says to keep data on university storage and send no audio to external services) do not allow that, especially for health
recordings. Confirm with the supervisor before use. The same package can be run on a university computer or server with a GPU instead: unzip it there and
run `python colab_run.py --zip` or `python run_models.py`.

## The quick way: open a recording and press the button

Open any recording. If the models have not transcribed it yet, the page says so, **names each model in its own box**, and shows the buttons:
* **Transcribe this recording with ...** runs the installed models on this recording. Each box fills in as soon as its model has finished.
* **Install ...** installs a model's packages (no typing in cmd). Whisper and Parakeet are installed by `run.bat`; Qwen3-ASR and Granite
  are large (they install PyTorch) so they are installed only when the button is pressed and confirmed.
* If Qwen3-ASR cannot be installed on this computer, the page offers **Granite Speech 4.1 2B** as the replacement.

Parakeet takes seconds. Whisper large-v3 and Qwen3-ASR are slow without a graphics card (allow several minutes per recording): for many recordings use
`run_models.py` below, on Google Colab or a server.

## Parakeet is run exactly like the other models

Every model, Parakeet included, goes through the same plain steps: the recording is cut into pieces of at most 28 seconds at pauses, soft speech is lifted gently (the same for all), silent pieces
are skipped, and the model writes its transcript. **Nothing extra is done for Parakeet.** Parakeet v3 does sometimes leave words out, most often near the end of a piece of audio; that is how the model
behaves, and what to do about it belongs to the fine-tuning step, not to the comparison.

For the record, three extras were tried and are **off by default** (they stay in the code for experiments, as settings): padding the end of each piece with the recording's own quiet (`parakeet_tail_pad_s`; it helped
clean clips but made a telephone-style recording worse), giving each piece some of the real audio that follows it (`parakeet_lookahead_s`; it looked better on a first set of test recordings and then did not
hold up on 24 fresh ones), and transcribing again on their own the stretches where the model wrote nothing (`parakeet_recover_gaps`; better in 6 of 53 test recordings and worse in none, but still an extra step).
One difference remains: Parakeet is run as the compressed (int8) ONNX build (`parakeet_quantization`), the light version that suits a laptop; `"parakeet_quantization": null` under `settings` in `config.json`
selects full precision (not tested here).

## Scrolling while the audio plays

The page follows the playing word only until the page is scrolled manually. Scrolling with the mouse wheel, touch, the scroll keys, or by dragging a scroll bar switches **Scroll along while playing** off (a note says so). Tick it again to follow the audio again.

## Download sizes, and what is downloaded when

A model is downloaded **once**, the first time it is used, and kept on this computer (in the Hugging Face cache folder of the user profile). It is never downloaded
again for another recording, and not again after the tool is restarted. After a run the models also stay loaded in memory (`keep_models_loaded` in `config.json`,
2 by default), so the next recording starts straight away; the **Free memory** button in the Run models window releases them.

| Model | Download (the model files) | Notes |
|---|---|---|
| Whisper large-v3 | about 3.1 GB | the baseline |
| Whisper large-v3-turbo | about 1.6 GB | half the size, same family |
| Parakeet TDT 0.6B v3 | about 0.7 GB | no PyTorch needed; seconds per recording |
| Qwen3-ASR 1.7B | about 4.7 GB | needs PyTorch and other packages |
| Qwen3-ASR 0.6B | about 1.9 GB | same package, same code, a smaller model |
| Granite Speech 4.1 2B | about 4.8 GB | bigger than Qwen, so not a way to save space |

On Windows the PyTorch download itself is small (about 124 MB); the model files are the big part. The sizes above were read from Hugging Face.
To use a smaller model, press **Use ... instead of ...** in the yellow banner on a recording, or set `"requested"` in `config.json`. The choice is remembered.

## Step 1: get a transcript from each model for many recordings

```
python run_models.py --check                   which models are installed; is a graphics card available?
python run_models.py --limit 3                 try 3 recordings first
python run_models.py                           the four models on every recording (skips finished ones)
python run_models.py --models granite-speech-4.1-2b      the replacement model
python run_models.py --models parakeet-v3 qwen3-asr-1.7b    only these
python run_models.py --clip 11803              only recordings whose name contains 11803
python run_models.py --status                  how far has it got?
```

It can be stopped (Ctrl+C) and restarted. For a graphics card, use the Colab package made by **Transcribe next 100** (it runs `colab_run.py`), or run this script on a university computer or server with a GPU. Each model is also available from the **Run models** button for a few recordings.

How the models are run, so that the comparison is fair: every recording is cut into pieces of at most 28 seconds at pauses and every model gets the
same pieces (some models return **nothing, with no error,** on long recordings: Parakeet did this on a 104 second file); soft speech is lifted
gently before any model hears it (`"level_audio": false` turns it off); silent pieces are not given to a model; and a piece with clear speech
that comes back empty is retried in halves and, if it is still empty, flagged on the page as a **possible gap** with a Listen button.

## Step 2: look at a recording

Open a recording on the left. The audio player stays at the top while the page scrolls.

**Transcripts** shows one box per source with the **model's name on top** (and its Hugging Face name), the original (silver) and, when there is one,
the gold transcript. Boxes can be ticked or unticked to show or hide sources. Words are lined up across all the boxes and coloured by how much of the vote agrees with that exact word:
**green** most agree, **amber** some disagree, **red** the sources disagree. A dashed underline means that source differs from the consensus.
* **Hover** over a word: a card shows what *every* source heard there.
* **Click** a word: it plays. The word being said is highlighted in every box as the audio plays, and the boxes scroll along.
* **Next word to check** (or N; P goes back) jumps to the next amber or red word and plays it.
* **Weights and colours**: change how much each source counts (for example the original at 80%) and the colour thresholds. The gold transcript never votes.
* **Highlight timing** (+ and - beside the player): if the highlighted word runs ahead of the audio, press +; if it lags, press -.

**Disagreements** is a table of only the amber and red words, every source's word side by side. Click a row to listen.

**Compare** has a drop-down for what to compare: *original (silver) against gold*, *a model against gold*, *a model against the original*,
*one model against another*, or *anything against anything* (options that need a source the recording does not have are greyed out). The result shows:
the word error rate; the **misheard**, **skipped** and **invented** words; Cohen's kappa; the two texts with the differences marked
(click a word to hear it); a table of **every source scored against A**; and the word error rate between every pair of sources.

## Step 3: results for all recordings

**Results and comparisons** has the same kind of drop-down for the whole project, and the standard tables. Choose
*The four standard tables*, or *silver against gold*, *all models against the silver*, *all models against gold*, *the consensus against gold*,
*one model against another*, or *anything against anything*, and press **Calculate**. Every row gives the number of recordings and reference words,
the word error rate with a 95% confidence interval (recordings are resampled, not words), the misheard, skipped and invented words as a share of the
reference words, and the average kappa. The best result is highlighted; a result's recordings are listed worst first and each opens on the Compare tab.
Everything can be downloaded as CSV. `python make_tables.py` writes the four standard tables to `workspace/tables/`.

How words are counted: lower case, no punctuation, numbers as words, "gonna" as "going to", and hesitations such as "um" ignored (`"ignore_fillers": false` counts them).

## Error analysis: what kind of errors, and are they shared

**Results and comparisons, Error analysis** (or `python error_analysis.py`) reports the error types, whether the models make the same errors, and how errors relate to recording conditions, using the gold transcripts. It uses every recording that has a gold-standard (reference) transcript and a result from every model (the page says how many gold recordings are left out, and which model is missing for them), so the models are compared on the same recordings, and it updates automatically when opened after new results or gold transcripts (the first time it reads the audio of each recording, which takes longer; that is kept for next time).

**Terms, and where they come from.** The scoring terms follow the NIST Scoring Toolkit (SCTK) and its `sclite` program, the de facto standard for scoring speech recognition: the **reference** (the gold-standard transcript) and the **hypothesis** (what the model wrote) are aligned word by word, and the result is reported as **correct words** and **misheard, skipped and invented words** (the standard's substitutions, deletions and insertions), the **word error rate** (sclite calls it Percent Total Error) and the **word accuracy** (100% minus the word error rate), every percentage being a percentage of the reference words. That is why invented words can push the word error rate above 100%. HTK's HResults uses the same quantities (H, S, D, I, N). Sources: the sclite documentation (https://people.csail.mit.edu/joe/sctk-1.2/doc/sclite.htm), a sample sclite report (https://sources.debian.org/src/sctk/2.4.10-20151007-1312Z+dfsg2-3/doc/outputs.htm/), and the NIST Hub-5 benchmark results (https://catalog.ldc.upenn.edu/docs/LDC2002T43/readme.htm), which list Corr, Sub, Del, Ins, Err.

**What has no standard.** There is no agreed definition of "hallucination", "missing stretch" or "wrong transcription". They are this tool's own labels, built on the NIST error types, and a write-up should say so and give the definitions below. Compare Baranski et al. (2025, ICASSP, arXiv:2501.11378), who treat any text produced for audio with no speech as a hallucination, and Koenecke et al. (2024, ACM FAccT, arXiv:2402.08021), who found hallucinations more frequent with longer non-vocal stretches in speakers with aphasia and measured them with voice activity detectors.

**The error types.** The tool lines up each model's words with the gold words (the same minimum-edit alignment as the standard tables, so the totals match). A *run* is a stretch of consecutive errors in that alignment, and its type is the kind of error that dominates it:
* **Hallucination:** a run dominated by invented words, with at least `error_run_length` of them (default 3).
* **Missing stretch:** a run dominated by skipped words, with at least that many.
* **Wrong transcription:** a run dominated by misheard words.
* **Short invented run / short skipped run:** the same as hallucination and missing stretch, but shorter than the run length (usually a single word).
Where several alignments have exactly the same number of errors, neighbouring errors can be reported as one run. The run length is a choice: change it with `error_run_length` and compare.

**The tables.**
* *Word recognition performance by model:* the NIST summary (reference and hypothesis words, correct words, misheard, skipped and invented words, word error rate, word accuracy) with the number of words beside each percentage (for example 6.1% (2,889)) and a 95% interval from a bootstrap over recordings (Bisani and Ney, 2004, ICASSP, doi 10.1109/ICASSP.2004.1326009). Recordings from the same speaker are not independent, so the interval is too narrow when there are several per speaker; Liu (2019, arXiv:1912.09508) describes a blockwise bootstrap for dependent data. The tool does not know the speakers yet.
* *Error runs by type:* runs and words per type, with the models side by side, and (a separate table) hallucination and missing-stretch runs per hour of audio.
* *How the numbers connect:* for each model, the misheard, skipped and invented words, the error words (their sum), the words in all runs, the number of runs, the error positions and the hypothesis words. Words are every error word, runs group neighbouring error words, and positions are reference words, so the three are different units that always reconcile.
* *Do the models make the same errors?* Error positions (reference words that were misheard or skipped, so a model's own positions equal its misheard plus skipped words; invented words are not reference words and are not positions) made by one, two or all models; for each model, how many of its errors the others also make; and Cohen's kappa (Cohen, 1960) between each pair, plus whether two models that substitute the same word choose the same wrong word.
* *Where in the audio:* how many hallucinations sit in a pause or quiet stretch, against the share of correctly transcribed words that sit in quiet audio (the baseline), and how many missing stretches sit where there was clear sound.
* *Errors by recording condition:* by clip length, by the share of the recording spent in pauses, by how far speech stands above the noise (the last two in quarters of the recordings), and *by position in the recording* (thirds).
* *Association:* the Spearman correlation per recording between those features and the error measures, with a 95% bootstrap interval (needs 10 recordings).
* *Examples:* the largest runs of each type with the time in the recording; click a recording to open it at that time. `examples_all.csv` has every run.

**Normalisation.** Both transcripts are normalised before scoring, and equivalent forms are made equal: lower case and no punctuation; numbers written as digits or as words (17 / seventeen, 1,500 / one thousand five hundred, 1995 / nineteen ninety five, 17th / seventeenth, 3.5 / three point five, 50% / fifty percent, £5 / five pounds); British and American spelling (colour / color, realise / realize, centre / center, travelling / traveling, plus common irregular words); contractions ("gonna" / "going to"); and filler words, which are ignored. Spoken numbers are compared without "and" ("hundred and five" equals "hundred five"). A four-digit number from 1100 to 1999 or from 2010 to 2099 is read as a year unless it is written with a thousands separator; other readings of a year (for example "twenty oh five" for 2005) are not recognised. The spelling table maps British spellings to American ones and covers the regular families (-our, -re, -ise, -yse, doubled l) and common irregular words; it does not cover vocabulary differences such as lorry and truck. The Open ASR Leaderboard (Srivastav et al., 2025, arXiv:2510.06961) normalises in the same way with an English normaliser that closely follows Whisper's. The normalisation should be stated in a write-up; the leaderboard paper also notes that the word error rate alone is not enough, which is why this view reports more than one measure.

**What "quiet" and "pause" mean here.** A pause is a stretch of at least half a second within 9 dB of the recording's noise floor (its quietest 10%). When the loud parts of a recording are less than 15 dB above its quietest parts there is no reliable floor, and nothing in that recording is called quiet. This is a measurement of loudness, not a trained voice activity detector, so it cannot tell speech from other sounds; it should be checked against a few recordings that have been listened to, and reported as such. Every figure is an association, not proof of what caused an error.

**Files.** `python error_analysis.py` (options `--models`, `--run`, `--out`) prints the tables and writes `workspace/error_analysis.json`, a folder `workspace/error_analysis` with one CSV per table, `examples_all.csv` and `recordings.csv`. **Download the CSV files** on the page gives the same. The CSV files of the four standard tables keep their original columns and add four count columns at the end (misheard_words, skipped_words, invented_words, error_words).

## Why a percentage can pass 100%, and an original that is cut short

The word error rate is (misheard + skipped + invented words) divided by the words of the **reference**. A percentage of the reference can pass 100% because the invented words are not limited by the reference's length:
if the original has 31 words and a model heard 469, the 438 invented words alone give 438 / 31 = about 1,400%. That is a correct result of the formula, and it is the standard word error rate, but it says nothing about the model: the words were said, the original just stops.

What the tool does about it:
* **A recording's original is checked against what was said.** The number of words that were said comes from the gold transcript when the recording has one, otherwise from the median of the models. If the original has fewer than 60% of them it is **cut short**; more than 160%, **much longer than what was said** (for example a whole web page).
* **The chips on the recording page change for such a recording.** *vs silver* names the problem (*original is cut short: 32 words, about 469 said*) instead of a meaningless rate, and a second chip, *on the part it covers*, compares only the stretch of the recording that the original covers (found wherever it sits: start, middle or end). That figure cannot pass 100%. For every other recording the chips show the ordinary rate, and anything above 100% is shown as *over 100%*, never as a huge number.
* **Table 1 (models against the original) leaves such recordings out**, because they would distort the overall rate. The Results page lists every recording left out, with the number of words in the original and the number that were said, and how many originals in the whole collection are cut short or too long (a finding about the silver standard in its own right). `per_clip.csv` keeps their words counts, a column `original_length` (ok, short or long) and the raw rate they would have had; the table's CSV says how many were left out.
* The other tables (anything against the gold transcript) leave nothing out. Their rates are the standard ones, so they stay comparable with other work.

## Why a highlight can drift, and what was done about it

* Browsers do not time some compressed audio exactly (variable-bitrate MP3 in particular), so the page plays an **exact-time 16 kHz copy** of each recording
  (`"playback_wav": true`). That copy is the audio the models heard.
* Some models place a word's start inside the silence before it, or stretch a word over the pause after it. Word times are corrected using the recording
  itself, **only across clearly silent stretches**; words next to no pause are left exactly as the model gave them.
* The highlight is redrawn every frame and shows a word only while it is being said.
* If it is still off for a recording, use the **Highlight timing** buttons.

## Settings (`config.json`)

| Setting | Meaning |
|---|---|
| `audio_dir`, `transcript_dir`, `gold_dir`, `workspace_dir` | where things are (relative to this folder, or full paths) |
| `error_run_length` | how many words in a row make a hallucination or a missing stretch in the error analysis (default 3) |
| `models` | which models `run_models.py` runs by default |
| `ignore_fillers` | ignore "um", "er" ... when comparing (default true) |
| `playback_wav` | play the exact-time copy (default true) |
| `settings.whisper_model` | `"large-v3"`; use e.g. `"small.en"` for a quick test on a slow computer |
| `settings.parakeet_quantization` | `"int8"` (light) or `null` (full precision) |
| `settings.qwen_timestamps` | `true` also loads Qwen3-ForcedAligner-0.6B to get real word times |
| `settings.level_audio`, `settings.device` | lift soft speech (default true); `"auto"`, `"cpu"` or `"cuda"` |
| `settings.parakeet_tail_pad_s`, `qwen_tail_pad_s`, `whisper_tail_pad_s` | seconds of room tone added after each piece (Parakeet 1.5, the others 0) |
| `settings.tail_pad_mode` | `"room"` (the recording's own background, default) or `"noise"` (faint synthetic noise) |
| `settings.qwen_dtype` | `"auto"`, or `"bfloat16"` to use half the memory on a computer with little RAM |
| `requested` | the models the page asks for, in the order the boxes appear (default: Whisper large-v3, Qwen3-ASR 0.6B, Parakeet v3) |
| `port` | `http://127.0.0.1:<port>`; do not use 5060 or 5061 (browsers block those) |

## Testing

The automated tests in `tests/` (run them with `python -m unittest discover -s tests`) cover the word alignment and metrics, the normalisation of numbers and spelling, the comparison and voting logic, the project wide comparisons, the word time correction, the Colab package and script, and the error analysis. The page was also checked by hand in a browser.

The three models used in the project (Whisper large-v3, Qwen3-ASR 0.6B and Parakeet TDT 0.6B v3) have been run on real recordings. Qwen3-ASR 1.7B and Granite Speech 4.1 2B are supported by the code but have not been run end to end. If a model fails on a machine, `python run_models.py --models <name>` prints the reason and the other models are not affected.

## Privacy

The tool makes no network connection except the one-time download of each speech model from Hugging Face and the installation of packages. It never uploads recordings by itself. The Colab hand-off is manual: the zip file that is uploaded to Google Colab copies the audio to Google's servers, so use it only when the data sharing agreement allows it. If the recordings are covered by a data sharing agreement, keep the `data`, `gold_transcripts` and `workspace` folders on storage that the agreement allows. These folders are excluded from the code repository by `.gitignore` and must not be committed.
