# Training history: "Hey Fauna" (first run)

> Historical record of the first model trained with this pipeline, kept for its
> bug list — the fixes below are already baked into
> `notebooks/train_wakeword.ipynb`. Paths here predate the extraction of this
> pipeline into its own repo: the notebook is now `notebooks/train_wakeword.ipynb`,
> per-word settings now live in `words/*.yaml`, and the `voice-spike/` load test
> stays in the `birds-clock` repo.

Status as of 2026-08-25: **first working model trained.** Wake word is
"Hey Fauna" (changed mid-session from the original plan's "Hey Phoenix" -
`~/.claude/plans/ok-why-only-3-elegant-octopus.md` still says "Hey Phoenix"
in places and hasn't been updated to match).

## Where things actually are

- **Training notebook** (portable, travels with this repo):
  `voice-training/micro-wake-word/notebooks/basic_training_notebook.ipynb`.
  This is a vendored copy of the upstream `kahrendt/microWakeWord` example
  notebook, run on Google Colab (not locally - Colab provides the GPU/compute).
  All bugs hit during training are already fixed in this file as of the last
  commit - see "Bugs fixed" below. Re-uploading this exact file to a fresh
  Colab session and running `Runtime -> Run all` should work cleanly.
- **Training checkpoint**: lives on Google Drive, not in this repo -
  `/content/drive/MyDrive/birds-clock-wakeword/trained_models/wakeword/` (the
  notebook's first code cell mounts this Drive folder automatically).
- **The actual trained model file** (quantized streaming TFLite):
  downloaded to `~/Downloads/stream_state_internal_quant.tflite` on the Mac
  this was trained from. **This has NOT been copied into the repo or moved
  anywhere else yet** - if you need it on another machine, you have to
  manually grab it from that Downloads folder (or re-download it from the
  Drive checkpoint path above) and copy/commit it somewhere in the repo
  yourself; it is not tracked by git right now.
- **Local Piper-based positive samples**: `voice-training/positive_samples/`
  (45 `.wav` files) and `voice-training/generate_positive_samples.sh` still
  say `hey_phoenix` - these are stale/from before the wake-word change and
  were NOT what the actual trained model used (training used 1000 samples
  generated inside the Colab notebook itself with `target_word = 'hey fauna'`,
  not these local files).

## Bugs hit and fixed (all fixed in-notebook, comments explain each)

Several upstream dependencies had silently changed since this notebook was
originally written, causing failures unrelated to anything about this
project's own code:

1. **AudioSet download** - HuggingFace's `agkphysics/AudioSet` mirror moved
   from `.tar` webdataset shards to Parquet files; the notebook's `wget`+`tar`
   cell 404'd. Fixed: streams a bounded sample via `datasets.load_dataset(...,
   streaming=True)` instead.
2. **`datasets` library audio decoding** - versions >=4.0 changed the default
   audio decode backend to `torchcodec`, breaking every
   `row['audio']['path']`/`row['audio']['array']` dict access this notebook
   relies on (`TypeError: 'torchcodec.decoders.AudioDecoder' object is not
   subscriptable`). Fixed: a `pip install -q "datasets<4.0"` pin cell, must
   run before the first `import datasets` in the session.
3. **`piper-sample-generator`** - the whole upstream project was restructured
   into a real PyPI package (`pip install piper-sample-generator`, CLI now
   `python3 -m piper_sample_generator`). Its published package is also
   independently broken: `__main__.py` unconditionally imports the
   unpublished `piper_train` package and crashes on any invocation. Fixed:
   bypassed it entirely, driving plain Piper (`piper-tts`) directly via the
   same `python3 -m piper` CLI already used locally by
   `generate_positive_samples.sh`, looped with randomized length/noise scale.
4. **Colab disconnects wiping all progress** - free-tier Colab reclaims the
   whole VM (including all downloaded data and any local checkpoint) on
   disconnect/idle timeout; this cost one full training run outright. Fixed:
   the notebook's first cell now mounts Google Drive, and `train_dir` in the
   yaml config points at a Drive path, so checkpoints survive a disconnect
   (`--restore_checkpoint 1` picks back up from there).
5. **Ambient false-positive validation OOM-crashing training** - traced into
   `microwakeword/data.py`'s `get_data()`: for `*_ambient` modes it ignores
   `batch_size` entirely and loads the ENTIRE ambient negative dataset
   (`negative_datasets/dinner_party_eval`) into one array every single eval
   step, a fixed ~3.7GB allocation that reliably crashed training on Colab
   free tier's CPU-only ~12GB-RAM runtime (confirmed via `!nvidia-smi` showing
   no GPU was actually attached despite the runtime type being set to T4 -
   likely free-tier GPU quota exhaustion from repeated restarts). Fixed:
   removed the `dinner_party_eval` feature entry from the yaml config
   entirely.

## Known tradeoff / gap

Fix #5 above means **"ambient false positives per hour" was never measured**
for this trained model - only accuracy/recall/precision on the labeled test
set (which is strong: 0% false rejection rate down to a 0.82 cutoff). Real-
world false-trigger rate against ambient background noise is unverified. If
retraining with more RAM available (Colab Pro, or a local GPU machine), re-add
the removed feature entry (see the comment left in its place in the yaml
config cell) to get that metric back.

## Next step

Not started yet: **Phase 1d** from the voice-module plan - verify this exact
`.tflite` file's format/op-set actually loads on the ESP32 TFLite Micro
runtime spike (`voice-spike/`), which so far has only been proven against the
library's own stock "sin(x)" hello-world model, not a real trained
microWakeWord model.
