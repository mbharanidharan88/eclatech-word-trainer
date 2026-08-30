# eclatech-wakeword-trainer

A reusable pipeline for training [microWakeWord](https://github.com/kahrendt/microWakeWord)
models — small streaming TFLite wake-word detectors for ESP32 / TFLite-Micro
devices. Give it a phrase, get a quantized `.tflite` you drop into a firmware
project.

Extracted from the `birds-clock` project (which trained "Hey Fauna" here). The
pipeline is product-agnostic; only the trained model files belong in a
consuming repo.

## Status

| Wake word | Config | Trained? | Cutoff |
|-----------|--------|----------|--------|
| Hey Fauna | [`words/hey-fauna.yaml`](words/hey-fauna.yaml) | ✅ 2026-08-25 (`.tflite` on the training Mac's `~/Downloads`, not yet committed into birds-clock) | 0.82 |
| Thirukkural | [`words/thirukkural.yaml`](words/thirukkural.yaml) | ❌ not started — config ready | — |

## Layout

| Path | What |
|------|------|
| `notebooks/train_wakeword.ipynb` | The training notebook. Runs on Google Colab (needs the GPU). Upstream's example notebook, vendored with a pile of bug fixes baked in — see `docs/TRAINING_HISTORY.md`. |
| `words/<slug>.yaml` | One file per wake word: sample phrases, Piper voices, sample count, Drive checkpoint dir, chosen probability cutoff. The notebook is driven entirely by the one you select. |
| `micro-wake-word/` | Vendored copy of the microWakeWord library (the notebook also `pip install`s upstream fresh on Colab). |
| `piper-voices/` | Local cache of Piper TTS voices (gitignored, ~60 MB each, re-downloadable — names are in the word configs). |
| `scripts/gen_local_samples.py` | Generate positive samples locally with Piper for a quick sanity check, using the same word config. |
| `docs/TRAINING_HISTORY.md` | The "Hey Fauna" run: every upstream breakage hit and how it was worked around. Read before debugging a failed run. |

## Training a new wake word

Training runs on **Google Colab** — it needs the GPU and this repo is cloned
into the Colab session, so the repo must be pushed to a git remote first.

1. **Add `words/<slug>.yaml`** — copy an existing one. Set `sample_texts`
   (spell phonetically — Piper reads them literally), `voices`, `num_samples`,
   and a unique `train_dir` on your Google Drive.
2. **Push this repo to GitHub** (one-time: create the remote, `git push`).
3. **Open `notebooks/train_wakeword.ipynb` in Colab** → Runtime → Change
   runtime type → **GPU**.
   - Cell 1: set `REPO_URL` to this repo's clone URL (one-time).
   - Cell 3: set `WORD` to your slug.
4. **Runtime → Run all.** ~1–2 h on the free tier. Expect disconnects — the
   checkpoint lives on Drive (`train_dir`) and resumes via
   `--restore_checkpoint 1`, so just re-run from cell 11 after reconnecting.
5. **Pick a probability cutoff** from the test metrics printed after training,
   and record it back into the yaml (`suggested_cutoff:`).
6. **The last cell downloads `<slug>.tflite`.** Write a manifest JSON
   ([format / examples](https://github.com/esphome/micro-wake-word-models/tree/main/models/v2))
   and commit both into the firmware project that uses it. For birds-clock,
   then run its `voice-spike/` on-device load test to confirm the op-set loads
   on TFLite-Micro.

### Next: train "Thirukkural" (for birds-clock)

[`words/thirukkural.yaml`](words/thirukkural.yaml) is already written — 4
phonetic spellings, 1500 samples, Drive path
`.../MyDrive/wakeword-training/thirukkural/`. To train it, do steps 2–6 above
with `WORD = 'thirukkural'`. Then in birds-clock: add `thirukkural.tflite` +
manifest, wire the detection to open the Thirukkural detail screen, load-test
via `voice-spike/`.

**Why it's a harder word than "Hey Fauna":**

- It's a single ~4-syllable Tamil word with no "Hey" prefix → false-triggers
  more than a two-word phrase. Hence the higher sample count; expect to push
  the cutoff up, and ideally record a few real "Thirukkural" samples and drop
  them into `generated_samples/` before the augmentation cell.
- Piper's bundled voices are English and will only approximate it. If
  rhasspy/piper-voices has a `ta_IN-*` (Tamil) voice, add it to `voices:` in
  the yaml and add the native spelling `திருக்குறள்` to `sample_texts:` —
  mixed English + Tamil positives cover how users actually say it.

## Known limitations (from the first run)

- **Ambient false-positive rate is not measured.** The
  `ambient_false_positives_per_hour` metric OOM-kills training on free-tier
  Colab (it ignores `batch_size` and loads the whole ambient set per eval
  step), so it was removed from the config. Re-add it if you train with more
  RAM. See `docs/TRAINING_HISTORY.md` bug #5.
- **Piper voices are English.** Non-English wake words are approximated
  phonetically unless you add a matching-language Piper voice.

## Local sample sanity check

```bash
pip install piper-tts pyyaml
python3 scripts/gen_local_samples.py thirukkural --count 40
# writes samples/thirukkural/*.wav — listen to a few before committing to a Colab run
```
