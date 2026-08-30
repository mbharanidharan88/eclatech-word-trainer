# wakeword-trainer

A reusable pipeline for training [microWakeWord](https://github.com/kahrendt/microWakeWord)
models — small streaming TFLite wake-word detectors for ESP32 / TFLite-Micro
devices. Give it a phrase, get a quantized `.tflite` you drop into a firmware
project.

Extracted from the `birds-clock` project (which trained "Hey Fauna" here). The
pipeline is product-agnostic; only the trained model files belong in a
consuming repo.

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

1. **Add `words/<slug>.yaml`** — copy an existing one. Set `sample_texts`
   (spell phonetically — Piper reads them literally), `voices`, `num_samples`,
   and a unique `train_dir` on your Google Drive.
2. **Push this repo** so Colab can clone it.
3. **Open `notebooks/train_wakeword.ipynb` in Colab.** Runtime → change type to
   GPU. Set `REPO_URL` (cell 1) and `WORD` (cell 3) to your slug.
4. **Runtime → Run all.** ~1–2 h on the free tier; expect disconnects — the
   checkpoint lives on Drive and resumes via `--restore_checkpoint 1`.
5. **Pick a cutoff** from the test metrics printed after training. Record it
   back into the yaml (`suggested_cutoff:`).
6. **Last cell downloads `<slug>.tflite`.** Write a manifest JSON
   ([format](https://github.com/esphome/micro-wake-word-models/tree/main/models/v2))
   and commit both into the firmware project that uses it.

## Known limitations (from the first run)

- **Ambient false-positive rate is not measured.** The
  `ambient_false_positives_per_hour` metric OOM-kills training on free-tier
  Colab (it ignores `batch_size` and loads the whole ambient set per eval
  step), so it was removed from the config. Re-add it if you train with more
  RAM. See `docs/TRAINING_HISTORY.md` bug #5.
- **Single-word wake words** (e.g. "Thirukkural", no "Hey" prefix) false-trigger
  more than two-word phrases. Use more positives, a higher cutoff, and ideally
  mix in real recorded samples.
- **Piper voices are English.** Non-English wake words are approximated
  phonetically unless you add a matching-language Piper voice.
