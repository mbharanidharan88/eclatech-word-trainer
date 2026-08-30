#!/usr/bin/env python3
"""Generate synthetic positive wake-word samples locally with Piper.

Mirrors what the Colab notebook (notebooks/train_wakeword.ipynb) does in-cloud,
for quick local sanity checks / building a seed set before uploading. Reads the
same per-word config the notebook uses.

    python3 scripts/gen_local_samples.py thirukkural --count 40

Needs `pip install piper-tts pyyaml` and the voices named in the word config
present under piper-voices/ (or pass --voices-dir).
"""
import argparse
import random
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("word", help="name of a file in words/ (without .yaml)")
    ap.add_argument("--count", type=int, default=None,
                    help="override num_samples from the config")
    ap.add_argument("--voices-dir", default=str(ROOT / "piper-voices"))
    ap.add_argument("--out", default=None, help="output dir (default: samples/<slug>/)")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "words" / f"{args.word}.yaml").read_text())
    texts = cfg["sample_texts"]
    voices = cfg["voices"]
    count = args.count or int(cfg.get("num_samples", 100))
    out_dir = Path(args.out or ROOT / "samples" / cfg["slug"])
    out_dir.mkdir(parents=True, exist_ok=True)

    voices_dir = Path(args.voices_dir)
    voice_paths = [voices_dir / f"{v}.onnx" for v in voices]
    missing = [p for p in voice_paths if not p.exists()]
    if missing:
        print("missing voice files:", *[str(p) for p in missing], sep="\n  ")
        return 1

    for i in range(count):
        text = random.choice(texts)
        voice = random.choice(voice_paths)
        length = round(random.uniform(0.85, 1.15), 3)
        noise = round(random.uniform(0.5, 0.8), 3)
        out = out_dir / f"{i}.wav"
        subprocess.run(
            [sys.executable, "-m", "piper", "-m", str(voice),
             "--length-scale", str(length), "--noise-scale", str(noise),
             "-f", str(out)],
            input=text.encode(), check=True,
        )
    print(f"generated {count} samples in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
