"""Step 1: turn GuitarSet into features and labels (do this once)."""
import argparse
from pathlib import Path

import numpy as np

from tabs.data import compute_features, load_audio, read_labels

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--audio", default="data/audio_mono-mic")
parser.add_argument("--annotations", default="data/annotation")
parser.add_argument("--out", default="features")
args = parser.parse_args()

Path(args.out).mkdir(parents=True, exist_ok=True)
jams_files = sorted(Path(args.annotations).rglob("*.jams"))
if not jams_files:
    raise SystemExit(f"No .jams files in {args.annotations}")
wavs = sorted(Path(args.audio).rglob("*.wav"))

saved = 0
for jams in jams_files:
    match = [w for w in wavs if w.stem == jams.stem or w.stem.startswith(jams.stem + "_")]
    if not match:
        print("no audio for", jams.stem)
        continue
    x = compute_features(load_audio(match[0]))
    y, plucks = read_labels(jams, len(x))
    np.savez_compressed(Path(args.out) / f"{jams.stem}.npz", x=x, y=y, plucks=plucks)
    saved += 1
print(f"Saved {saved} clips to {args.out}/")
