"""Find the guitar videos in a folder and copy them somewhere else.

Everything runs on your computer. The originals are never moved or changed.
A pretrained audio Transformer (AST, trained on AudioSet) scores how much each
video sounds like a guitar. It is downloaded once, on the first run.

    python find_guitar_clips.py ~/Downloads/instagram/media/stories
"""
import argparse
import csv
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification

SR = 16000            # what the model expects
WINDOW = 10 * SR      # it listens to 10 seconds at a time
VIDEO = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("folder", type=Path)
parser.add_argument("--out", type=Path, default=Path("guitar_clips"))
parser.add_argument("--sure", type=float, default=0.30, help="score to be copied to yes/")
parser.add_argument("--maybe", type=float, default=0.08, help="score to be copied to maybe/")
parser.add_argument("--model", default="MIT/ast-finetuned-audioset-10-10-0.4593")
args = parser.parse_args()

out = args.out.resolve()
videos = sorted(p for p in args.folder.expanduser().rglob("*")
                if p.suffix.lower() in VIDEO and out not in p.resolve().parents)
if not videos:
    raise SystemExit(f"No videos found in {args.folder}")

print("Loading the model...")
extractor = ASTFeatureExtractor.from_pretrained(args.model)
model = ASTForAudioClassification.from_pretrained(args.model).eval()
names = {i: n.lower() for i, n in model.config.id2label.items()}
guitar = [i for i, n in names.items() if "guitar" in n or n == "strum"]
voice = [i for i, n in names.items() if n in ("singing", "speech")]
drums = [i for i, n in names.items() if n in ("drum", "drum kit")]


def read_audio(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
                          "-ar", str(SR), "-f", "f32le", "-"], capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


@torch.no_grad()
def score(audio):
    pieces = [audio[a : a + WINDOW] for a in range(0, len(audio), WINDOW)]
    pieces = [p for p in pieces if len(p) >= SR][:6]        # at most 1 minute
    if not pieces or np.abs(audio).max() < 0.005:
        return None
    probs = torch.stack([
        model(**extractor(p, sampling_rate=SR, return_tensors="pt")).logits[0].sigmoid()
        for p in pieces])
    return [probs[:, group].max().item() for group in (guitar, voice, drums)]


for sub in ("yes", "maybe"):
    (out / sub).mkdir(parents=True, exist_ok=True)
rows, copied = [], {"yes": 0, "maybe": 0}
for n, path in enumerate(videos, 1):
    result = score(read_audio(path))
    if result is None:
        rows.append(["", "", "", "no sound", path])
        continue
    g, v, d = result
    where = "yes" if g >= args.sure else "maybe" if g >= args.maybe else "no"
    if where != "no":
        # the parent folder is part of the name, so equal file names don't overwrite each other
        shutil.copy2(path, out / where / f"{path.parent.name}_{path.name}")
        copied[where] += 1
    rows.append([f"{g:.3f}", f"{v:.3f}", f"{d:.3f}", where, path])
    print(f"[{n}/{len(videos)}] {where:5s} guitar {g:.2f}  voice {v:.2f}  {path.name}")

rows.sort(key=lambda r: r[0], reverse=True)
with open(out / "report.csv", "w", newline="") as f:
    csv.writer(f).writerows([["guitar", "voice", "drums", "folder", "file"], *rows])
print(f"\nDone: {copied['yes']} in {out}/yes, {copied['maybe']} in {out}/maybe, out of {len(videos)} videos.")
