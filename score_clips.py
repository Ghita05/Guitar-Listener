"""Step 6: score models on my own playing, using the tabs I corrected in the app.

    python score_clips.py --model models/*.pt
    python score_clips.py --model models/augmented/*.pt

A predicted note counts as right if it starts within 0.15 s of a real one.
"""
import argparse
import json
from pathlib import Path

from predict import load_models, write_notes
from tabs.data import OPEN_STRINGS

TOLERANCE = 0.15


def matches(predicted, real, key):
    """Pair each real note with the closest unused prediction that has the same key."""
    free, hits = list(predicted), 0
    for note in sorted(real):
        near = [p for p in free if key(p) == key(note) and abs(p[0] - note[0]) <= TOLERANCE]
        if near:
            free.remove(min(near, key=lambda p: abs(p[0] - note[0])))
            hits += 1
    return hits


def score(predicted, real):
    """Notes are (start, end, string, fret). Returns the two F1 scores."""
    total = len(predicted) + len(real)
    pitch = lambda n: OPEN_STRINGS[n[2]] + n[3]
    place = lambda n: (n[2], n[3])
    return {name: 2 * matches(predicted, real, key) / total if total else 0.0
            for name, key in (("note_f1", pitch), ("tab_f1", place))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, nargs="+")
    parser.add_argument("--labels", default="labels")
    parser.add_argument("--clips", default="demo_clips")
    args = parser.parse_args()
    files = sorted(Path(args.labels).glob("*.json"))
    if not files:
        raise SystemExit("No corrected tabs yet. Open the app, correct a clip and save it.")
    models, all_scores = load_models(args.model), []
    print(f"{'clip':24s} notes  note_f1  tab_f1")
    for file in files:
        label = json.loads(file.read_text())
        start = label.get("checked_from", 0)          # only score the part that the correct tab covers
        real = [(n["start"], n["end"], n["string"], n["fret"]) for n in label["notes"]
                if start <= n["start"] < label["checked_until"]]
        predicted = [n for n in write_notes(Path(args.clips) / f"{file.stem}.mp4", models, label["capo"])
                     if start <= n[0] < label["checked_until"]]
        s = score(predicted, real)
        all_scores.append(s)
        print(f"{file.stem:24s} {len(real):5d}  {s['note_f1']:7.3f}  {s['tab_f1']:6.3f}")
    mean = {k: sum(s[k] for s in all_scores) / len(all_scores) for k in all_scores[0]}
    print(f"{'mean':24s}        {mean['note_f1']:7.3f}  {mean['tab_f1']:6.3f}")
