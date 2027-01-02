"""Score models on the clips in demo_clips/, using the correct tabs in labels/."""
import argparse
import json
from pathlib import Path

from predict import load_models, write_notes
from tabs.data import OPEN_STRINGS

TOLERANCE = 0.15


def matches(predicted, real, key):
    free, hits = list(predicted), 0
    for note in sorted(real):
        near = [p for p in free if key(p) == key(note) and abs(p[0] - note[0]) <= TOLERANCE]
        if near:
            free.remove(min(near, key=lambda p: abs(p[0] - note[0])))
            hits += 1
    return hits


def score(predicted, real):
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
    parser.add_argument("--alone", action="store_true", help="our network only, without the pretrained one")
    parser.add_argument("--hand", action="store_true", help="tell the app where the hand sits")
    args = parser.parse_args()
    files = sorted(Path(args.labels).glob("*.json"))
    if not files:
        raise SystemExit("No correct tabs in labels/. Make one with match_tab.py.")
    models, all_scores = load_models(args.model), []
    print(f"{'clip':24s} notes  note_f1  tab_f1")
    for file in files:
        label = json.loads(file.read_text())
        start = label.get("checked_from", 0)
        real = [(n["start"], n["end"], n["string"], n["fret"]) for n in label["notes"]
                if start <= n["start"] < label["checked_until"]]
        predicted = [n for n in write_notes(Path(args.clips) / f"{file.stem}.mp4", models, label["capo"], label.get("tuning", "Standard"),
                                                   label.get("hand") if args.hand else None, not args.alone)
                     if start <= n[0] < label["checked_until"]]
        s = score(predicted, real)
        all_scores.append(s)
        print(f"{file.stem:24s} {len(real):5d}  {s['note_f1']:7.3f}  {s['tab_f1']:6.3f}")
    mean = {k: sum(s[k] for s in all_scores) / len(all_scores) for k in all_scores[0]}
    print(f"{'mean':24s}        {mean['note_f1']:7.3f}  {mean['tab_f1']:6.3f}")
