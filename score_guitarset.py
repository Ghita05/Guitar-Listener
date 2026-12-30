"""How many notes START at the right time, on the right string and fret? (GuitarSet)

The frame scores in train.py don't notice a missing re-pluck. This score does.
Each model is tested on the guitarist it never heard (the number in its file name).
    python score_guitarset.py --model models/*.pt runs/*.pt
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from predict import frames_to_notes, load_models, split_at_plucks
from tabs.data import load_features
from tabs.models import predict_all

TOLERANCE = 0.05


def note_counts(predicted, real):
    free, hits = defaultdict(list), 0
    for start, _, string, fret in predicted:
        free[string, fret].append(start)
    for start, _, string, fret in real:
        near = [t for t in free[string, fret] if abs(t - start) <= TOLERANCE]
        if near:
            free[string, fret].remove(min(near, key=lambda t: abs(t - start)))
            hits += 1
    return np.array([hits, len(predicted), len(real)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, nargs="+")
    parser.add_argument("--features", default="features")
    parser.add_argument("--no-doubles", action="store_true", help="never write one pitch on two strings at once")
    args = parser.parse_args()
    clips, table = load_features(args.features), defaultdict(list)
    for file in map(Path, args.model):
        name, player = re.fullmatch(r"(.+)_p(\d)", file.stem).groups()
        models, total = load_models([file]), np.zeros(3)
        for clip in (c for c in clips if c["player"] == int(player)):
            frets, plucks = predict_all(models, clip["x"], no_doubles=args.no_doubles)
            notes = frames_to_notes(frets)
            if plucks is not None:
                notes, _ = split_at_plucks(notes, plucks)
            real, _ = split_at_plucks(frames_to_notes(clip["y"], min_frames=1), clip["plucks"])
            total += note_counts(notes, real)
        table[name].append(2 * total[0] / max(1, total[1] + total[2]))
    print(f"{'model':32s} players  note starts (F1)")
    for name, scores in table.items():
        print(f"{name:32s} {len(scores):7d}  {np.mean(scores):.3f} +- {np.std(scores):.3f}")
