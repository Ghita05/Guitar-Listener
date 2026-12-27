"""Step 4: write the tab of any audio or video file."""
import argparse

import torch

from tabs.data import FRAME_SEC, compute_features, load_audio
from tabs.models import TabNet, predict_clip


def frames_to_notes(pred, min_frames=3):
    """Join equal neighbouring frames into notes: (start, end, string, fret)."""
    notes = []
    for s in range(6):
        start = 0
        for t in range(1, len(pred) + 1):
            if t == len(pred) or pred[t, s] != pred[start, s]:
                if pred[start, s] > 0 and t - start >= min_frames:
                    notes.append((start * FRAME_SEC, t * FRAME_SEC, s, int(pred[start, s]) - 1))
                start = t
    return sorted(notes)


def notes_to_tab(notes, together=0.07, per_line=20):
    """Text tab. Notes that start within 70 ms share a column."""
    columns = []
    for start, _, s, fret in notes:
        if not columns or start - columns[-1][0] > together or s in columns[-1][1]:
            columns.append((start, {}))
        columns[-1][1][s] = fret
    lines = []
    for i in range(0, len(columns), per_line):
        group = columns[i : i + per_line]
        lines.append(f"[{group[0][0]:.1f} s]")
        for s in reversed(range(6)):                 # high e on top, like a real tab
            lines.append("EADGBe"[s] + "|" + "".join(str(c.get(s, "")).ljust(3, "-") for _, c in group) + "|")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--model", required=True, help="a .pt file from runs/")
    args = parser.parse_args()
    saved = torch.load(args.model, map_location="cpu", weights_only=True)
    model = TabNet(saved["context"])
    model.load_state_dict(saved["weights"])
    pred = predict_clip(model, compute_features(load_audio(args.file)), saved["window"])
    print(notes_to_tab(frames_to_notes(pred)) or "No notes found.")
