"""Step 4: write the tab of any audio or video file."""
import argparse

import torch

from match_tab import hold_notes
from tabs.data import FRAME_SEC, compute_features, load_audio, remove_capo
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


def load_models(files):
    models = []
    for file in files:
        saved = torch.load(file, map_location="cpu", weights_only=True)
        model = TabNet(saved["context"])
        model.load_state_dict(saved["weights"])
        models.append(model)
    return models


def transcribe(path, models, capo=0):
    """Audio or video file -> one fret class per frame and string."""
    return predict_clip(models, remove_capo(compute_features(load_audio(path)), capo))


def write_notes(path, models, capo=0):
    """Audio or video file -> list of notes (start, end, string, fret) with their real length."""
    return hold_notes(frames_to_notes(transcribe(path, models, capo)), load_audio(path), capo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--model", required=True, nargs="+", help=".pt files from runs/; several are averaged")
    parser.add_argument("--capo", type=int, default=0, help="capo fret; the tab is written relative to it")
    args = parser.parse_args()
    if not 0 <= args.capo <= 12:
        parser.error("--capo must be between 0 and 12")
    print(notes_to_tab(write_notes(args.file, load_models(args.model), args.capo)) or "No notes found.")
