"""Step 4: write the tab of any audio or video file."""
import argparse

import torch

from match_tab import hold_notes
from tabs.data import FRAME_SEC, compute_features, has_guitar, load_audio, remove_capo
from tabs.models import TabNet, predict_all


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
        model = TabNet(saved["context"], plucks=saved.get("plucks", False))
        model.load_state_dict(saved["weights"])
        models.append(model)
    return models


def split_at_plucks(notes, plucks, threshold=0.5):
    """A string that is plucked again while it rings becomes a new note.

    Returns (notes, sure): `sure` holds the (start, string) of notes that begin with a pluck.
    """
    result, sure = [], set()
    for start, end, string, fret in notes:
        a, b = round(start / FRAME_SEC), round(end / FRAME_SEC)
        p = plucks[:, string]
        peaks = [t for t in range(max(0, a - 2), b) if p[t] >= threshold and p[t] == p[max(0, t - 3) : t + 4].max()]
        cuts = [a] + [t for t in peaks if t > a + 4 and b - t >= 3]
        cuts = [t for i, t in enumerate(cuts) if i == 0 or t - cuts[i - 1] >= 4]
        for i, t in enumerate(cuts):
            stop = cuts[i + 1] if i + 1 < len(cuts) else b
            result.append((t * FRAME_SEC, stop * FRAME_SEC, string, fret))
            if i or any(q <= a + 3 for q in peaks):
                sure.add((t * FRAME_SEC, string))
    return sorted(result), sure


def write_notes(path, models, capo=0):
    """Audio or video file -> list of notes (start, end, string, fret) with their real length."""
    audio = load_audio(path)
    if not has_guitar(audio):
        return []
    frets, plucks = predict_all(models, remove_capo(compute_features(audio), capo))
    notes, sure = frames_to_notes(frets), set()
    if plucks is not None:
        notes, sure = split_at_plucks(notes, plucks)
    return hold_notes(notes, audio, capo, sure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--model", required=True, nargs="+", help=".pt files from runs/; several are averaged")
    parser.add_argument("--capo", type=int, default=0, help="capo fret; the tab is written relative to it")
    args = parser.parse_args()
    if not 0 <= args.capo <= 12:
        parser.error("--capo must be between 0 and 12")
    print(notes_to_tab(write_notes(args.file, load_models(args.model), args.capo)) or "No notes found.")
