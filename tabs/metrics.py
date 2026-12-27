"""How good is a predicted tab? Everything is counted frame by frame."""
import numpy as np

from .data import OPEN_STRINGS


def _f1(hits, predicted, actual):
    return 2 * hits / (predicted + actual) if predicted + actual else 0.0


def count(pred, true):
    """Raw counts for one clip, so clips can be summed before computing scores."""
    tab_hits = ((pred == true) & (true > 0)).sum()
    note_hits = n_pred_notes = n_true_notes = jumps = stays = 0
    previous = {}
    for p, t in zip(pred, true):
        # pitch -> string (if one pitch is on two strings, the higher string is kept)
        p_notes = {OPEN_STRINGS[s] + p[s] - 1: s for s in range(6) if p[s]}
        t_notes = {OPEN_STRINGS[s] + t[s] - 1 for s in range(6) if t[s]}
        note_hits += len(p_notes.keys() & t_notes)
        n_pred_notes += len(p_notes)
        n_true_notes += len(t_notes)
        for pitch in p_notes.keys() & previous.keys():
            stays += 1
            jumps += p_notes[pitch] != previous[pitch]
        previous = p_notes
    return np.array([tab_hits, (pred > 0).sum(), (true > 0).sum(),
                     note_hits, n_pred_notes, n_true_notes, jumps, stays])


def summarise(counts):
    c = np.sum(counts, axis=0)
    return {
        "note_f1": round(float(_f1(*c[3:6])), 4),      # right note, any string
        "tab_f1": round(float(_f1(*c[0:3])), 4),       # right note AND right string/fret
        # how often a ringing note hops to another string between two frames
        "string_jumps": round(float(c[6] / c[7]), 4) if c[7] else 0.0,
    }


def evaluate(predict, clips):
    return summarise([count(predict(c["x"]), c["y"]) for c in clips])
