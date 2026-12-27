"""Small synthetic dataset in GuitarSet's format, to test the code without the download.

Scores on it say nothing about real guitars.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import lfilter

SR = 22050
OPEN = [40, 45, 50, 55, 59, 64]


def pluck(midi, seconds, brightness, rng):
    """Karplus-Strong: a burst of noise in a loop that decays like a string."""
    period = int(round(SR / (440 * 2 ** ((midi - 69) / 12))))
    n = int(seconds * SR)
    burst = np.zeros(n)
    burst[:period] = rng.uniform(-1, 1, min(period, n))
    loop = np.zeros(period + 2)
    loop[0], loop[period], loop[period + 1] = 1, -0.996 * brightness, -0.996 * (1 - brightness)
    return lfilter([1], loop, burst) * np.minimum(1, np.linspace(20, 0, n))


def make(root, players=6, clips=3, seconds=12, seed=0):
    root, rng = Path(root), np.random.default_rng(seed)
    for folder in ("annotation", "audio_mono-mic"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    for p in range(players):
        for c in range(clips):
            audio, notes, t = np.zeros(int(seconds * SR)), [[] for _ in range(6)], 0.2
            while t < seconds - 1:
                length, position = rng.uniform(0.3, 0.8), rng.integers(0, 8)
                for s in rng.choice(6, rng.integers(1, 4), replace=False):
                    fret = int(rng.choice([0, position + rng.integers(1, 4)]))
                    wave = pluck(OPEN[s] + fret, length, 0.5 + 0.06 * s, rng)
                    a = int(t * SR)
                    audio[a : a + len(wave)] += wave
                    notes[s].append({"time": t, "duration": length,
                                     "value": float(OPEN[s] + fret), "confidence": None})
                t += length + 0.03
            name = f"{p:02d}_Fake{c + 1}-100-C_comp"
            wavfile.write(root / "audio_mono-mic" / f"{name}_mic.wav", SR,
                          (audio / np.abs(audio).max() * 30000).astype(np.int16))
            (root / "annotation" / f"{name}.jams").write_text(json.dumps({"annotations": [
                {"namespace": "note_midi", "annotation_metadata": {"data_source": str(s)}, "data": notes[s]}
                for s in range(6)]}))


if __name__ == "__main__":
    make(sys.argv[1])
