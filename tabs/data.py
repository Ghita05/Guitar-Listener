"""Turn audio into spectrograms, and GuitarSet annotations into tab labels.

One "frame" is a slice of about 23 ms. For every frame we have:
  features: 144 numbers  (how loud each pitch is, from a Constant-Q Transform)
  labels:   6 numbers    (one per string, low E first)
            0 = string silent, 1 = open string, 2 = fret 1, ..., 20 = fret 19
"""
import json
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np

SR = 22050                       # audio samples per second
HOP = 512                        # samples between two frames
FRAME_SEC = HOP / SR             # about 0.023 s
N_BINS = 144                     # 6 octaves x 24 bins (2 bins per semitone)
OPEN_STRINGS = np.array([40, 45, 50, 55, 59, 64])  # MIDI notes of E A D G B e
N_STRINGS = 6
N_CLASSES = 21                   # silent + open + 19 frets


def load_audio(path):
    """Read any audio or video file as mono sound."""
    path = Path(path)
    if path.suffix.lower() == ".wav":
        return librosa.load(path, sr=SR, mono=True)[0]
    with tempfile.TemporaryDirectory() as tmp:     # videos go through ffmpeg
        wav = Path(tmp) / "audio.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
                        "-ar", str(SR), str(wav)], check=True)
        return librosa.load(wav, sr=SR, mono=True)[0]


def has_guitar(audio, limit=0.5):
    """False for silence and plain noise.

    The spectrogram is scaled to its loudest point, so without this check even silence
    looks loud to the network. Flatness is geometric mean / mean over the pitches:
    near 1 if all pitches are equally loud (noise), near 0 if a few stand out (notes).
    My clips are between 0.09 and 0.16, noise is above 0.7.
    """
    if len(audio) < SR // 4 or np.abs(audio).max() < 1e-3:
        return False
    cqt = np.abs(librosa.cqt(audio, sr=SR, hop_length=HOP, n_bins=N_BINS, tuning=0.0,
                             bins_per_octave=24, fmin=librosa.note_to_hz("C2"))) + 1e-6
    loud = cqt[:, cqt.mean(0) >= np.median(cqt.mean(0))]          # ignore the pauses
    return bool(np.median(np.exp(np.log(loud).mean(0)) / loud.mean(0)) < limit)


def compute_features(audio):
    """Spectrogram of shape (frames, 144), scaled to 0..1."""
    # tuning=None: librosa measures how far the guitar is from concert pitch and corrects it
    cqt = np.abs(librosa.cqt(audio, sr=SR, hop_length=HOP, n_bins=N_BINS, tuning=None,
                             bins_per_octave=24, fmin=librosa.note_to_hz("C2")))
    db = librosa.amplitude_to_db(cqt, ref=np.max, top_db=80)   # -80..0
    return (db.T / 80 + 1).astype(np.float32)


def remove_capo(features, capo):
    """Shift the spectrogram down so a capo looks like the nut (2 bins per fret).

    The predicted frets are then counted from the capo, as in normal tabs.
    """
    shifted = np.zeros_like(features)
    shifted[:, : N_BINS - 2 * capo] = features[:, 2 * capo :]
    return shifted


def read_labels(jams_path, n_frames):
    """Read every note from a GuitarSet .jams file.

    Returns two arrays of shape (frames, 6): the fret class, and whether the string
    is plucked in that frame (1) or only still ringing (0).
    """
    labels = np.zeros((n_frames, N_STRINGS), dtype=np.int64)
    plucks = np.zeros((n_frames, N_STRINGS), dtype=np.float32)
    times = np.arange(n_frames) * FRAME_SEC
    for ann in json.loads(Path(jams_path).read_text())["annotations"]:
        if ann["namespace"] != "note_midi":
            continue
        string = int(ann["annotation_metadata"]["data_source"])   # 0 = low E
        for note in ann["data"]:
            fret = int(round(note["value"] - OPEN_STRINGS[string]))
            if 0 <= fret <= N_CLASSES - 2:
                on = (times >= note["time"]) & (times < note["time"] + note["duration"])
                labels[on, string] = fret + 1
                first = int(round(note["time"] / FRAME_SEC))
                plucks[first : first + 2, string] = 1       # two frames: about 0.05 s
    return labels, plucks


def augment(x, rng):
    """Make a clean studio spectrogram sound like another guitar and microphone.

    1. random tone: raise or lower some pitch regions (up to about 20 dB)
    2. random background noise that hides the quietest parts
    The played notes don't change, so the labels stay the same.
    """
    bins = np.arange(N_BINS)
    tone = np.interp(bins, np.linspace(0, N_BINS - 1, 6), rng.uniform(-0.12, 0.12, 6))
    tilt = rng.uniform(-0.3, 0.3) * (bins / N_BINS - 0.5)
    noise = rng.uniform(0, 0.3) + rng.normal(0, 0.02, x.shape)
    y = np.maximum(x + tone + tilt, noise)
    return np.clip(y / y.max(), 0, 1).astype(np.float32)


def move_up_the_neck(x, y, rng, most=7):
    """Pretend the whole hand is a few frets higher (2 bins per fret).

    GuitarSet is mostly played on the low frets, so the high ones need more examples.
    An open string becomes a barre: fret 0 moved up by 3 is fret 3.
    """
    frets = int(rng.integers(0, min(most, N_CLASSES - 1 - y.max()) + 1))
    if frets == 0:
        return x, y
    moved = np.repeat(x.min(axis=1, keepdims=True), N_BINS, axis=1)
    moved[:, 2 * frets :] = x[:, : -2 * frets]
    return moved, np.where(y > 0, y + frets, 0)


def load_features(folder):
    """Load everything prepare.py saved. The first two characters are the player."""
    clips = []
    for path in sorted(Path(folder).glob("*.npz")):
        with np.load(path) as f:
            if "plucks" not in f:
                raise SystemExit("These features are from an older version. Run prepare.py again.")
            clips.append({"name": path.stem, "player": int(path.stem[:2]),
                          "x": f["x"], "y": f["y"], "plucks": f["plucks"]})
    if not clips:
        raise SystemExit(f"No features in '{folder}'. Run prepare.py first.")
    return clips


def split_by_player(clips, test_player):
    """Test on one guitarist, validate on the next one, train on the rest."""
    players = sorted({c["player"] for c in clips})
    if test_player not in players or len(players) < 3:
        raise SystemExit(f"Need at least 3 players including {test_player}; found {players}.")
    val_player = players[(players.index(test_player) + 1) % len(players)]
    train = [c for c in clips if c["player"] not in (test_player, val_player)]
    val = [c for c in clips if c["player"] == val_player]
    test = [c for c in clips if c["player"] == test_player]
    return train, val, test
