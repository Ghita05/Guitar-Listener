"""Turn audio into spectrograms, and GuitarSet annotations into tab labels."""
import json
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

SR = 22050
HOP = 512
FRAME_SEC = HOP / SR
N_BINS = 144
OPEN_STRINGS = np.array([40, 45, 50, 55, 59, 64])   # low E first
N_STRINGS = 6
TUNINGS = {                                         # semitones from standard, low E first
    "Standard": (0, 0, 0, 0, 0, 0),
    "Drop D": (-2, 0, 0, 0, 0, 0),
    "Half step down": (-1, -1, -1, -1, -1, -1),
    "DADGAD": (-2, 0, 0, 0, -2, -2),
    "Open G": (-2, -2, 0, 0, 0, -2),
    "Open D": (-2, 0, 0, -1, -2, -2),
    "High E to D": (0, 0, 0, 0, 0, -2),
}
N_CLASSES = 21          # 0 = silent, 1 = open string, 2 = fret 1, ...


def load_audio(path):
    path = Path(path)
    if path.suffix.lower() == ".wav":
        return librosa.load(path, sr=SR, mono=True)[0]
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
                        "-ar", str(SR), str(wav)], check=True)
        return librosa.load(wav, sr=SR, mono=True)[0]


def loudness_db(audio):
    """Mean level of the louder half of the recording."""
    power = librosa.feature.rms(y=audio)[0] ** 2
    return float(10 * np.log10(power[power >= np.median(power)].mean() + 1e-12))


def clean_audio(audio, level=-18):
    """Remove the rumble below the lowest string and bring every recording to the same level."""
    audio = sosfiltfilt(butter(4, 70, "highpass", fs=SR, output="sos"), audio)
    return (audio * 10 ** ((level - loudness_db(audio)) / 20)).astype(np.float32)


def has_guitar(audio, limit=0.5):
    """False for silence and noise. Flatness is near 1 when every pitch is equally loud."""
    if len(audio) < SR // 4 or np.abs(audio).max() < 1e-4:
        return False
    cqt = np.abs(librosa.cqt(audio, sr=SR, hop_length=HOP, n_bins=N_BINS, tuning=0.0,
                             bins_per_octave=24, fmin=librosa.note_to_hz("C2"))) + 1e-6
    loud = cqt[:, cqt.mean(0) >= np.median(cqt.mean(0))]
    return bool(np.median(np.exp(np.log(loud).mean(0)) / loud.mean(0)) < limit)


def compute_features(audio):
    cqt = np.abs(librosa.cqt(audio, sr=SR, hop_length=HOP, n_bins=N_BINS, tuning=None,
                             bins_per_octave=24, fmin=librosa.note_to_hz("C2")))
    db = librosa.amplitude_to_db(cqt, ref=np.max, top_db=80)
    return (db.T / 80 + 1).astype(np.float32)


def remove_capo(features, capo):
    """Shift the spectrogram down so a capo looks like the nut (2 bins per fret)."""
    shifted = np.zeros_like(features)
    shifted[:, : N_BINS - 2 * capo] = features[:, 2 * capo :]
    return shifted


def string_names(tuning):
    """Low string first; the thinnest is written in lower case, as in most tabs."""
    names = librosa.midi_to_note(OPEN_STRINGS + TUNINGS[tuning], octave=False, unicode=False, key="F:maj")
    return [*map(str, names[:-1]), names[-1].lower()]


def retune(chances, tuning):
    """The network learned standard tuning: on a string tuned 2 lower, fret 5 sounds like its fret 3."""
    retuned = chances.copy()
    for string, lower in enumerate(-np.array(TUNINGS[tuning])):
        if lower:
            retuned[:, string, 1 + lower :] = chances[:, string, 1:-lower]
            retuned[:, string, 1 : 1 + lower] = chances[:, string, 1:2]
    return retuned


def read_labels(jams_path, n_frames):
    """Read every note from a GuitarSet .jams file."""
    labels = np.zeros((n_frames, N_STRINGS), dtype=np.int64)
    plucks = np.zeros((n_frames, N_STRINGS), dtype=np.float32)
    times = np.arange(n_frames) * FRAME_SEC
    for ann in json.loads(Path(jams_path).read_text())["annotations"]:
        if ann["namespace"] != "note_midi":
            continue
        string = int(ann["annotation_metadata"]["data_source"])
        for note in ann["data"]:
            fret = int(round(note["value"] - OPEN_STRINGS[string]))
            if 0 <= fret <= N_CLASSES - 2:
                on = (times >= note["time"]) & (times < note["time"] + note["duration"])
                labels[on, string] = fret + 1
                first = int(round(note["time"] / FRAME_SEC))
                plucks[first : first + 2, string] = 1
    return labels, plucks


def augment(x, rng):
    bins = np.arange(N_BINS)
    tone = np.interp(bins, np.linspace(0, N_BINS - 1, 6), rng.uniform(-0.12, 0.12, 6))
    tilt = rng.uniform(-0.3, 0.3) * (bins / N_BINS - 0.5)
    noise = rng.uniform(0, 0.3) + rng.normal(0, 0.02, x.shape)
    y = np.maximum(x + tone + tilt, noise)
    return np.clip(y / y.max(), 0, 1).astype(np.float32)


def move_up_the_neck(x, y, rng, most=7):
    """Pretend the whole hand is a few frets higher (2 bins per fret)."""
    frets = int(rng.integers(0, min(most, N_CLASSES - 1 - y.max()) + 1))
    if frets == 0:
        return x, y
    moved = np.repeat(x.min(axis=1, keepdims=True), N_BINS, axis=1)
    moved[:, 2 * frets :] = x[:, : -2 * frets]
    return moved, np.where(y > 0, y + frets, 0)


def load_features(folder):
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
    players = sorted({c["player"] for c in clips})
    if test_player not in players or len(players) < 3:
        raise SystemExit(f"Need at least 3 players including {test_player}; found {players}.")
    val_player = players[(players.index(test_player) + 1) % len(players)]
    train = [c for c in clips if c["player"] not in (test_player, val_player)]
    val = [c for c in clips if c["player"] == val_player]
    test = [c for c in clips if c["player"] == test_player]
    return train, val, test
