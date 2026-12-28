"""Line up a written tab with a recording.

A tab says WHICH notes come in which order, but not WHEN they were played. Here we
  1. read the notes from the text,
  2. find every pluck in the recording,
  3. choose, in order, the pluck that fits each note best (dynamic programming),
  4. drop the notes that can't be heard at that moment.
No neural network is used, so the result can be used to score the networks fairly.
"""
import re

import librosa
import numpy as np

from tabs.data import OPEN_STRINGS, SR

STEP = 128 / SR                    # one step is about 6 ms
SKIP = 0.3                         # price of leaving out a note in the middle
UNHEARD = 0.7                      # a note must be clearer than this to earn points
BRIGHT = 19                        # dB; how bright the attack of a strum is (plucking one string stays below)
MIN_GAP = 0.15                     # seconds between two plucks

LINE = re.compile(r"^\s*(?:([A-Ga-g][#b]?)\s*)?[|:](.*-.*)$")


def read_tab(text):
    """Tab text -> list of moments; each moment is a list of (string, fret)."""
    moments, block = [], []
    for raw in text.splitlines() + [""]:
        line = LINE.match(raw)
        if line:
            block.append((line[1] or "", line[2]))
        if len(block) == 6:
            names = "".join(name for name, _ in block)
            if names and names.upper() != "EBGDAE":
                raise ValueError(f"This tab is tuned {names[::-1]}. Only standard tuning (EADGBe) works.")
            found = []
            for row, (_, body) in enumerate(block):
                for n in re.finditer(r"\d+", body):
                    digits = [(n.start(), n[0])]
                    if len(n[0]) > 2 or n[0][0] == "0" or int(n[0]) > 19:      # "00" is two plucks
                        digits = [(n.start() + i, d) for i, d in enumerate(n[0])]
                    found += [(column, column + len(d), 5 - row, int(d)) for column, d in digits]
            last_end = -1
            for start, end, string, fret in sorted(found):
                if start >= last_end:
                    moments.append([])
                    last_end = end
                moments[-1].append((string, fret))
            block = []
        elif not line:
            block = []
    if not moments:
        raise ValueError("No tab found. Paste the six lines that start with e| B| G| D| A| E|.")
    return moments


def loudness(audio):
    """How loud every pitch is over time, in dB (3 bins per semitone, starting at C2)."""
    tuning = librosa.estimate_tuning(y=audio, sr=SR, bins_per_octave=36)
    # short windows: less exact pitch than the network's input, but exact timing
    return librosa.amplitude_to_db(np.abs(librosa.cqt(
        audio, sr=SR, hop_length=128, fmin=librosa.midi_to_hz(36), n_bins=36 * 5 + 24,
        bins_per_octave=36, tuning=tuning, filter_scale=0.6)), ref=np.max, top_db=80)


def one_pitch(loud, midi):
    b = 3 * (midi - 36)
    return loud[max(0, b - 1) : b + 2].max(0) if b < len(loud) else np.full(loud.shape[1], -80.0)


def find_plucks(audio):
    """Returns (moments of the plucks in steps, their strength, their brightness in dB).

    Brightness is the short burst of treble when a finger or pick brushes the strings.
    It shows a strum even when the chord was already ringing, so no pitch gets louder.
    """
    strength = librosa.onset.onset_strength(y=audio, sr=SR, hop_length=128)
    plucks = librosa.onset.onset_detect(onset_envelope=strength, sr=SR, hop_length=128, delta=0.03, wait=10)
    sound = np.abs(librosa.stft(audio, n_fft=1024, hop_length=128))
    treble = sound[int(1500 * 1024 / SR) : int(6000 * 1024 / SR)].mean(0)
    treble = librosa.amplitude_to_db(treble, ref=max(sound.max(), 1e-9))
    bright = np.array([treble[k : k + 8].max() - np.median(treble[max(0, k - 20) : max(1, k - 3)]) for k in plucks])
    return plucks, strength[plucks], bright


def ring_until(start, band):
    """A note ends when its pitch has faded by 20 dB, or is too soft to hear."""
    k = int(round(start / STEP))
    smooth = np.convolve(np.pad(band[k:], (0, 15), "edge"), np.ones(16) / 16, "valid")      # 0.1 s average
    peak = smooth[: int(0.25 / STEP)].argmax()
    faded = np.flatnonzero(smooth[peak:] < max(smooth[peak] - 20, -50))
    length = (peak + faded[0]) * STEP if len(faded) else (len(band) - 1 - k) * STEP
    return start + max(0.15, float(length))


def match(text, audio, capo=0):
    """Returns (notes, dropped). Notes are (start, end, string, fret)."""
    moments = read_tab(text)
    loud = loudness(audio)
    plucks, strength, bright = find_plucks(audio)
    if len(plucks) == 0:
        raise ValueError("No plucked notes could be heard in this clip.")

    def pitch_loudness(string, fret):
        return one_pitch(loud, OPEN_STRINGS[string] + capo + fret)

    def hear(string, fret, k):
        """(loudness just after the pluck, how much louder than just before) in dB"""
        band = pitch_loudness(string, fret)
        after = band[k + int(0.04 / STEP) : k + int(0.16 / STEP)]
        before = band[max(0, k - int(0.10 / STEP)) : max(1, k - int(0.01 / STEP))]
        return (after.mean(), after.mean() - before.mean()) if len(after) else (-80.0, 0.0)

    heard = [[[hear(s, f, k) for k in plucks] for s, f in m] for m in moments]
    punch = 0.3 * np.minimum(strength / np.percentile(strength, 90), 1.2)
    # clear notes earn points, notes that can't be heard cost points
    fit = np.array([np.sum([[np.clip(rise, -5, 15) / 15 + 0.7 * np.clip((level + 45) / 30, -1, 1) - UNHEARD
                             for level, rise in note] for note in m], axis=0) for m in heard])
    # strumming a chord that is still ringing: its notes are audible and the attack is bright
    again = np.array([(len(m) >= 4) & (bright > BRIGHT) & (np.mean([[level > -42 for level, _ in note] for note in m], axis=0) >= 0.6)
                      for m in heard])
    fit = np.where(again, np.maximum(fit, 0.5 + (bright - BRIGHT) / 20), fit)
    gain = fit + punch

    # total[i, j]: best score if moment i is played by pluck j
    total, came_from = np.zeros_like(gain), {}
    best, best_i = np.full(len(plucks), -np.inf), np.zeros(len(plucks), int)
    for i in range(len(moments)):
        for j in range(len(plucks)):
            allowed = np.flatnonzero(plucks[j] - plucks[:j] >= MIN_GAP / STEP)
            total[i, j] = gain[i, j]                       # start here: earlier moments aren't in the clip
            if len(allowed):
                p = allowed[best[allowed].argmax()]
                if best[p] > 0:
                    total[i, j] += best[p]
                    came_from[i, j] = (best_i[p], p)
        better = total[i] >= best - SKIP
        best_i = np.where(better, i, best_i)
        best = np.where(better, total[i], best - SKIP)

    place = tuple(int(v) for v in np.unravel_index(total.argmax(), total.shape))
    chain = []
    while place:
        chain.append(place)
        place = came_from.get((int(place[0]), int(place[1])))
    notes, dropped = [], 0
    for i, j in reversed(chain):
        sound = [note[j] for note in heard[i]]
        # a clear note is loud and jumps up a little, or is soft and jumps up a lot
        clear = [rise > 3 and level > -32 or rise > 8 and level > -45 for level, rise in sound]
        strum = again[i, j] or len(clear) >= 4 and sum(clear) >= len(clear) / 2
        for (string, fret), (level, _), ok in zip(moments[i], sound, clear):
            # in a strum the hand hits every string, also those that were still ringing
            if ok or strum and level > -42:
                notes.append([float(plucks[j] * STEP), 0.0, string, fret])
            else:
                dropped += 1
    for n in notes:
        later = [m[0] for m in notes if m[2] == n[2] and m[0] > n[0]]      # the string is played again
        together = [ring_until(m[0], pitch_loudness(m[2], m[3])) for m in notes if m[0] == n[0]]
        own = ring_until(n[0], pitch_loudness(n[2], n[3]))
        if len(together) >= 4:                             # the strings of a strum fade together
            own = max(own, float(np.median(together)))
        n[1] = min([own] + [t - 0.02 for t in later])
    return [tuple(n) for n in notes], dropped


def hold_notes(notes, audio, capo=0, sure=()):
    """Give the network's notes their real length.

    The network decides again every 23 ms, so one long note can come out in pieces.
    Pieces are joined when the pitch doesn't get louder in between (no new pluck),
    and a note lasts until its pitch has faded or its string is used again.
    `sure` holds (start, string) of notes the network heard being plucked: never joined.
    """
    loud, held = loudness(audio), []
    for start, end, string, fret in sorted(notes):
        band = one_pitch(loud, OPEN_STRINGS[string] + capo + fret)
        same = [n for n in held if n[2] == string]
        if same and same[-1][3] == fret and (start, string) not in sure and start < ring_until(same[-1][0], band):
            k = int(start / STEP)
            before, after = band[max(0, k - 20) : max(1, k - 2)], band[k : k + 25]
            if len(after) and after.mean() - before.mean() < 3:
                same[-1][1] = max(same[-1][1], end)
                continue
        held.append([start, end, string, fret])
    for n in held:
        later = [m[0] for m in held if m[2] == n[2] and m[0] > n[0]]
        n[1] = min([max(n[1], ring_until(n[0], one_pitch(loud, OPEN_STRINGS[n[2]] + capo + n[3])))]
                   + [max(n[0] + 0.03, t - 0.02) for t in later])
    return [tuple(n) for n in held]
