"""Hear the notes with a pretrained network, then choose where they are on the neck."""
from pathlib import Path

import librosa
import numpy as np
import onnxruntime

from match_tab import STEP, loudness, one_pitch
from tabs.data import FRAME_SEC, N_CLASSES, N_STRINGS, OPEN_STRINGS, SR

BASIC_PITCH = Path(__file__).parent / "models" / "basic_pitch" / "nmp.onnx"
HOP = 256
WINDOW = 43844
KEEP, EDGE = 141, 15          # frames used from each window, frames dropped at its start
LOWEST = 21                   # MIDI note of the first output
ONSET, STILL_ON, SHORTEST, GAP = 0.5, 0.3, 11, 11

session = onnxruntime.InferenceSession(str(BASIC_PITCH), providers=["CPUExecutionProvider"])


def run_basic_pitch(audio):
    padded = np.concatenate([np.zeros(EDGE * HOP), audio, np.zeros(WINDOW)]).astype(np.float32)
    frames, onsets = [], []
    for start in range(0, len(audio), KEEP * HOP):
        window = padded[start : start + WINDOW][None, :, None]
        frame, onset = session.run(["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
                                   {session.get_inputs()[0].name: window})
        frames.append(frame[0, EDGE : EDGE + KEEP])
        onsets.append(onset[0, EDGE : EDGE + KEEP])
    n = len(audio) // HOP + 1
    return np.concatenate(frames)[:n], np.concatenate(onsets)[:n]


def hear_notes(audio, strings=OPEN_STRINGS):
    """Returns (start, end, MIDI note, loudness 0..1)."""
    tuning = librosa.estimate_tuning(y=audio, sr=SR)
    speed = 2 ** (-tuning / 12)                     # play it a little faster or slower to reach concert pitch
    tuned = np.interp(np.arange(0, len(audio) - 1, speed), np.arange(len(audio)), audio)
    notes = [(a * speed, b * speed, midi, v) for a, b, midi, v in find_notes(tuned, strings)]
    notes = join_repeats(notes, loudness(audio))
    return [n for n in notes if n[2] >= 52 or on_a_fret(audio, n[0], n[2] + tuning)]


def join_repeats(notes, loud):
    """Plucking one string can look like a new pluck on a string that is still ringing."""
    joined, last = [], {}
    for start, end, midi, volume in notes:
        band, k, ringing = one_pitch(loud, midi), int(start / STEP), last.get(midi)
        if ringing is not None and start - ringing[1] < 0.15:
            before, after = band[max(0, k - 16) : max(1, k - 4)], band[k + 4 : k + 28]
            if len(after) == 0 or after.mean() - before.mean() < 1:
                ringing[1] = max(ringing[1], end)
                continue
        last[midi] = [start, end, midi, volume]
        joined.append(last[midi])
    return [tuple(n) for n in joined]


def on_a_fret(audio, start, midi):
    """False for the thump of the guitar's body: a wide hump that isn't in tune with any fret."""
    sound = audio[int((start + 0.05) * SR) : int((start + 0.55) * SR)]
    if len(sound) < 2000:
        return False
    size = 1 << 17
    level = 20 * np.log10(np.abs(np.fft.rfft(sound * np.hanning(len(sound)), size)) + 1e-9)
    pitch = librosa.midi_to_hz(midi) * size / SR
    near = slice(int(pitch * 2 ** -0.1), int(pitch * 2 ** 0.1))
    top = near.start + level[near].argmax()
    quiet = np.flatnonzero(level < level[top] - 12)
    width = (quiet[quiet > top][0] - quiet[quiet < top][-1]) * SR / size
    return bool(abs(12 * np.log2(top / pitch)) <= 0.3 and width <= 12)


def find_notes(audio, strings=OPEN_STRINGS):
    frames, onsets = run_basic_pitch(audio)
    low, high = min(strings) - LOWEST, OPEN_STRINGS[-1] + N_CLASSES - 1 - LOWEST
    for x in (frames, onsets):
        x[:, :low] = x[:, high:] = 0
    # a sudden rise in loudness also counts as a pluck
    rise = np.minimum(np.diff(frames, axis=0, prepend=frames[:1]),
                      frames - np.concatenate([frames[:1], frames[:1], frames[:-2]]))
    rise[:2] = 0
    onsets = np.maximum(onsets, np.maximum(rise, 0) * onsets.max() / max(rise.max(), 1e-9))

    # ">=" on one side: two equal neighbours are still one peak
    before, after = np.roll(onsets, 1, axis=0), np.roll(onsets, -1, axis=0)
    before[0] = after[-1] = np.inf
    times, pitches = np.nonzero((onsets >= ONSET) & (onsets > before) & (onsets >= after))
    left, notes = frames.copy(), []
    for t, p in sorted(zip(times, pitches), reverse=True):
        end, quiet = t + 1, 0
        while end < len(left) and quiet < GAP:
            quiet = quiet + 1 if left[end, p] < STILL_ON else 0
            end += 1
        end -= quiet
        if end - t > SHORTEST:
            left[t:end, max(0, p - 1) : p + 2] = 0
            notes.append((t * HOP / SR, end * HOP / SR, int(p) + LOWEST, float(frames[t:end, p].mean())))
    return sorted(notes)


def choose_strings(notes, chances, strings=OPEN_STRINGS, hand=None):
    """Give each note a string and fret; `chances` (frames, 6, 21) comes from our network.

    Searches for the best path through the whole recording: likely strings, reachable chords
    and a hand that moves little. If we know the fret the hand sits at, that counts more than the network,
    which is often wrong about the string on recordings that don't sound like GuitarSet.
    """
    def off_hand(fret):
        if hand is None:
            return 0
        if fret == 0:
            return hand > 4
        return max(0, hand - fret, fret - hand - 3)

    trust = 1 if hand is None else 0.25
    chords = []
    for note in notes:
        if chords and note[0] - chords[-1][0][0] <= 0.05:
            chords[-1].append(note)
        else:
            chords.append([note])

    paths = {None: (0.0, ())}                       # hand position -> (score, choices)
    for chord in chords:
        grips = [((), 0.0)]
        for start, end, midi, _ in sorted(chord, key=lambda n: -n[3]):
            a = min(int(start / FRAME_SEC), len(chances) - 1)
            heard = chances[a : a + min(12, max(3, int((end - start) / FRAME_SEC)))].mean(0)
            places = [(s, int(midi - strings[s])) for s in range(N_STRINGS)]
            places = [(s, f) for s, f in places if 0 <= f < N_CLASSES - 1]
            total = sum(heard[s, f + 1] + 0.02 for s, f in places)
            longer = []
            for grip, score in grips:
                free = [(s, f) for s, f in places if s not in [g[0] for g in grip if g]]
                longer += [(grip + ((s, f, start, end),), score + trust * np.log((heard[s, f + 1] + 0.02) / total)
                            - 0.25 * off_hand(f))
                           for s, f in free]
                if not free:
                    longer.append((grip + (None,), score - 3))
            grips = sorted(longer, key=lambda g: -g[1])[:60]
        best = {}
        for grip, score in grips:
            fretted = [g[1] for g in grip if g and g[1] > 0]
            if fretted:
                score -= 0.4 * max(0, max(fretted) - min(fretted) - 3) ** 2
            for at, (before, choices) in paths.items():
                position, moved = at, 0
                if fretted and at is None:
                    position = min(fretted)
                elif fretted and min(fretted) < at:
                    position, moved = min(fretted), at - min(fretted)
                elif fretted and max(fretted) > at + 3:
                    position, moved = max(fretted) - 3, max(fretted) - 3 - at
                value = before + score - 0.15 * moved
                if position not in best or value > best[position][0]:
                    best[position] = (value, choices + (grip,))
        paths = dict(sorted(best.items(), key=lambda p: -p[1][0])[:25])
    choices = max(paths.values(), key=lambda p: p[0])[1]
    return sorted((g[2], g[3], g[0], g[1]) for grip in choices for g in grip if g)
