import io

import pytest

from app import app

client = app.test_client()


def test_examples_are_listed_with_their_capo():
    demos = {d["file"]: d for d in client.get("/demos").json}
    assert demos["sparks.mp4"]["capo"] == 6 and demos["fragile.mp4"]["capo"] == 0


def test_listening_to_an_example():
    answer = client.post("/demos/fragile.mp4/listen").json
    assert answer["notes"] and "e|" in answer["tab"]
    assert all(n["start"] < n["end"] and 0 <= n["string"] < 6 for n in answer["notes"])


def test_bad_requests_get_a_clear_answer():
    assert client.post("/listen").status_code == 400
    broken = {"clip": (io.BytesIO(b"not a video"), "clip.mp4"), "capo": "0"}
    answer = client.post("/listen", data=broken)
    assert answer.status_code == 400 and "MP4" in answer.json["error"]
    assert client.get("/demos/..%2fapp.py").status_code == 404


def test_clip_scores():
    from score_clips import score
    real = [(1.0, 1.3, 5, 0), (2.0, 2.3, 0, 3)]
    assert score(real, real) == {"note_f1": 1.0, "tab_f1": 1.0}
    other_string = [(1.1, 1.3, 4, 5), (2.0, 2.3, 0, 3)]
    assert score(other_string, real) == {"note_f1": 1.0, "tab_f1": 0.5}
    late_and_extra = [(1.4, 1.6, 5, 0), (2.0, 2.3, 0, 3), (3.0, 3.1, 0, 0)]
    assert score(late_and_extra, real)["note_f1"] == 2 * 1 / 5


TAB = """
e|------------------------|
B|---12---------10-----8--|
G|------------------------|
D|---12-----10---------9--|
A|------------------------|
E|---0--------------------|
"""


def test_reading_a_tab():
    from match_tab import read_tab
    assert read_tab(TAB)[0] == [(0, 0), (2, 12), (4, 12)]
    assert [len(m) for m in read_tab(TAB)] == [3, 1, 1, 2]
    double = "\n".join(name + "|--00--7p5-|" for name in "eBGDAE")
    assert [m[0][1] for m in read_tab(double)] == [0, 0, 7, 5]


def test_matching_a_tab_to_the_recording():
    from match_tab import match
    from tabs.data import load_audio
    audio = load_audio("demo_clips/fragile.mp4")
    first = [n for n in match(TAB, audio)[0] if n[3] == 12]
    assert len(first) == 2 and all(n[0] > 0.8 for n in first)
    with pytest.raises(ValueError, match="No tab"):
        match("hello", audio)


def test_notes_are_held_as_long_as_they_ring():
    import numpy as np

    from match_tab import hold_notes
    from tabs.data import SR
    t = np.arange(4 * SR) / SR

    def tone(start, length):
        on = (t >= start) & (t < start + length)
        return np.sin(2 * np.pi * 220 * t) * on * np.exp(-0.5 * np.maximum(0, t - start))
    broken = [(0.5, 0.7, 3, 2), (0.9, 1.0, 3, 2)]
    held = hold_notes(broken, tone(0.5, 1.5).astype(np.float32))
    assert len(held) == 1 and 1.7 < held[0][1] < 2.4
    twice = hold_notes([(0.5, 0.7, 3, 2), (2.0, 2.1, 3, 2)], (tone(0.5, 1.0) + tone(2.0, 1.0)).astype(np.float32))
    assert len(twice) == 2 and twice[0][1] < 2.0


def test_notes_are_placed_on_the_neck():
    import numpy as np

    from listen import choose_strings
    even = np.full((200, 6, 21), 1 / 21)
    chord = [(0.5, 1.5, m, 0.8) for m in (40, 47, 52, 56, 59, 64)]      # E major, open position
    placed = {(s, f) for _, _, s, f in choose_strings(chord, even)}
    assert placed == {(0, 0), (1, 2), (2, 2), (3, 1), (4, 0), (5, 0)}
    likely = even.copy()
    likely[:, 4, 6] = 0.9                                                # E4 on the B string, fret 5
    assert choose_strings([(0.5, 1.5, 64, 0.8)], likely) == [(0.5, 1.5, 4, 5)]
    assert choose_strings([], even) == []


def test_a_played_note_is_heard():
    import numpy as np

    from listen import hear_notes
    from tabs.data import SR
    t = np.arange(2 * SR) / SR
    note = sum(np.sin(2 * np.pi * 220 * k * t) * np.exp(-k * t) / k for k in range(1, 7))
    notes = hear_notes(np.concatenate([np.zeros(SR // 2), 0.2 * note]).astype(np.float32))
    assert [n[2] for n in notes] == [57] and abs(notes[0][0] - 0.5) < 0.06


def test_two_equal_frames_are_still_one_note(monkeypatch):
    import numpy as np

    import listen
    frames, onsets = np.zeros((100, 88)), np.zeros((100, 88))
    frames[20:60, 36] = 0.8
    onsets[20:22, 36] = 0.9
    monkeypatch.setattr(listen, "run_basic_pitch", lambda audio: (frames.copy(), onsets.copy()))
    assert [n[2] for n in listen.find_notes(None)] == [57]


def test_ringing_notes_repeats_and_thumps():
    import numpy as np

    from listen import join_repeats, on_a_fret
    from match_tab import loudness
    from tabs.data import SR
    t = np.arange(3 * SR) / SR
    tone = sum(np.sin(2 * np.pi * 110 * k * t) / k for k in range(1, 4)) * np.exp(-0.5 * t) * 0.2
    twice = [(0.5, 1.0, 45, 0.5), (1.05, 2.0, 45, 0.5)]
    assert len(join_repeats(twice, loudness(tone.astype(np.float32)))) == 1
    again = tone + np.where(t > 1.05, np.interp(t - 1.05, t, tone * 4), 0)
    assert len(join_repeats(twice, loudness(again.astype(np.float32)))) == 2
    thump = np.sin(2 * np.pi * 107 * t) * np.exp(-25 * t)
    assert on_a_fret(tone, 0, 45) and not on_a_fret(thump, 0, 45)


def test_volume_does_not_matter():
    import numpy as np

    from tabs.data import SR, clean_audio, loudness_db
    t = np.arange(3 * SR) / SR
    note = np.sin(2 * np.pi * 220 * t).astype(np.float32)
    rumble = np.sin(2 * np.pi * 30 * t).astype(np.float32)
    loud, quiet = clean_audio(note), clean_audio(note * 0.001)
    assert np.allclose(loud, quiet, atol=1e-3) and abs(loudness_db(loud) + 18) < 0.5
    assert np.abs(clean_audio(note + rumble) - loud)[SR:-SR].max() < 0.02


def test_videos_are_converted_for_the_browser():
    with open("demo_clips/fragile.mp4", "rb") as f:
        answer = client.post("/convert", data={"clip": (f, "clip.mov")})
    assert answer.status_code == 200 and answer.data[4:8] == b"ftyp"
    broken = client.post("/convert", data={"clip": (io.BytesIO(b"nope"), "clip.mov")})
    assert broken.status_code == 400


def test_tuning_and_hand_change_the_tab_but_not_the_sound():
    url = "/demos/fragile.mp4/listen"
    plain = client.post(url, data={"capo": 0, "tuning": "Standard"}).json
    high = client.post(url, data={"capo": 0, "tuning": "Drop D", "hand": 7}).json
    assert high["strings"] == ["D", "A", "D", "G", "B", "e"] and high["tab"].splitlines()[6].startswith("D|")
    assert {n["midi"] for n in plain["notes"]} == {n["midi"] for n in high["notes"]}
    fretted = lambda answer: [n["fret"] for n in answer["notes"] if n["fret"]]
    assert sorted(fretted(high))[len(fretted(high)) // 2] >= 7
    for wrong in ({"capo": 13}, {"capo": 0, "tuning": "Banjo"}, {"capo": 0, "hand": 40}):
        assert client.post(url, data=wrong).status_code == 400
