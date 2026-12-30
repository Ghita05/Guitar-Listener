import io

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


def test_corrections_are_saved_and_come_back(tmp_path, monkeypatch):
    monkeypatch.setattr("app.LABELS", tmp_path)
    note = {"start": 1.0, "end": 1.3, "string": 4, "fret": 12}
    label = {"capo": 0, "checked_until": 5, "notes": [note]}
    assert client.post("/demos/fragile.mp4/corrections", json=label).status_code == 200
    assert client.post("/demos/fragile.mp4/listen").json["correction"]["notes"] == [note]
    note["fret"] = 40
    assert client.post("/demos/fragile.mp4/corrections", json=label).status_code == 400
    assert client.post("/demos/other.mp4/corrections", json=label).status_code == 404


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
    answer = client.post("/demos/fragile.mp4/match", data={"tab": TAB}).json
    first = [n for n in answer["notes"] if n["fret"] == 12]
    assert len(first) == 2 and all(n["start"] > 0.8 for n in first)
    assert client.post("/demos/fragile.mp4/match", data={"tab": "hello"}).status_code == 400
    odd = client.post("/demos/fragile.mp4/match", data={"tab": TAB.replace("e|", "d|")})
    assert odd.status_code == 400 and "tuning" in odd.json["error"]


def test_notes_are_held_as_long_as_they_ring():
    import numpy as np

    from match_tab import hold_notes
    from tabs.data import SR
    t = np.arange(4 * SR) / SR

    def tone(start, length):                       # A3 = G string, fret 2
        on = (t >= start) & (t < start + length)
        return np.sin(2 * np.pi * 220 * t) * on * np.exp(-0.5 * np.maximum(0, t - start))
    broken = [(0.5, 0.7, 3, 2), (0.9, 1.0, 3, 2)]
    held = hold_notes(broken, tone(0.5, 1.5).astype(np.float32))
    assert len(held) == 1 and 1.7 < held[0][1] < 2.4                       # one pluck: joined, about 1.5 s long
    twice = hold_notes([(0.5, 0.7, 3, 2), (2.0, 2.1, 3, 2)], (tone(0.5, 1.0) + tone(2.0, 1.0)).astype(np.float32))
    assert len(twice) == 2 and twice[0][1] < 2.0                           # two plucks: both kept
