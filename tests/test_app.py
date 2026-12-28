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
