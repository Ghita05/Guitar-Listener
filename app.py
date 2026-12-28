"""The product: upload a clip, then compare it with what the network heard.

    python app.py        then open http://127.0.0.1:5000

Everything runs on your computer. Uploaded clips are deleted right after they are read.
"""
import csv
import json
import subprocess
import tempfile
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from match_tab import match
from predict import load_models, notes_to_tab, write_notes
from tabs.data import load_audio

HERE = Path(__file__).parent
DEMOS = HERE / "demo_clips"
LABELS = HERE / "labels"           # tabs corrected by hand in the app
model_files = sorted((HERE / "models" / "augmented").glob("*.pt"))
if not model_files:
    raise SystemExit("No trained models in models/augmented/. Copy the .pt files from runs/ there.")
models = load_models(model_files)

app = Flask(__name__, static_folder="web", static_url_path="/web")
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024     # 100 MB


def listen(path, capo, correction=None):
    notes = write_notes(path, models, capo)
    return jsonify(
        capo=capo,
        correction=correction,
        tab=notes_to_tab(notes),
        # string 0 is the low E; frets are counted from the capo
        notes=[{"start": round(a, 3), "end": round(b, 3), "string": s, "fret": f} for a, b, s, f in notes])


def match_to(path, capo):
    """Line up the pasted tab with the recording."""
    try:
        notes, dropped = match(request.form.get("tab", "")[:50000], load_audio(path), capo)
    except ValueError as problem:                     # these messages are written for the user
        return jsonify(error=str(problem)), 400
    if len(notes) < 3:
        return jsonify(error="This tab doesn't seem to match the recording. Is it the same song and capo?"), 400
    return jsonify(
        dropped=dropped, checked_from=max(0, round(notes[0][0] - 0.1, 3)), checked_until=round(notes[-1][0] + 0.3, 3),
        notes=[{"start": round(a, 3), "end": round(b, 3), "string": s, "fret": f} for a, b, s, f in notes])


def demo_list():
    with open(DEMOS / "clips.csv", newline="") as f:
        return [{"file": r["file"], "song": r["song"], "capo": int(r["capo"]) if r["capo"].isdigit() else 0}
                for r in csv.DictReader(f) if (DEMOS / r["file"]).exists()]


@app.get("/")
def home():
    return send_from_directory("web", "index.html")


@app.get("/demos")
def demos():
    return jsonify(demo_list())


@app.get("/demos/<name>")
def demo_file(name):
    return send_from_directory(DEMOS, name)


@app.post("/demos/<name>/listen")
def listen_demo(name):
    demo = next((d for d in demo_list() if d["file"] == name), None)
    if demo is None:
        return jsonify(error="That example doesn't exist."), 404
    label = LABELS / f"{Path(name).stem}.json"
    return listen(DEMOS / name, demo["capo"], json.loads(label.read_text()) if label.exists() else None)


@app.post("/demos/<name>/corrections")
def save_corrections(name):
    if name not in [d["file"] for d in demo_list()]:
        return jsonify(error="That example doesn't exist."), 404
    try:
        sent = request.get_json()
        label = {"capo": int(sent["capo"]), "checked_from": float(sent.get("checked_from", 0)),
                 "checked_until": float(sent["checked_until"]),
                 "notes": [{"start": round(float(n["start"]), 3), "end": round(float(n["end"]), 3),
                            "string": int(n["string"]), "fret": int(n["fret"])} for n in sent["notes"]]}
        assert all(0 <= n["string"] < 6 and 0 <= n["fret"] < 20 and 0 <= n["start"] < n["end"] for n in label["notes"])
    except (AssertionError, KeyError, TypeError, ValueError):
        return jsonify(error="These corrections can't be saved: a note has an impossible value."), 400
    LABELS.mkdir(exist_ok=True)
    (LABELS / f"{Path(name).stem}.json").write_text(json.dumps(label, indent=1))
    return jsonify(saved=f"labels/{Path(name).stem}.json")


@app.post("/demos/<name>/match")
def match_demo(name):
    demo = next((d for d in demo_list() if d["file"] == name), None)
    if demo is None:
        return jsonify(error="That example doesn't exist."), 404
    return match_to(DEMOS / name, demo["capo"])


def with_upload(work):
    """Keep the uploaded clip just long enough to do `work(path, capo)`."""
    upload = request.files.get("clip")
    capo = request.form.get("capo", 0, type=int)
    if upload is None or not 0 <= capo <= 12:
        return jsonify(error="Choose a clip, and a capo between 0 and 12."), 400
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / ("clip" + Path(upload.filename or "").suffix.lower())
        upload.save(path)
        try:
            return work(path, capo)
        except (subprocess.CalledProcessError, OSError, ValueError, RuntimeError):
            app.logger.exception("could not read the clip")
            return jsonify(error="No sound could be read from this file. Try an MP4, MOV, MP3 or WAV."), 400


@app.post("/listen")
def listen_upload():
    return with_upload(listen)


@app.post("/match")
def match_upload():
    return with_upload(match_to)


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="This file is over 100 MB. Trim the clip and try again."), 413


if __name__ == "__main__":
    app.run(port=5000)
