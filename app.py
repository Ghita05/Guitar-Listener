"""Web app: open a recording, get the tab."""
import csv
import subprocess
import tempfile
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from predict import load_models, notes_to_tab, write_notes

HERE = Path(__file__).parent
DEMOS = HERE / "demo_clips"
models = load_models(sorted((HERE / "models" / "augmented").glob("*.pt")))

app = Flask(__name__, static_folder="web", static_url_path="/web")
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024


def listen(path, capo):
    notes = write_notes(path, models, capo)
    return jsonify(capo=capo, tab=notes_to_tab(notes),
                   notes=[{"start": round(a, 3), "end": round(b, 3), "string": s, "fret": f} for a, b, s, f in notes])


def demo_list():
    with open(DEMOS / "clips.csv", newline="") as f:
        return [{"file": r["file"], "song": r["song"], "capo": int(r["capo"])} for r in csv.DictReader(f)]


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
    return listen(DEMOS / name, demo["capo"])


@app.post("/listen")
def listen_upload():
    upload = request.files.get("clip")
    capo = request.form.get("capo", 0, type=int)
    if upload is None or not 0 <= capo <= 12:
        return jsonify(error="Choose a recording, and a capo between 0 and 12."), 400
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / ("clip" + Path(upload.filename or "").suffix.lower())
        upload.save(path)
        try:
            return listen(path, capo)
        except (subprocess.CalledProcessError, OSError, ValueError, RuntimeError):
            app.logger.exception("could not read the recording")
            return jsonify(error="No sound could be read from this file. Try an MP4, MOV, MP3 or WAV."), 400


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="This file is over 100 MB. Trim it and try again."), 413


if __name__ == "__main__":
    app.run(port=5000)
