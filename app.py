"""Web app: open a recording, get the tab."""
import csv
import subprocess
import tempfile
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_from_directory

from predict import load_models, notes_to_tab, transcribe
from tabs.data import OPEN_STRINGS, TUNINGS, load_audio, loudness_db, string_names

HERE = Path(__file__).parent
DEMOS = HERE / "demo_clips"
models = load_models(sorted((HERE / "models" / "augmented").glob("*.pt")))

app = Flask(__name__, static_folder="web", static_url_path="/web")
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 ** 3


def settings(default=None):
    """(capo, tuning, hand) sent by the page, or the ones of the example."""
    if "capo" not in request.form and default:
        return default["capo"], default["tuning"], default["hand"]
    capo, tuning, hand = (request.form.get("capo", 0, type=int), request.form.get("tuning", "Standard"),
                          request.form.get("hand", type=int))
    if not 0 <= capo <= 12 or tuning not in TUNINGS or hand is not None and not 1 <= hand <= 15:
        abort(400)
    return capo, tuning, hand


def listen(path, capo, tuning, hand):
    audio = load_audio(path)
    notes = transcribe(audio, models, capo, tuning, hand)
    strings, names = OPEN_STRINGS + TUNINGS[tuning] + capo, string_names(tuning)
    return jsonify(capo=capo, tuning=tuning, hand=hand, strings=names, tab=notes_to_tab(notes, names),
                   level=round(loudness_db(audio), 1) if len(audio) else None,
                   notes=[{"start": round(a, 3), "end": round(b, 3), "string": s, "fret": f, "midi": int(strings[s] + f)}
                          for a, b, s, f in notes])


def demo_list():
    with open(DEMOS / "clips.csv", newline="") as f:
        return [{"file": r["file"], "song": r["song"], "capo": int(r["capo"]), "tuning": r["tuning"],
                 "hand": int(r["hand"]) if r["hand"] else None} for r in csv.DictReader(f)]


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
    return listen(DEMOS / name, *settings(demo))


@app.post("/listen")
def listen_upload():
    upload = request.files.get("clip")
    if upload is None:
        return jsonify(error="Choose a recording."), 400
    chosen = settings()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / ("clip" + Path(upload.filename or "").suffix.lower())
        upload.save(path)
        try:
            return listen(path, *chosen)
        except (subprocess.CalledProcessError, OSError, ValueError, RuntimeError):
            app.logger.exception("could not read the recording")
            return jsonify(error="No sound could be read from this file. Try an MP4, MOV, MP3 or WAV."), 400


@app.post("/convert")
def convert():
    """An MP4 every browser can play, for phone formats such as HEVC."""
    upload = request.files.get("clip")
    if upload is None:
        return jsonify(error="Choose a recording."), 400
    with tempfile.TemporaryDirectory() as tmp:
        path, out = Path(tmp) / "clip", Path(tmp) / "out.mp4"
        upload.save(path)
        done = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0?", "-map", "0:a:0",
                               "-vf", "scale=-2:'min(720,ih)'", "-c:v", "libx264", "-preset", "veryfast",
                               "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(out)])
        if done.returncode:
            return jsonify(error="This file can't be played."), 400
        return Response(out.read_bytes(), mimetype="video/mp4")


@app.get("/tunings")
def tunings():
    return jsonify(list(TUNINGS))


@app.errorhandler(400)
def bad_settings(_):
    return jsonify(error="These settings don't exist."), 400


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="This file is over 2 GB. Trim it and try again."), 413


if __name__ == "__main__":
    app.run(port=5000)
