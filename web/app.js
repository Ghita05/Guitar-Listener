const $ = (id) => document.getElementById(id);
const video = $("video");
const guitar = new Guitar();
const PLAY = "M7 4l13 8-13 8z", PAUSE = "M6 4h4v16H6zM14 4h4v16h-4z";

let notes = [], strings = [..."EADGBe"], tabText = "";
let clip = null;
let next = 0;
let upload = null;
const VOLUME = -18;
let request = 0;

for (let i = 0; i <= 12; i++) $("capo").add(new Option(i ? `Fret ${i}` : "None", i));
$("hand").add(new Option("Not sure", ""));
for (let i = 1; i <= 15; i++) $("hand").add(new Option(`Fret ${i}`, i));
fetch("/tunings").then((r) => r.json()).then((all) => all.forEach((name) => $("tuning").add(new Option(name, name))));

document.querySelector(".settings").onchange = async () => {
  $("result").classList.add("rewriting");
  await listen({ capo: $("capo").value, tuning: $("tuning").value, hand: $("hand").value });
  $("result").classList.remove("rewriting");
};

async function openClip(source, title, url, file = null) {
  clip = { url, file };
  upload = file;
  notes = [];
  $("problem").textContent = "";
  $("start").hidden = true;
  $("result").hidden = false;
  $("result").classList.add("waiting");
  $("title").textContent = title;
  $("title").focus();
  setVoice("recording");
  video.src = source;
  if (await listen()) {
    $("result").classList.remove("waiting");
    $("play").focus({ focusVisible: false });
  }
}

async function listen(settings = {}) {
  const mine = ++request, form = new FormData();
  if (clip.file) form.append("clip", clip.file);
  for (const [name, value] of Object.entries(settings)) if (value !== "") form.append(name, value);
  $("status").textContent = "Listening…";
  try {
    const response = await fetch(clip.url, { method: "POST", body: form })
      .catch(() => { throw new Error("The app isn't running. Start it again with python app.py."); });
    const answer = await response.json().catch(() => ({ error: "Something went wrong. The terminal shows the details." }));
    if (!response.ok) throw new Error(answer.error);
    if (mine !== request) return false;
    if (!answer.notes.length) throw new Error("No guitar could be heard. Try a louder recording with only guitar.");
    ({ notes, strings, tab: tabText } = answer);
    guitar.level(VOLUME - answer.level, VOLUME - guitarLevel());
    $("capo").value = answer.capo;
    $("tuning").value = answer.tuning;
    $("hand").value = answer.hand ?? "";
    $("status").textContent = `${notes.length} ${notes.length === 1 ? "note" : "notes"} heard`;
    resync();
    return true;
  } catch (error) {
    if (mine === request) {
      goBack();
      $("problem").textContent = error.message;
    }
    return false;
  }
}

function goBack() {
  request++;
  video.pause();
  if (video.src.startsWith("blob:")) URL.revokeObjectURL(video.src);
  video.removeAttribute("src");
  $("result").hidden = true;
  $("start").hidden = false;
}

// phones record formats that some browsers can't show: ask the app for an MP4
async function convert() {
  const file = upload, mine = clip, form = new FormData();
  upload = null;
  form.append("clip", file);
  const response = await fetch("/convert", { method: "POST", body: form }).catch(() => null);
  if (mine !== clip || $("result").hidden) return;
  if (response?.ok) {
    const at = video.currentTime, playing = !video.paused;
    URL.revokeObjectURL(video.src);
    video.src = URL.createObjectURL(await response.blob());
    video.currentTime = at;
    if (playing) video.play();
  } else if (video.error) {
    goBack();
    $("problem").textContent = "This file can't be played. Try an MP4, MOV, MP3 or WAV.";
  }
}

// how loud the synthesised guitar will be, in dB: every ringing note adds its fading energy
function guitarLevel() {
  const power = [];
  for (let t = 0; t < (notes.at(-1)?.end ?? 0); t += 0.05) {
    power.push(notes.reduce((sum, n) => sum + (t >= n.start && t < n.end ? 0.0256 * Math.exp(-1.5 * (t - n.start)) : 0), 0));
  }
  const loud = power.sort((a, b) => b - a).slice(0, Math.ceil(power.length / 2));
  return 10 * Math.log10(loud.reduce((a, b) => a + b, 0) / loud.length + 1e-6);
}

function openFile(file) {
  openClip(URL.createObjectURL(file), file.name.replace(/\.\w+$/, ""), "/listen", file);
}

function addDemo(demo) {
  const button = document.createElement("button"), picture = document.createElement("video");
  picture.src = `/demos/${demo.file}#t=3`;
  picture.preload = "metadata";
  picture.muted = true;
  button.type = "button";
  button.append(picture, demo.song);
  button.onclick = () => openClip(`/demos/${demo.file}`, demo.song, `/demos/${demo.file}/listen`);
  $("demos").append(button);
}

fetch("/demos").then((r) => r.json()).then((demos) => demos.forEach(addDemo));
$("back").onclick = goBack;
$("file").onchange = (e) => { if (e.target.files[0]) openFile(e.target.files[0]); e.target.value = ""; };
document.addEventListener("dragover", (e) => e.preventDefault());
document.addEventListener("drop", (e) => {
  e.preventDefault();
  if (!$("start").hidden && e.dataTransfer.files[0]) openFile(e.dataTransfer.files[0]);
});

const voice = () => document.querySelector("[name=voice]:checked").value;

function setVoice(value) {
  document.querySelector(`[name=voice][value=${value}]`).checked = true;
  resync();
}

function resync() {
  video.muted = voice() === "model";
  if (guitar.audio) guitar.silence();
  next = notes.findIndex((n) => n.start >= video.currentTime - 0.02);
  if (next < 0) next = notes.length;
}

// in a strum the strings sound one after another, down first and then back up
function brush(note) {
  const chord = notes.filter((n) => Math.abs(n.start - note.start) < 0.05);
  if (chord.length < 4) return 0;
  const back = notes.filter((n) => n.start < note.start - 0.05 && n.start > note.start - 0.4).length >= 4;
  return (back ? 5 - note.string : note.string) * 0.012;
}

setInterval(() => {
  if (video.paused || video.seeking || voice() !== "model" || !guitar.audio) return;
  while (next < notes.length && notes[next].start < video.currentTime + 0.12) {
    const n = notes[next++];
    const when = guitar.audio.currentTime + Math.max(0, n.start - video.currentTime) + brush(n);
    guitar.pluck(n.string, n.midi, when, n.end - n.start);
  }
}, 25);

$("play").onclick = async () => {
  if (!video.paused) return video.pause();
  await guitar.start(video);
  if (video.ended) video.currentTime = 0;
  resync();
  video.play();
};

function showPlaying() {
  $("icon").setAttribute("d", video.paused ? PLAY : PAUSE);
  $("play").setAttribute("aria-label", video.paused ? "Play" : "Pause");
}

video.onplay = showPlaying;
video.onpause = () => { showPlaying(); if (guitar.audio) guitar.silence(); };
video.onseeked = resync;
video.onloadedmetadata = () => {
  $("seek").max = video.duration;
  showPlaying();
  document.querySelector(".screen").hidden = !video.videoWidth;
  if (upload && !video.videoWidth && /^video|\.(mov|mp4|mkv|avi|m4v|3gp)$/i.test(upload.type || upload.name)) convert();
};
video.onerror = () => {
  if (!video.getAttribute("src")) return;
  if (upload) return convert();
  goBack();
  $("problem").textContent = "This file can't be played. Try an MP4, MOV, MP3 or WAV.";
};
$("seek").oninput = () => { video.currentTime = $("seek").value; };
$("voice").onchange = resync;
$("save").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([tabText], { type: "text/plain" }));
  link.download = `${$("title").textContent} tab.txt`;
  link.click();
  URL.revokeObjectURL(link.href);
};
document.addEventListener("keydown", (e) => {
  if (e.code !== "Space" || $("result").hidden || $("result").classList.contains("waiting") || e.target.closest("button")) return;
  e.preventDefault();
  $("play").click();
});

const INK = "#1f446f", SOFT = "#4d6d90", LINE = "#b3d0ec", BLUE = "#2a5b94", PALE = "#edf5fd";

const still = matchMedia("(prefers-reduced-motion: reduce)");

// while the app is listening, a soft wave runs along the strings
function ripple(x, string, w) {
  if (still.matches || !$("result").classList.contains("waiting")) return 0;
  const middle = (((performance.now() / 2600 + string * 0.04) % 1) * (w + 400)) - 200;
  return 12 * Math.exp(-(((x - middle) / 90) ** 2)) * Math.cos((x - middle) / 24);
}

function drawTab(t) {
  const el = $("tab"), ratio = devicePixelRatio || 1, w = el.clientWidth, h = el.clientHeight;
  if (el.width !== Math.round(w * ratio) || el.height !== Math.round(h * ratio)) {
    el.width = Math.round(w * ratio);
    el.height = Math.round(h * ratio);
  }
  const g = el.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, w, h);
  g.textAlign = "center";
  g.textBaseline = "middle";

  const gap = Math.min(64, (h - 76) / 5), top = (h - 5 * gap) / 2, left = 56, head = left + (w - left) * 0.25;
  const speed = Math.min(200, w * 0.28), y = (string) => top + (5 - string) * gap;
  for (let s = 0; s < 6; s++) {
    g.strokeStyle = LINE;
    g.beginPath();
    for (let x = left; x <= w + 4; x += 4) g.lineTo(x, y(s) + ripple(x, s, w));
    g.stroke();
    g.fillStyle = SOFT;
    g.font = '400 18px "Bricolage Grotesque", sans-serif';
    g.fillText(strings[s], 32, y(s));
  }
  g.fillStyle = BLUE;
  g.fillRect(head - 1, top - 24, 2, 5 * gap + 48);

  g.save();
  g.beginPath();
  g.rect(left, 0, w - left, h);
  g.clip();
  for (const n of notes) {
    const x = head + (n.start - t) * speed, end = head + (n.end - t) * speed;
    if (end < left || x > w + 20) continue;
    const now = t >= n.start && t < n.end;
    g.fillStyle = now ? BLUE : LINE;
    g.fillRect(x, y(n.string) - 2, Math.max(4, end - x), 4);
    g.beginPath();
    g.arc(x, y(n.string), 17, 0, 7);
    g.fillStyle = now ? BLUE : PALE;
    g.fill();
    g.fillStyle = now ? "#fff" : INK;
    g.font = '600 25px "Bricolage Grotesque", sans-serif';
    g.fillText(n.fret, x, y(n.string) + 1);
  }
  g.restore();
}

const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

function draw() {
  if (!$("result").hidden) {
    const t = video.currentTime || 0;
    drawTab(t);
    $("seek").value = t;
    $("clock").textContent = `${clock(t)} / ${clock(video.duration || 0)}`;
  }
  requestAnimationFrame(draw);
}
requestAnimationFrame(draw);
