const $ = (id) => document.getElementById(id);
const video = $("video");
const guitar = new Guitar();
const calm = matchMedia("(prefers-reduced-motion: reduce)");

let notes = [];          // {start, end, string, fret}, string 0 = low E
let capo = 0;
let tabText = "";
let next = 0;            // the next note the synthesiser has to play
let comparing = false;   // "original, then model" is running
let openedFile = null;   // the file of a clip that isn't an example
let request = 0;         // so that a slow answer can't replace a newer clip

// ---------- opening a clip ----------

for (let i = 0; i <= 12; i++) $("capo").add(new Option(i ? `Fret ${i}` : "None", i));

async function openClip(source, title, listen) {
  const mine = ++request;
  stop();
  notes = []; tabText = "";
  if (video.src.startsWith("blob:")) URL.revokeObjectURL(video.src);
  video.src = source;
  $("blank").hidden = true;
  $("title").textContent = title;
  setReady(false);
  say("Listening to the clip…");
  try {
    const answer = await listen();
    if (mine !== request) return;
    ({ notes, capo } = answer);
    newClip(notes, answer.correction);
    tabText = answer.tab;
    say(notes.length ? `The model heard ${notes.length} notes${capo ? `. Frets are counted from the capo on fret ${capo}` : ""}.`
                     : "The model heard no notes. Try a louder clip with only guitar.", !notes.length);
    setReady(true);
  } catch (error) {
    if (mine === request) say(error.message, true);
  }
}

async function post(url, body, headers) {
  const response = await fetch(url, { method: "POST", body, headers })
    .catch(() => { throw new Error("The app isn't running. Start it again with python app.py."); });
  const answer = await response.json().catch(() => ({ error: "The model couldn't finish. Check the terminal for details." }));
  if (!response.ok) throw new Error(answer.error);
  return answer;
}

function openFile(file) {
  $("demo").value = "";
  openedFile = file;
  openClip(URL.createObjectURL(file), file.name.replace(/\.\w+$/, ""), () => {
    const form = new FormData();
    form.append("clip", file);
    form.append("capo", $("capo").value);
    return post("/listen", form);
  });
}

$("file").onchange = (e) => { if (e.target.files[0]) openFile(e.target.files[0]); e.target.value = ""; };
document.addEventListener("dragover", (e) => e.preventDefault());
document.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files[0]) openFile(e.dataTransfer.files[0]);
});
$("demo").onchange = () => {
  const demo = $("demo").selectedOptions[0].demo;
  if (!demo) return;
  $("capo").value = demo.capo;
  openClip(demo.source ?? `/demos/${demo.file}`, demo.song,
    demo.answer ? async () => demo.answer : () => post(`/demos/${demo.file}/listen`));
};

function addDemos(demos) {
  for (const demo of demos) {
    const option = new Option(demo.song, demo.file);
    option.demo = demo;
    $("demo").add(option);
  }
}

function say(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
}

function setReady(ready) {
  for (const id of ["play", "compare", "seek", "fix"]) $(id).disabled = !ready;
  $("save").disabled = !tabText;
}

// ---------- playing ----------

const voice = () => document.querySelector("[name=voice]:checked").value;

function setVoice(value) {
  document.querySelector(`[name=voice][value=${value}]`).checked = true;
  resync();
}

// Forget what was planned and continue from where the video is now.
function resync() {
  video.muted = voice() === "model" || voice() === "correct";
  if (guitar.audio) guitar.silence();
  next = notes.findIndex((n) => n.start >= video.currentTime - 0.02);
  if (next < 0) next = notes.length;
}

// A strum isn't one moment: the hand brushes the strings one after another, in about 60 ms.
// Slow strums go down (low E first); quick ones after another strum come back up.
function brush(note) {
  const chord = notes.filter((n) => Math.abs(n.start - note.start) < 0.05);
  if (chord.length < 4) return 0;
  const back = notes.filter((n) => n.start < note.start - 0.05 && n.start > note.start - 0.4).length >= 4;
  return (back ? 5 - note.string : note.string) * 0.012;
}

// The video is the clock. Every 25 ms we hand the synthesiser the notes that are due very soon.
setInterval(() => {
  if (video.paused || video.seeking || voice() === "original" || !guitar.audio) return;
  const speed = video.playbackRate, now = video.currentTime;
  while (next < notes.length && notes[next].start < now + 0.12 * speed) {
    const n = notes[next++];
    const when = guitar.audio.currentTime + Math.max(0, (n.start - now) / speed) + brush(n);
    guitar.pluck(n.string, OPEN_STRINGS[n.string] + capo + n.fret, when, (n.end - n.start) / speed);
  }
}, 25);

async function play() {
  await guitar.start();
  if (video.ended) video.currentTime = 0;
  resync();
  await video.play();
}

function stop() {
  comparing = false;
  video.pause();
}

$("play").onclick = () => (video.paused ? play() : stop());
$("compare").onclick = () => {
  video.currentTime = 0;
  setVoice("original");
  comparing = true;
  play();
};
video.onended = () => {
  if (!comparing) return;
  comparing = false;
  video.currentTime = 0;
  setVoice("model");
  show("model");
  play();
};
video.onplay = () => { $("play").textContent = "Pause"; };
video.onpause = () => { $("play").textContent = "Play"; if (guitar.audio) guitar.silence(); };
video.onseeked = resync;
video.onloadedmetadata = () => {
  $("seek").max = video.duration;
  if (!video.videoWidth) { $("blank").hidden = false; $("blank").textContent = "This clip has sound only."; }
};
video.onerror = () => { if (video.src) say("This browser can't play that file. Try an MP4 or MP3.", true); };
$("seek").oninput = () => { video.currentTime = $("seek").value; };
$("speed").onchange = () => { video.playbackRate = video.defaultPlaybackRate = +$("speed").value; resync(); };
$("voice").onchange = () => {
  comparing = false;
  if (voice() === "model" || voice() === "correct") show(voice());
  else resync();
};
function download(text, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
  link.download = name;
  link.click();
  URL.revokeObjectURL(link.href);
}
$("save").onclick = () => download(tabText, `${$("title").textContent} tab.txt`);
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !$("play").disabled && !e.target.closest("button, input, select, label, textarea")) {
    e.preventDefault();
    $("play").click();
  }
});

// ---------- drawing ----------

const INK = "#35201b", TRUE = "#0d6a5f", EDGE = "#b9c3bc", SOFT = "#66534c";
const FACE = '"Cabin", "Gill Sans", sans-serif';

function canvas(id) {                      // sharp on every screen
  const el = $(id), ratio = devicePixelRatio || 1;
  const w = el.clientWidth, h = el.clientHeight;
  if (el.width !== Math.round(w * ratio) || el.height !== Math.round(h * ratio)) {
    el.width = Math.round(w * ratio); el.height = Math.round(h * ratio);
  }
  const g = el.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, w, h);
  g.textBaseline = "middle";
  return [g, w, h];
}

function tabPlaces(w, h) {                 // also used to find which note was clicked
  const gap = Math.min(46, (h - 60) / 5), left = 44;
  return { gap, left, top: (h - 5 * gap) / 2, head: left + (w - left) * 0.3, speed: Math.min(190, w * 0.28) };
}

const lit = () => (shown === "correct" ? TRUE : "#bf3b26");      // red: the model, green: the correct tab

function drawTab(t) {
  const [g, w, h] = canvas("tab");
  const { gap, left, top, head, speed } = tabPlaces(w, h);
  const y = (string) => top + (5 - string) * gap;       // high e on top
  g.textAlign = "center";
  for (let s = 0; s < 6; s++) {
    g.fillStyle = EDGE; g.fillRect(left, y(s) - 0.5, w - left, 1);
    g.fillStyle = SOFT; g.font = `700 18px ${FACE}`; g.fillText("EADGBe"[s], 22, y(s));
  }
  g.save();
  g.beginPath(); g.rect(left, 0, w - left, h); g.clip();
  for (const n of notes) {
    const x = head + (n.start - t) * speed, end = head + (n.end - t) * speed;
    if (end < left || x > w + 20) continue;
    const now = t >= n.start && t < n.end;
    g.fillStyle = now ? lit() : EDGE;
    g.fillRect(x, y(n.string) - 2.5, Math.max(4, end - x), 5);
    g.fillStyle = "#f6f8f5"; g.fillRect(x - 11, y(n.string) - 13, 22, 26);
    g.fillStyle = now ? lit() : INK;
    g.font = `700 25px ${FACE}`; g.fillText(n.fret, x, y(n.string) + 1);
    if (n === selected) { g.strokeStyle = TRUE; g.lineWidth = 2; g.strokeRect(x - 14, y(n.string) - 15, 28, 30); }
  }
  g.restore();
  g.fillStyle = INK; g.fillRect(head - 1, top - 22, 2, 5 * gap + 44);
}

const FRETS = 15;
function drawNeck(t) {
  const [g, w, h] = canvas("neck");
  const nut = 46, bottom = h - 28, reach = 1 - 2 ** (-(FRETS + 0.6) / 12);
  const fretX = (f) => nut + (w - nut) * (1 - 2 ** (-f / 12)) / reach;    // frets get closer, as on a real neck
  const middle = (f) => (fretX(f - 1) + fretX(f)) / 2;
  const y = (s) => 20 + (5 - s) * (bottom - 40) / 5;

  const wood = g.createLinearGradient(0, 0, 0, bottom);
  wood.addColorStop(0, "#4a2d25"); wood.addColorStop(0.5, "#3b231d"); wood.addColorStop(1, "#2c1915");
  g.fillStyle = wood; g.fillRect(nut, 0, w - nut, bottom);
  g.strokeStyle = "rgba(255,220,190,.05)"; g.lineWidth = 1;
  for (let i = 0; i < 16; i++) {                                         // wood grain
    const gy = (i + 0.5) * bottom / 16;
    g.beginPath(); g.moveTo(nut, gy);
    g.bezierCurveTo(w * 0.35, gy + 7 * Math.sin(i * 2.1), w * 0.65, gy - 7 * Math.cos(i * 1.7), w, gy); g.stroke();
  }
  g.fillStyle = "rgba(233,232,220,.75)";
  for (const f of [3, 5, 7, 9, 12, 15]) {
    for (const dy of f === 12 ? [0.3, 0.7] : [0.5]) {
      g.beginPath(); g.arc(middle(f), bottom * dy, 5, 0, 7); g.fill();
    }
  }
  g.textAlign = "center"; g.font = `400 16px ${FACE}`;
  for (let f = 1; f <= FRETS; f++) {
    g.fillStyle = "#a9a59b"; g.fillRect(fretX(f) - 1.5, 0, 3, bottom);
    g.fillStyle = SOFT;
    if (w > 640 || [1, 3, 5, 7, 9, 12, 15].includes(f)) g.fillText(f, middle(f), h - 12);
  }
  g.fillStyle = capo ? INK : "#f0ead9"; g.fillRect(nut - 9, -2, 10, bottom + 4);
  if (capo) { g.fillStyle = SOFT; g.fillText("Capo", nut - 14, h - 12); }

  const ringing = notes.filter((n) => t >= n.start && t < n.end);
  for (let s = 0; s < 6; s++) {
    const note = ringing.find((n) => n.string === s);
    const from = note && note.fret ? fretX(Math.min(note.fret, FRETS)) : nut;
    const swing = note && !video.paused && !calm.matches ? 4 * Math.exp(-(t - note.start) * 2.5) : 0;
    g.strokeStyle = note ? "#ffd9c9" : s < 3 ? "#b98a4e" : "#d8d2c4";     // three wound strings, three nylon
    g.lineWidth = 3.6 - s * 0.42;
    g.beginPath(); g.moveTo(nut, y(s)); g.lineTo(from, y(s));
    for (let x = from; x <= w; x += 8) {
      g.lineTo(x, y(s) + swing * Math.sin((x - from) / (w * 1.15 - from) * Math.PI) * Math.sin(t * 75));
    }
    g.stroke();
  }
  for (const n of ringing) {
    const open = n.fret === 0, x = open ? nut - 26 : middle(Math.min(n.fret, FRETS));
    g.fillStyle = lit(); g.beginPath(); g.arc(x, y(n.string), 12, 0, 7); g.fill();
    g.fillStyle = "#fff"; g.font = `700 17px ${FACE}`; g.fillText(n.fret, x, y(n.string) + 1);
  }
}

const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
function draw() {
  const t = video.currentTime || 0;
  drawTab(t);
  drawNeck(t);
  if (document.activeElement !== $("seek") || !video.paused) $("seek").value = t;
  $("clock").textContent = `${clock(t)} / ${clock(video.duration || 0)}`;
  requestAnimationFrame(draw);
}
requestAnimationFrame(draw);               // starts once every script is loaded

if (window.PREVIEW) addDemos(window.PREVIEW);
else fetch("/demos").then((r) => r.json()).then(addDemos).catch(() => {});
