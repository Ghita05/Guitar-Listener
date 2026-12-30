const $ = (id) => document.getElementById(id);
const video = $("video");
const guitar = new Guitar();
const PLAY = "M7 4l13 8-13 8z", PAUSE = "M6 4h4v16H6zM14 4h4v16h-4z";

let notes = [], capo = 0, tabText = "";
let next = 0;
let request = 0;

for (let i = 0; i <= 12; i++) $("capo").add(new Option(i ? `Fret ${i}` : "None", i));

async function openClip(source, title, url, form) {
  const mine = ++request;
  notes = [];
  $("problem").textContent = "";
  $("start").hidden = true;
  $("result").hidden = false;
  $("result").classList.add("waiting");
  $("title").textContent = title;
  $("title").focus();
  $("status").textContent = "Listening…";
  setVoice("recording");
  video.src = source;
  try {
    const response = await fetch(url, { method: "POST", body: form })
      .catch(() => { throw new Error("The app isn't running. Start it again with python app.py."); });
    const answer = await response.json().catch(() => ({ error: "Something went wrong. The terminal shows the details." }));
    if (!response.ok) throw new Error(answer.error);
    if (mine !== request) return;
    ({ notes, capo, tab: tabText } = answer);
    if (!notes.length) throw new Error("No guitar could be heard. Try a louder recording with only guitar.");
    $("status").textContent = `${notes.length} ${notes.length === 1 ? "note" : "notes"} heard${capo ? `, capo on fret ${capo}` : ""}`;
    $("result").classList.remove("waiting");
    $("play").focus({ focusVisible: false });
  } catch (error) {
    if (mine !== request) return;
    goBack();
    $("problem").textContent = error.message;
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

function openFile(file) {
  const form = new FormData();
  form.append("clip", file);
  form.append("capo", $("capo").value);
  openClip(URL.createObjectURL(file), file.name.replace(/\.\w+$/, ""), "/listen", form);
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
    guitar.pluck(n.string, OPEN_STRINGS[n.string] + capo + n.fret, when, n.end - n.start);
  }
}, 25);

$("play").onclick = async () => {
  if (!video.paused) return video.pause();
  await guitar.start();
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
  document.querySelector(".screen").hidden = !video.videoWidth;
};
video.onerror = () => {
  if (!video.getAttribute("src")) return;
  goBack();
  $("problem").textContent = "This browser can't play that file. Try an MP4 or MP3.";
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

const INK = "#1d1a22", SOFT = "#67626f", LINE = "#dcd9e0", PLUSH = "#8a1c4a";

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

  const gap = Math.min(64, (h - 50) / 5), top = (h - 5 * gap) / 2, left = 36, head = left + (w - left) * 0.25;
  const speed = Math.min(200, w * 0.28), y = (string) => top + (5 - string) * gap;
  for (let s = 0; s < 6; s++) {
    g.fillStyle = LINE;
    g.fillRect(left, y(s) - 0.5, w - left, 1);
    g.fillStyle = SOFT;
    g.font = '400 18px "Cabin", sans-serif';
    g.fillText("EADGBe"[s], 12, y(s));
  }
  g.fillStyle = PLUSH;
  g.fillRect(head - 1, top - 20, 2, 5 * gap + 40);

  g.save();
  g.beginPath();
  g.rect(left, 0, w - left, h);
  g.clip();
  for (const n of notes) {
    const x = head + (n.start - t) * speed, end = head + (n.end - t) * speed;
    if (end < left || x > w + 20) continue;
    const now = t >= n.start && t < n.end;
    g.fillStyle = now ? PLUSH : LINE;
    g.fillRect(x, y(n.string) - 2, Math.max(4, end - x), 4);
    g.beginPath();
    g.arc(x, y(n.string), 17, 0, 7);
    g.fillStyle = now ? PLUSH : "#fff";
    g.fill();
    g.fillStyle = now ? "#fff" : INK;
    g.font = '700 25px "Cabin", sans-serif';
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
