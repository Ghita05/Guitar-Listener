// The correct tab: paste the tab you play from, and the app matches it to the recording.
// Small mistakes can then be fixed by clicking a number. Everything is saved automatically.

let heard = [];            // what the model wrote
let corrected = null;      // the correct tab, when there is one
let range = null;          // [from, until]: the part of the clip that the correct tab covers
let shown = "model";       // which of the two is on screen
let selected = null;
let saving;

function newClip(modelNotes, label) {               // called by app.js
  heard = modelNotes;
  corrected = label ? label.notes : null;
  range = label ? [label.checked_from ?? 0, label.checked_until] : null;
  $("mytab").value = "";
  show(corrected ? shown : "model");
  $("matched").textContent = corrected ? "This clip already has a correct tab. Choose Correct below to hear it." : "";
}

function show(which) {
  shown = which;
  notes = which === "correct" ? corrected : heard;
  $("voicecorrect").disabled = !corrected;
  if (!corrected && voice() === "correct") setVoice("model");
  $("which").textContent = which === "correct" ? "Correct tab" : "The model's tab";
  $("which").className = which;
  select(null);
  resync();
}

$("match").onclick = async () => {
  const text = $("mytab").value;
  if (!text.trim()) { $("matched").textContent = "Paste a tab first."; $("mytab").focus(); return; }
  stop();
  $("match").disabled = true;
  $("matched").textContent = "Matching your tab to the recording…";
  const demo = $("demo").selectedOptions[0].demo, form = new FormData();
  form.append("tab", text);
  if (!demo) { form.append("clip", openedFile); form.append("capo", capo); }
  try {
    const answer = await post(demo ? `/demos/${demo.file}/match` : "/match", form);
    corrected = answer.notes;
    range = [answer.checked_from, answer.checked_until];
    show("correct");
    setVoice("correct");
    video.currentTime = range[0];
    save();
    $("matched").textContent = `Matched ${corrected.length} notes. Press Play to check them. `
      + (answer.dropped ? `${answer.dropped} notes of your tab couldn't be heard and were left out. ` : "")
      + "To fix one, click its number.";
  } catch (error) { $("matched").textContent = error.message; }
  $("match").disabled = false;
};

// ---------- fixing one note ----------

function select(note) {
  selected = note;
  $("pop").hidden = !note;
  if (!note) return;
  const box = $("tab").getBoundingClientRect(), place = tabPlaces(box.width, box.height);
  const x = place.head + (note.start - video.currentTime) * place.speed;
  $("pop").style.left = `${Math.max(0, Math.min(box.width - $("pop").offsetWidth, x - 40))}px`;
  $("pop").style.top = `${place.top + (5 - note.string) * place.gap + 20}px`;
  $("fret").value = note.fret;
  $("fret").focus(); $("fret").select();
}

function changed() {
  notes.sort((a, b) => a.start - b.start);
  resync();
  save();
}

function startFixing() {                            // fixing the model's tab makes a correct tab out of it
  if (shown === "correct") return;
  if (!corrected) {
    corrected = heard.map((n) => ({ ...n }));
    range = [0, video.duration];
  }
  show("correct");
  if (voice() === "model") setVoice("correct");
}

function at(event) {                                // which string and moment was clicked?
  const box = $("tab").getBoundingClientRect(), place = tabPlaces(box.width, box.height);
  const string = Math.round(5 - (event.clientY - box.top - place.top) / place.gap);
  return { string: Math.min(5, Math.max(0, string)), place,
           time: video.currentTime + (event.clientX - box.left - place.head) / place.speed };
}

function noteAt(event) {
  const { string, time, place } = at(event), reach = 16 / place.speed;
  return notes.filter((n) => n.string === string && Math.abs(n.start - time) < reach)
    .sort((a, b) => Math.abs(a.start - time) - Math.abs(b.start - time))[0] ?? null;
}

$("tab").addEventListener("click", (event) => {
  if ($("fixarea").hidden) return;
  stop();
  const note = noteAt(event);
  if (!note) return select(null);
  const { start, string } = note;
  startFixing();
  select(notes.find((n) => n.start === start && n.string === string) ?? null);
});

$("tab").addEventListener("dblclick", (event) => {
  if ($("fixarea").hidden || noteAt(event)) return;
  const { string, time } = at(event);
  if (time < 0 || time > video.duration - 0.05) return;
  startFixing();
  const note = { start: +time.toFixed(3), end: +Math.min(time + 0.4, video.duration).toFixed(3), string, fret: 0 };
  notes.push(note);
  changed(); select(note);
});

$("fret").oninput = () => {
  const fret = parseInt($("fret").value, 10);
  if (selected && fret >= 0 && fret <= 19) { selected.fret = fret; changed(); }
};
$("remove").onclick = () => { notes.splice(notes.indexOf(selected), 1); changed(); select(null); };
$("done").onclick = () => select(null);
$("pop").onkeydown = (e) => { if (e.key === "Enter" && e.target === $("fret") || e.key === "Escape") { e.preventDefault(); select(null); } };

// ---------- saving ----------

function save() {
  clearTimeout(saving);
  const demo = $("demo").selectedOptions[0].demo;
  $("savefile").hidden = !!demo;                    // your own clips aren't kept by the app, so you get a file
  if (!demo) return;
  $("saved").textContent = "Saving…";
  const body = JSON.stringify(label());
  saving = setTimeout(async () => {
    try {
      await post(`/demos/${demo.file}/corrections`, body, { "Content-Type": "application/json" });
      $("saved").textContent = "Saved";
    } catch (error) { $("saved").textContent = error.message; }
  }, 400);
}
const label = () => ({ capo, checked_from: range[0], checked_until: range[1], notes: corrected });
$("savefile").onclick = () => download(JSON.stringify(label(), null, 1), `${$("title").textContent}.json`);
$("fix").onclick = () => {
  $("fixarea").hidden = !$("fixarea").hidden;
  $("fix").setAttribute("aria-expanded", !$("fixarea").hidden);
  if ($("fixarea").hidden) select(null); else $("mytab").focus();
};
