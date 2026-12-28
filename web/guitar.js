// A small synthesised guitar. Each note is a "plucked string" (Karplus-Strong):
// a short burst of noise runs around a loop. The loop's length sets the pitch,
// and each lap loses a little brightness and energy, like a real string.

const OPEN_STRINGS = [40, 45, 50, 55, 59, 64];    // MIDI notes of E A D G B e

function pluckedString(midi, sampleRate, seconds = 3) {
  const pitch = 440 * 2 ** ((midi - 69) / 12);
  const period = sampleRate / pitch;
  // averaging two samples delays the loop by half a sample; the allpass filter adds the fraction left
  let length = Math.floor(period - 0.5);
  let rest = period - 0.5 - length;
  if (rest < 0.1) { length -= 1; rest += 1; }
  const tune = (1 - rest) / (1 + rest);
  const loss = 0.001 ** (1 / (pitch * Math.max(1.2, 5 - (midi - 40) * 0.09)));

  const loop = new Float32Array(length);
  let soft = 0;
  for (let i = 0; i < length; i++) {              // a fingertip: noise with less treble
    soft += 0.45 * (Math.random() * 2 - 1 - soft);
    loop[i] = soft;
  }
  const pluckAt = Math.floor(length * 0.18);      // plucked near the sound hole
  const burst = loop.map((v, i) => v - 0.8 * loop[(i - pluckAt + length) % length]);

  const out = new Float32Array(Math.floor(sampleRate * seconds));
  let last = 0, x1 = 0, y1 = 0, energy = 0;
  for (let n = 0, i = 0; n < out.length; n++, i = (i + 1) % length) {
    const now = burst[i];
    const average = 0.5 * (now + last) * loss;
    last = now;
    const y = tune * average + x1 - tune * y1;
    x1 = average; y1 = y;
    burst[i] = y;
    out[n] = now;
    if (n < sampleRate * 0.2) energy += now * now;
  }
  const level = 0.16 / Math.sqrt(energy / (sampleRate * 0.2) + 1e-9);     // same loudness for all notes
  return out.map((v) => v * level);
}

class Guitar {
  constructor() {
    this.buffers = new Map();
    this.ringing = new Map();                     // string -> the note sounding on it
  }

  start() {                                       // browsers only allow sound after a click
    if (!this.audio) {
      this.audio = new AudioContext();
      const body = [[105, 5], [210, 4]].map(([frequency, gain]) =>    // the resonance of the wooden box
        new BiquadFilterNode(this.audio, { type: "peaking", frequency, gain, Q: 1.2 }));
      const limit = new DynamicsCompressorNode(this.audio, { threshold: -10, ratio: 8 });
      this.input = body[0];
      body[0].connect(body[1]).connect(limit).connect(this.audio.destination);
    }
    return this.audio.resume();
  }

  pluck(string, midi, when, seconds) {
    if (!this.buffers.has(midi)) {
      const samples = pluckedString(midi, this.audio.sampleRate);
      const buffer = this.audio.createBuffer(1, samples.length, this.audio.sampleRate);
      buffer.copyToChannel(samples, 0);
      this.buffers.set(midi, buffer);
    }
    this.damp(string, when);                      // one string, one note at a time
    const source = new AudioBufferSourceNode(this.audio, { buffer: this.buffers.get(midi) });
    const volume = new GainNode(this.audio, { gain: 1 });
    source.connect(volume).connect(this.input);
    source.start(when);
    volume.gain.setTargetAtTime(0, when + seconds, 0.06);
    source.stop(when + seconds + 0.5);
    this.ringing.set(string, { source, volume });
  }

  damp(string, when = this.audio?.currentTime) {
    const note = this.ringing.get(string);
    if (!note) return;
    note.volume.gain.setTargetAtTime(0, when, 0.015);
    this.ringing.delete(string);
  }

  silence() {
    for (const { source, volume } of this.ringing.values()) {
      volume.gain.cancelScheduledValues(0);
      volume.gain.setTargetAtTime(0, this.audio.currentTime, 0.01);
      source.stop(this.audio.currentTime + 0.08);
    }
    this.ringing.clear();
  }
}
