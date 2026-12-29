import { show, hide, svg } from "./tip.js";
import { SR, MAX_S, loadModels, decode, analyse } from "./model.js";

const $ = (s) => document.querySelector(s);
const calm = matchMedia("(prefers-reduced-motion:reduce)").matches;
const THRESHOLD = 0.3654184341430664, WINDOW = 0.6;
const saved = await (await fetch("samples.json")).json();
let clip = null, source = null, audio = null, frame = 0, request = 0;

function status(text, error) { const s = $("#status"); s.textContent = text; s.className = error ? "err" : ""; }

// When would each system cut the agent off? Seconds from the start of the clip, or null.
function decisions(r) {
  return {
    any: r.speech == null ? null : r.speech + 0.032,
    min: r.silero250 ? r.speech + 0.25 : null,
    bs: r.p != null && r.p >= THRESHOLD ? r.onset + WINDOW : null,
  };
}

function bars(canvas, heights, colour) {
  const box = canvas.getBoundingClientRect(), k = devicePixelRatio || 1;
  canvas.width = box.width * k; canvas.height = box.height * k;
  const c = canvas.getContext("2d"); c.scale(k, k);
  const n = Math.floor(box.width / 5);
  for (let i = 0; i < n; i++) {
    const t = i / n, h = Math.max(2, heights(t) * box.height);
    c.fillStyle = colour(t); c.fillRect(i * 5, (box.height - h) / 2, 3, h);
  }
  return { c, w: box.width, h: box.height };
}
// A drawn agent voice, the same shape every time.
const voice = (s) => 0.16 + 0.5 * Math.abs(Math.sin(s * 9.1) * Math.sin(s * 23.7 + 1) * Math.cos(s * 2.3)) + 0.14 * Math.abs(Math.sin(s * 61));

function draw(now = Infinity) {
  if (!clip) return;
  const { x, r, span } = clip, peak = clip.peak || 1;
  const head = (d) => { if (now < span) { d.c.fillStyle = "#ebe8f2"; d.c.fillRect(now / span * d.w, 0, 1.5, d.h); } };
  head(bars($("#w-caller"), (t) => {
    const a = Math.floor(t * span * SR), b = a + Math.ceil(span * SR / 180); let m = 0;
    for (let i = a; i < b && i < x.length; i++) m = Math.max(m, Math.abs(x[i]));
    return m / peak * 0.95;
  }, (t) => (t * span <= now ? "#ebe8f2" : "#5b5568")));
  const stop = decisions(r);
  for (const k of ["any", "min", "bs"]) {
    const at = stop[k], colour = k === "bs" ? "#9b82ff" : "#8d86a0";
    const d = bars($(`#w-${k}`), (t) => (at != null && t * span > at ? 0 : voice(t * span)), (t) => {
      const s = t * span;
      return at != null && s > at ? "#2f2a3a" : s <= now ? colour : "#4a4458";
    });
    if (at != null && now >= at) { d.c.fillStyle = "#e5695e"; d.c.fillRect(at / span * d.w, 2, 2.5, d.h - 4); }
    head(d);
    verdict(k, at, now);
  }
}

function verdict(k, at, now) {
  const o = $(`#o-${k}`), after = k === "bs" ? clip.r.onset + WINDOW : at ?? clip.r.speech + 0.25;
  o.className = ""; o.replaceChildren();
  if (clip.r.p == null && k === "bs") { o.textContent = "Too short to score"; return; }
  if (now < after) { o.textContent = "Agent talking"; return; }
  const stops = at != null, b = document.createElement("b");
  b.textContent = stops ? "Stops" : "Keeps talking"; o.append(b);
  let detail = stops ? `at ${at.toFixed(2)} s` : "";
  if (clip.label) {
    const right = stops === (clip.label === "interruption");
    o.className = right ? "good" : "bad";
    detail = `${right ? "Right call" : stops ? "Cut itself off" : "Talked over the caller"}${stops ? `, ${at.toFixed(2)} s` : ""}`;
  }
  o.append(detail);
}

function setClip(x, r, label) {
  let peak = 0; for (const v of x) peak = Math.max(peak, Math.abs(v));
  clip = { x, r, label, peak, span: Math.max(x.length / SR, (r.onset ?? 0) + WINDOW) + 0.25 };
  $("#cliplen").textContent = `${(x.length / SR).toFixed(2)} s of audio`;
  const score = r.p == null ? "The speech was too short for BargeSense to score." : `BargeSense gives this a ${(r.p * 100).toFixed(0)}% chance of being an interruption. It stops the agent at ${(THRESHOLD * 100).toFixed(0)}% or more.`;
  status(score); draw();
}

function silence() { cancelAnimationFrame(frame); if (source) { source.onended = null; source.stop(); source = null; } $("#play").textContent = "Play the clip"; }

async function play() {
  if (source) { silence(); draw(); return; }
  audio ??= new AudioContext(); await audio.resume();
  const buf = audio.createBuffer(1, clip.x.length, SR); buf.copyToChannel(clip.x, 0);
  source = audio.createBufferSource(); source.buffer = buf; source.connect(audio.destination);
  const t0 = audio.currentTime, me = source; source.start(); $("#play").textContent = "Stop";
  source.onended = () => {};
  const step = () => {
    if (source !== me) return;
    const t = audio.currentTime - t0;
    if (t >= clip.span) { source = null; $("#play").textContent = "Play again"; draw(); return; }
    if (!calm) draw(t);
    frame = requestAnimationFrame(step);
  };
  step();
}
$("#play").onclick = play;

const picks = [];
const press = (b) => picks.forEach((p) => p.setAttribute("aria-pressed", p === b));
async function sample(name, b, sound) {
  const id = ++request; silence(); press(b);
  try {
    const x = await decode(await (await fetch(`samples/${name}.wav`)).arrayBuffer());
    if (id !== request) return;
    setClip(x, saved[name], name.split("_")[0]);
    if (sound) play();
  } catch { if (id === request) status("Could not load that clip. Check your connection and try again.", true); }
}
for (const [kind, box] of [["backchannel", "#back"], ["interruption", "#intr"]]) for (const i of [1, 2, 3]) {
  const b = document.createElement("button"); b.textContent = `Clip ${i}`; b.onclick = () => sample(`${kind}_${i}`, b, true);
  $(box).append(b); picks.push(b);
}

async function score(getAudio) {
  const id = ++request; silence(); press(null); status("Loading the model, about 14 MB the first time…");
  try {
    const [data] = await Promise.all([getAudio(), loadModels().catch(() => { throw new Error("Could not load the model. Check your connection and try again."); })]);
    if (id !== request) return;
    let x; try { x = await decode(data); } catch { throw new Error("Could not read that file as audio. Try a WAV, MP3 or M4A file."); }
    if (x.length < SR * 0.1) throw new Error("That clip is too short. It needs at least 0.1 s of audio.");
    if (x.length > SR * MAX_S) throw new Error(`That clip is ${Math.round(x.length / SR)} s long. The limit is ${MAX_S} s.`);
    status("Listening…");
    const r = await analyse(x);
    if (id !== request) return;
    if (!r.silero) throw new Error("No speech found in that clip.");
    setClip(x, r, null);
  } catch (e) { if (id === request) { status(e.message, true); press(null); } }
}
$("#file").onchange = (e) => { const f = e.target.files[0]; if (f) score(() => f.arrayBuffer()); e.target.value = ""; };

let rec = null;
$("#mic").onclick = async () => {
  if (rec) { rec.stop(); return; }
  silence();
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); } catch { status("The microphone isn't available, or permission was denied.", true); return; }
  const parts = []; rec = new MediaRecorder(stream);
  rec.ondataavailable = (e) => parts.push(e.data);
  rec.onstop = () => { stream.getTracks().forEach((t) => t.stop()); rec = null; $("#mic").textContent = "Record"; score(() => new Blob(parts).arrayBuffer()); };
  rec.start(); $("#mic").textContent = "Stop recording"; status("Recording. Say something like \"haan\" or \"ek minute\", then stop.");
  const mine = rec; setTimeout(() => { if (rec === mine) rec.stop(); }, (MAX_S - 1) * 1000);
};
addEventListener("resize", () => { if (!source) draw(); });
sample("backchannel_2", picks[1]);

// Results: name, wait in ms, false-stop rate, missed-interruption rate, F1, kind, label offset.
const rows = [
  ["Any speech", 32, 1, 0, 0.714, "v", -12, -14, "end"], ["250 ms of speech", 250, 0.955, 0, 0.724, "v", -12, 24, "end"],
  ["500 ms of speech", 500, 0.382, 0.034, 0.851, "v", 12, 4], ["700 ms of speech", 700, 0.162, 0.101, 0.887, "v", 12, -4],
  ["Loudness rule", 352, 0.128, 0.527, 0.6, "o", 12, 4], ["Speech length only", 600, 0.309, 0.096, 0.841, "o", 12, 4],
  ["BargeSense", 400, 0.156, 0.078, 0.901, "b"], ["BargeSense", 500, 0.17, 0.07, 0.9, "b"], ["BargeSense, final", 600, 0.193, 0.044, 0.906, "b", 12, 14],
];
const g = $("#plot"), X = (v) => 64 + v * 960, Y = (v) => 340 - v / 0.6 * 320, pct = (v) => `${(v * 100).toFixed(1)}%`;
for (const v of [0, 0.2, 0.4, 0.6]) { svg("line", { x1: 64, x2: 1024, y1: Y(v), y2: Y(v), stroke: "#27232f" }, g); svg("text", { x: 54, y: Y(v) + 4, "text-anchor": "end" }, g, `${v * 100}%`); }
for (const v of [0, 0.25, 0.5, 0.75, 1]) svg("text", { x: X(v), y: 362, "text-anchor": "middle" }, g, `${v * 100}%`);
svg("text", { x: 544, y: 388, "text-anchor": "middle" }, g, "Backchannels that stop the agent"); svg("text", { x: 64, y: 8 }, g, "Interruptions missed");
for (const [n, ms, f, m, f1, k, dx, dy, anchor] of rows) {
  const c = svg("circle", { cx: X(f), cy: Y(m), r: k === "b" ? 7 : 6, fill: { b: "#9b82ff", v: "#c98500", o: "#7d778c" }[k], stroke: "#121017", "stroke-width": 2 }, g);
  if (dx) svg("text", { x: X(f) + dx, y: Y(m) + dy, "text-anchor": anchor || "start", style: `font-size:13px${k === "b" ? ";fill:#ebe8f2" : ""}` }, g, n);
  c.onpointermove = (e) => show(e.clientX, e.clientY, `${n}, ${ms} ms`, [`Stops for ${pct(f)} of backchannels`, `Misses ${pct(m)} of interruptions`]); c.onpointerleave = hide;
}
const T = $("#table");
[["System", "Decides after", "False stops", "Missed interruptions", "F1"], ...rows.map((r) => [r[0], `${r[1]} ms`, pct(r[2]), pct(r[3]), r[4].toFixed(3)])].forEach((r, i) => {
  const tr = T.insertRow(); if (r[0].startsWith("BargeSense")) tr.className = "us";
  r.forEach((v) => { const d = document.createElement(i ? "td" : "th"); d.textContent = v; tr.append(d); });
});
