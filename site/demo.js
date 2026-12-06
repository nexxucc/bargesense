// BargeSense in-browser demo: Silero VAD (ONNX) finds speech onset, a small CNN (ONNX) decides.
const SR = 8000, CHUNK = 256, CTX = 32, MAX_S = 30;
const ORT_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const $ = (id) => document.getElementById(id);
let vad, cnn, meta, busy = false;

async function loadModels() {
  ort.env.wasm.wasmPaths = ORT_BASE;
  ort.env.wasm.numThreads = 1;
  meta = await (await fetch("model/meta.json")).json();
  vad = await ort.InferenceSession.create("model/silero_vad.onnx");
  cnn = await ort.InferenceSession.create("model/bargesense.onnx");
}

async function decode(arrayBuffer) {
  const ctx = new OfflineAudioContext(1, SR, SR);
  const buf = await ctx.decodeAudioData(arrayBuffer);
  const out = new Float32Array(buf.length);
  for (let c = 0; c < buf.numberOfChannels; c++) {
    const d = buf.getChannelData(c);
    for (let i = 0; i < out.length; i++) out[i] += d[i] / buf.numberOfChannels;
  }
  let peak = 0;
  for (let i = 0; i < out.length; i++) { if (!isFinite(out[i])) out[i] = 0; peak = Math.max(peak, Math.abs(out[i])); }
  if (peak > 1) for (let i = 0; i < out.length; i++) out[i] /= peak;
  return out;
}

async function vadProbs(x) {
  let state = new ort.Tensor("float32", new Float32Array(2 * 128), [2, 1, 128]);
  const sr = new ort.Tensor("int64", BigInt64Array.from([BigInt(SR)]), []);
  let ctx = new Float32Array(CTX);
  const probs = [];
  for (let s = 0; s < x.length; s += CHUNK) {
    const inp = new Float32Array(CTX + CHUNK);
    inp.set(ctx);
    inp.set(x.subarray(s, Math.min(s + CHUNK, x.length)), CTX);
    const r = await vad.run({ input: new ort.Tensor("float32", inp, [1, CTX + CHUNK]), state, sr });
    probs.push(r.output.data[0]);
    state = r.stateN;
    ctx = inp.slice(inp.length - CTX);
  }
  return probs;
}

// Port of silero_vad.get_speech_timestamps_from_probs (no maximum speech length), 8 kHz.
function segments(probs, n, { minSpeechMs, minSilenceMs, padMs, threshold = 0.5 }) {
  const minSpeech = SR * minSpeechMs / 1000, minSil = SR * minSilenceMs / 1000, pad = SR * padMs / 1000;
  const neg = Math.max(threshold - 0.15, 0.01);
  const out = []; let cur = null, tempEnd = 0;
  probs.forEach((p, i) => {
    const at = CHUNK * i;
    if (p >= threshold && tempEnd) tempEnd = 0;
    if (p >= threshold && !cur) { cur = { start: at }; return; }
    if (p < neg && cur) {
      if (!tempEnd) tempEnd = at;
      if (at - tempEnd < minSil) return;
      cur.end = tempEnd;
      if (cur.end - cur.start > minSpeech) out.push(cur);
      cur = null; tempEnd = 0;
    }
  });
  if (cur && n - cur.start > minSpeech) { cur.end = n; out.push(cur); }
  out.forEach((s, i) => {
    if (i === 0) s.start = Math.max(0, Math.trunc(s.start - pad));
    if (i !== out.length - 1) {
      const gap = out[i + 1].start - s.end;
      if (gap < 2 * pad) { s.end += Math.floor(gap / 2); out[i + 1].start = Math.max(0, out[i + 1].start - Math.floor(gap / 2)); }
      else { s.end = Math.min(n, Math.trunc(s.end + pad)); out[i + 1].start = Math.max(0, Math.trunc(out[i + 1].start - pad)); }
    } else s.end = Math.min(n, Math.trunc(s.end + pad));
  });
  return out;
}

function padding(x, segs, len) {
  if (len <= 0) return new Float32Array(0);
  const keep = new Uint8Array(x.length).fill(1);
  for (const s of segs) keep.fill(0, s.start, s.end);
  const noise = []; for (let i = 0; i < x.length; i++) if (keep[i]) noise.push(x[i]);
  const out = new Float32Array(len);
  if (noise.length >= SR / 50) for (let i = 0; i < len; i++) out[i] = noise[i % noise.length];
  return out;
}

async function analyse(x) {
  const probs = await vadProbs(x);
  const base = segments(probs, x.length, { minSpeechMs: 0, minSilenceMs: 100, padMs: 0 });
  const longest = base.reduce((m, s) => Math.max(m, (s.end - s.start) * 1000 / SR), 0);
  const gate = segments(probs, x.length, { minSpeechMs: 100, minSilenceMs: 100, padMs: 30 });
  const res = { silero: base.length > 0, silero250: base.length > 0 && longest >= 250, longest, p: null };
  if (!gate.length) return res;
  const n = SR * meta.window_ms / 1000, start = gate[0].start;
  const win = new Float32Array(n);
  const part = x.subarray(start, start + n);
  win.set(part);
  if (part.length < n) win.set(padding(x, gate, n - part.length), part.length);
  const t0 = performance.now();
  const r = await cnn.run({ wave: new ort.Tensor("float32", win, [1, n]) });
  res.ms = performance.now() - t0;
  res.p = r.p_interrupt.data[0];
  res.onset = start / SR;
  return res;
}

const verdict = (stop) => stop ? ["STOP", "stop"] : ["KEEP TALKING", "keep"];
function card(id, stop, extra) {
  const [t, c] = verdict(stop);
  $(id).innerHTML = `<span class="v ${c}">${t}</span><span class="muted">${extra}</span>`;
}
function status(msg, err) { const s = $("status"); s.textContent = msg; s.className = err ? "err" : "muted"; }

async function run(arrayBuffer) {
  if (busy) return; busy = true; $("cards").hidden = true;
  try {
    status("Decoding...");
    let x;
    try { x = await decode(arrayBuffer); } catch { throw new Error("Could not read that file as audio. Try a WAV, MP3 or M4A file."); }
    if (x.length < SR * 0.1) throw new Error("That clip is too short (under 0.1 s).");
    if (x.length > SR * MAX_S) throw new Error(`That clip is ${(x.length / SR).toFixed(0)} s long; the limit is ${MAX_S} s.`);
    status("Analysing...");
    const r = await analyse(x);
    if (!r.silero) { status("No speech found in this clip.", true); return; }
    $("cards").hidden = false;
    card("c-silero", true, "any speech stops the agent");
    card("c-silero250", r.silero250, `speech lasted ${r.longest.toFixed(0)} ms (rule: at least 250 ms)`);
    if (r.p === null) { $("c-bs").innerHTML = '<span class="muted">Speech was too brief to score.</span>'; }
    else card("c-bs", r.p >= meta.threshold,
      `P(interruption) = ${r.p.toFixed(3)} (threshold ${meta.threshold.toFixed(3)}), model ${r.ms.toFixed(0)} ms, scored first ${meta.window_ms} ms from onset at ${r.onset.toFixed(2)} s`);
    status(`Clip length ${(x.length / SR).toFixed(1)} s.`);
  } catch (e) { status(e.message || String(e), true); }
  finally { busy = false; }
}

async function fromUrl(u) { run(await (await fetch(u)).arrayBuffer()); }
let rec, chunks;
async function toggleMic() {
  const b = $("mic");
  if (rec && rec.state === "recording") { rec.stop(); return; }
  try {
    const st = await navigator.mediaDevices.getUserMedia({ audio: true });
    rec = new MediaRecorder(st); chunks = [];
    rec.ondataavailable = (e) => chunks.push(e.data);
    rec.onstop = async () => { st.getTracks().forEach((t) => t.stop()); b.textContent = "Record"; run(await new Blob(chunks).arrayBuffer()); };
    rec.start(); b.textContent = "Stop recording";
    setTimeout(() => { if (rec.state === "recording") rec.stop(); }, MAX_S * 1000);
  } catch { status("Microphone not available or permission denied.", true); }
}

window.addEventListener("DOMContentLoaded", async () => {
  status("Loading models...");
  try { await loadModels(); } catch (e) { status("Could not load the models: " + e.message, true); return; }
  status("Ready.");
  document.querySelectorAll("[data-sample]").forEach((b) => b.addEventListener("click", () => fromUrl(b.dataset.sample)));
  $("file").addEventListener("change", async (e) => { const f = e.target.files[0]; if (f) run(await f.arrayBuffer()); e.target.value = ""; });
  $("mic").addEventListener("click", toggleMic);
  document.querySelectorAll("#controls button, #controls input").forEach((e) => (e.disabled = false));
  window.__ready = true;
});
