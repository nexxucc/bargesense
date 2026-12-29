// Silero VAD finds where speech starts, then a small CNN decides. Both are ONNX models run in the browser.
export const SR = 8000, MAX_S = 30;
const CHUNK = 256, CTX = 32;
let ort, vad, cnn, meta, loading;

export function loadModels() {
  loading ??= (async () => {
    ort = await import("./ort/ort.wasm.min.mjs");
    ort.env.wasm.wasmPaths = new URL("./ort/", import.meta.url).href;
    ort.env.wasm.numThreads = 1;
    [meta, vad, cnn] = await Promise.all([
      fetch("model/meta.json").then((r) => r.json()),
      ort.InferenceSession.create("model/silero_vad.onnx"),
      ort.InferenceSession.create("model/bargesense.onnx"),
    ]);
  })();
  loading.catch(() => { loading = undefined; });
  return loading;
}

export async function decode(arrayBuffer) {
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

export async function analyse(x) {
  const probs = await vadProbs(x);
  const base = segments(probs, x.length, { minSpeechMs: 0, minSilenceMs: 100, padMs: 0 });
  const longest = base.reduce((m, s) => Math.max(m, (s.end - s.start) * 1000 / SR), 0);
  const gate = segments(probs, x.length, { minSpeechMs: 100, minSilenceMs: 100, padMs: 30 });
  const res = { probs, speech: base.length ? base[0].start / SR : null, silero: base.length > 0, silero250: base.length > 0 && longest >= 250, longest, p: null };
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
