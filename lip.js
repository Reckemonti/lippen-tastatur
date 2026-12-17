// Lip features and phrase matching. Pure functions, no DOM: also runs in Node for tests.

export const FEATURE_VERSION = 1;
export const SEQ_LEN = 40;

// MediaPipe face mesh indices
const OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146];
const INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95];
export const LIP_OUTER = OUTER;
export const LIP_INNER = INNER;
const GEO_OUTER = [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91];
const GEO_INNER = [78, 81, 13, 311, 308, 402, 14, 178];
const EYE_L = 33, EYE_R = 263;

export const BLEND = [
  'jawOpen', 'jawForward', 'jawLeft', 'jawRight', 'mouthClose', 'mouthFunnel', 'mouthPucker',
  'mouthLeft', 'mouthRight', 'mouthSmileLeft', 'mouthSmileRight', 'mouthFrownLeft', 'mouthFrownRight',
  'mouthDimpleLeft', 'mouthDimpleRight', 'mouthStretchLeft', 'mouthStretchRight', 'mouthRollLower',
  'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper', 'mouthPressLeft', 'mouthPressRight',
  'mouthLowerDownLeft', 'mouthLowerDownRight', 'mouthUpperUpLeft', 'mouthUpperUpRight', 'cheekPuff'
];

// One frame -> feature vector. lm: 478 landmarks {x,y}, aspect: video width/height,
// blend: map name -> score (may be empty).
export function frameFeatures(lm, aspect, blend) {
  const P = i => [lm[i].x * aspect, lm[i].y];
  const [lx, ly] = P(EYE_L), [rx, ry] = P(EYE_R);
  const scale = Math.hypot(rx - lx, ry - ly) || 1;
  const ang = Math.atan2(ry - ly, rx - lx);
  const c = Math.cos(-ang), s = Math.sin(-ang);
  let cx = 0, cy = 0;
  for (const i of OUTER) { const [x, y] = P(i); cx += x; cy += y; }
  cx /= OUTER.length; cy /= OUTER.length;
  const out = [];
  for (const i of [...GEO_OUTER, ...GEO_INNER]) {
    const [x, y] = P(i);
    const dx = (x - cx) / scale, dy = (y - cy) / scale;
    out.push(dx * c - dy * s, dx * s + dy * c);
  }
  // mouth opening and width, explicit
  const d = (a, b) => { const [x1, y1] = P(a), [x2, y2] = P(b); return Math.hypot(x2 - x1, y2 - y1) / scale; };
  out.push(d(13, 14), d(78, 308), d(0, 17), d(61, 291));
  for (const n of BLEND) out.push(blend && blend[n] != null ? blend[n] : 0);
  return out;
}

export const GEO_DIMS = (GEO_OUTER.length + GEO_INNER.length) * 2 + 4;

// Movement between two frames (geometry part only), for automatic start/stop.
export function activity(a, b) {
  let s = 0;
  for (let i = 0; i < GEO_DIMS; i++) { const d = a[i] - b[i]; s += d * d; }
  return Math.sqrt(s);
}

// Smooth (window 3) and resample a frame list to SEQ_LEN frames.
export function prepare(frames, len = SEQ_LEN) {
  const n = frames.length, D = frames[0].length;
  const sm = frames.map((f, t) => {
    const a = frames[Math.max(0, t - 1)], b = frames[Math.min(n - 1, t + 1)];
    return f.map((v, k) => (a[k] + 2 * v + b[k]) / 4);
  });
  const out = [];
  for (let i = 0; i < len; i++) {
    const p = n === 1 ? 0 : (i * (n - 1)) / (len - 1);
    const j = Math.floor(p), w = p - j, f0 = sm[j], f1 = sm[Math.min(n - 1, j + 1)];
    const r = new Array(D);
    for (let k = 0; k < D; k++) r[k] = Math.round((f0[k] * (1 - w) + f1[k] * w) * 1e4) / 1e4;
    out.push(r);
  }
  return out;
}

// Per-dimension mean and std over all frames of all samples.
export function stats(seqs) {
  const D = seqs[0][0].length, mean = new Array(D).fill(0), sd = new Array(D).fill(0);
  let n = 0;
  for (const q of seqs) for (const f of q) { n++; for (let k = 0; k < D; k++) mean[k] += f[k]; }
  for (let k = 0; k < D; k++) mean[k] /= n;
  for (const q of seqs) for (const f of q) for (let k = 0; k < D; k++) sd[k] += (f[k] - mean[k]) ** 2;
  // geometry and blendshapes get equal total weight
  const geoW = 1 / Math.sqrt(GEO_DIMS), blW = 1 / Math.sqrt(Math.max(1, D - GEO_DIMS));
  const w = new Array(D);
  for (let k = 0; k < D; k++) {
    sd[k] = Math.sqrt(sd[k] / n) + 1e-3;
    w[k] = (k < GEO_DIMS ? geoW : blW) / sd[k];
  }
  return { mean, w };
}

export function normalize(seq, st) {
  return seq.map(f => f.map((v, k) => (v - st.mean[k]) * st.w[k]));
}

// Dynamic time warping with a band, distance per step.
export function dtw(a, b, band = Math.ceil(SEQ_LEN * 0.3)) {
  const n = a.length, m = b.length, INF = 1e18;
  let prev = new Float64Array(m + 1).fill(INF), cur = new Float64Array(m + 1).fill(INF);
  prev[0] = 0;
  for (let i = 1; i <= n; i++) {
    cur.fill(INF);
    const lo = Math.max(1, i - band), hi = Math.min(m, i + band);
    const ai = a[i - 1];
    for (let j = lo; j <= hi; j++) {
      const bj = b[j - 1];
      let s = 0;
      for (let k = 0; k < ai.length; k++) { const d = ai[k] - bj[k]; s += d * d; }
      cur[j] = Math.sqrt(s) + Math.min(prev[j], cur[j - 1], prev[j - 1]);
    }
    [prev, cur] = [cur, prev];
  }
  return prev[m] / (n + m);
}

// Build a matcher from samples [{phraseId, seq}] (seq already prepared).
export function buildModel(samples) {
  if (!samples.length) return null;
  const st = stats(samples.map(s => s.seq));
  const items = samples.map(s => ({ phraseId: s.phraseId, z: normalize(s.seq, st), id: s.id }));
  // typical distance between two takes of the same phrase, for rejecting unknown input
  const within = [];
  for (const it of items) {
    let best = Infinity;
    for (const o of items) if (o !== it && o.phraseId === it.phraseId) best = Math.min(best, dtw(it.z, o.z));
    if (best < Infinity) within.push(best);
  }
  within.sort((x, y) => x - y);
  const typical = within.length ? within[Math.floor(within.length / 2)] : null;
  return { st, items, typical };
}

// Rank phrases for one prepared sequence. skipId leaves one sample out (for self tests).
export function classify(model, seq, skipId) {
  const z = normalize(seq, model.st);
  const best = new Map();
  for (const it of model.items) {
    if (it.id != null && it.id === skipId) continue;
    const d = dtw(z, it.z);
    const l = best.get(it.phraseId) || [];
    l.push(d);
    best.set(it.phraseId, l);
  }
  const ranked = [...best.entries()].map(([phraseId, l]) => {
    l.sort((x, y) => x - y);
    // mean of the two closest takes: one lucky take alone does not win
    const d = l.length > 1 ? (l[0] + l[1]) / 2 : l[0];
    return { phraseId, d };
  }).sort((x, y) => x.d - y.d);
  if (!ranked.length) return { ranked, confidence: 0, known: false };
  const d1 = ranked[0].d, d2 = ranked[1] ? ranked[1].d : d1 * 2;
  const margin = d2 > 0 ? 1 - d1 / d2 : 0;
  const known = model.typical == null ? true : d1 < model.typical * 2.2;
  const confidence = Math.max(0, Math.min(1, known ? 0.35 + margin * 2.5 : margin));
  return { ranked, confidence, known };
}

// Leave-one-out test over all samples: accuracy and the worst confusions.
export function selfTest(model, samples) {
  let ok = 0, n = 0;
  const conf = new Map();
  for (const s of samples) {
    const others = samples.filter(o => o.phraseId === s.phraseId && o.id !== s.id).length;
    if (!others) continue;
    const r = classify(model, s.seq, s.id);
    n++;
    if (r.ranked[0] && r.ranked[0].phraseId === s.phraseId) ok++;
    else if (r.ranked[0]) {
      const k = s.phraseId + '>' + r.ranked[0].phraseId;
      conf.set(k, (conf.get(k) || 0) + 1);
    }
  }
  const confusions = [...conf.entries()].sort((a, b) => b[1] - a[1])
    .map(([k, c]) => { const [from, to] = k.split('>'); return { from, to, count: c }; });
  return { accuracy: n ? ok / n : null, tested: n, confusions };
}

// ---------- word splitting by closed lips ----------
// Index of the inner lip gap (13-14) in a feature vector.
export const OPEN_IDX = GEO_DIMS - 4;

// Streaming splitter: a unit (word or phrase) ends when the lips stay closed
// for minPause seconds. Short closures inside a word (m, b, p) do not split.
export class Segmenter {
  constructor(minPause = 2.4) {
    this.minPause = minPause;
    this.reset();
  }
  reset() {
    this.hist = [];        // recent openness values, for the adaptive threshold
    this.inWord = false;
    this.frames = [];      // frames of the current unit
    this.lastOpen = -1;    // index in frames of the last open frame
    this.closedSince = null;
    this.openRun = 0;
    this.pre = [];         // frames just before a unit starts
    this.wordStart = 0;
  }
  threshold() {
    const h = [...this.hist].sort((a, b) => a - b);
    if (h.length < 15) return 0.03;
    const lo = h[Math.floor(h.length * 0.1)], hi = h[Math.floor(h.length * 0.95)];
    return lo + Math.max(0.02, 0.3 * (hi - lo));
  }
  // f: feature vector or null (no face), t: seconds. Returns {open, closedFor, inWord, unit?, error?}
  push(f, t) {
    if (!f) {
      const was = this.inWord;
      if (was) this.reset();
      return { open: false, closedFor: 0, inWord: false, error: was ? 'face' : null };
    }
    const o = f[OPEN_IDX];
    this.hist.push(o); if (this.hist.length > 300) this.hist.shift();
    const open = o > this.threshold();
    let unit = null;
    if (open) { this.openRun++; this.closedSince = null; } else { this.openRun = 0; if (this.closedSince == null) this.closedSince = t; }
    const closedFor = this.closedSince == null ? 0 : t - this.closedSince;
    if (!this.inWord) {
      this.pre.push(f); if (this.pre.length > 4) this.pre.shift();
      if (this.openRun >= 2) {
        this.inWord = true; this.wordStart = t;
        this.frames = [...this.pre]; this.lastOpen = this.frames.length - 1;
      }
    } else {
      this.frames.push(f);
      if (open) this.lastOpen = this.frames.length - 1;
      const tooLong = t - this.wordStart > 6;
      if (closedFor >= this.minPause || tooLong) {
        const frames = this.frames.slice(0, Math.min(this.frames.length, this.lastOpen + 4));
        this.inWord = false; this.frames = []; this.pre = [];
        unit = frames.length >= 6 ? frames : null;
      }
    }
    return { open, closedFor, inWord: this.inWord, unit };
  }
}

// Split a training text into words: punctuation removed, first spelling kept.
export function splitWords(text) {
  return String(text).split(/\s+/).map(w => w.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, '')).filter(Boolean);
}
