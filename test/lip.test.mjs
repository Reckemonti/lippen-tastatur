// Synthetic test of the matcher: 30 phrases, 5 takes each, with noise and speed changes.
import { prepare, buildModel, classify, selfTest, GEO_DIMS, BLEND, FEATURE_VERSION } from '../lip.js';
const D = GEO_DIMS + BLEND.length;
let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(2 * Math.PI * rnd());
const protos = Array.from({ length: 30 }, () => Array.from({ length: D }, () => ({ a: gauss(), f: 0.5 + rnd() * 2.5, p: rnd() * 6 })));
function take(c, noise = 0.6) {
  const n = 25 + Math.floor(rnd() * 30), warp = 0.7 + rnd() * 0.6;
  return Array.from({ length: n }, (_, t) => protos[c].map(q => q.a * Math.sin(q.f * Math.pow(t / n, warp) * 6 + q.p) + gauss() * noise));
}
const samples = [];
let id = 0;
for (let c = 0; c < 30; c++) for (let r = 0; r < 5; r++) samples.push({ id: id++, phraseId: 'p' + c, seq: prepare(take(c)) });
let t0 = Date.now();
const model = buildModel(samples);
console.log('build ms', Date.now() - t0, 'typical', model.typical.toFixed(3));
t0 = Date.now();
let ok = 0;
for (let c = 0; c < 30; c++) { const r = classify(model, prepare(take(c))); if (r.ranked[0].phraseId === 'p' + c) ok++; }
console.log('new takes correct', ok, '/ 30, ms per classify', ((Date.now() - t0) / 30).toFixed(1));
const st = selfTest(model, samples);
console.log('self test', st.accuracy.toFixed(3), 'confusions', st.confusions.length);
// unknown input should mostly be rejected
const unk = Array.from({ length: 40 }, () => Array.from({ length: D }, () => gauss() * 2));
console.log('random input known?', classify(model, prepare(unk)).known);
if (ok < 27 || st.accuracy < 0.9) { console.error('FAIL'); process.exit(1); }
console.log('OK, feature version', FEATURE_VERSION);
