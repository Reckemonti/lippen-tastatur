// Segmenter test: synthetic mouth openness, words with short inner closures, 3 s pauses.
import { Segmenter, OPEN_IDX, GEO_DIMS, BLEND, splitWords } from '../lip.js';
const D = GEO_DIMS + BLEND.length, fps = 30;
const frame = o => { const f = new Array(D).fill(0); f[OPEN_IDX] = o; return f; };
const seg = new Segmenter(2.4);
let t = 0, units = [];
const run = (sec, fn) => { for (let i = 0; i < sec * fps; i++) { t += 1 / fps; const r = seg.push(frame(fn(i) + (Math.random() - .5) * 0.006), t); if (r.unit) units.push(r.unit.length); } };
run(2, () => 0.01);                                              // closed at start
for (let w = 0; w < 5; w++) {
  run(0.5 + w * 0.1, i => (i % 10 < 3 ? 0.01 : 0.15));          // word with short closures (like m/b/p)
  run(3, () => 0.01);                                            // 3 s pause
}
run(0.6, () => 0.12); run(1.2, () => 0.01);                      // too short pause: no unit yet
console.log('units', units.length, units);
console.log(splitWords('«Bitte» mach, weiter! Schritt 2.'));
if (units.length !== 5) { console.error('FAIL'); process.exit(1); }
console.log('OK');
