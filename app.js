import { FEATURE_VERSION, frameFeatures, activity, prepare, buildModel, classify, selfTest, LIP_OUTER, LIP_INNER, BLEND } from './lip.js';
import { STARTLISTE, ACTIONS } from './startliste.js';

const VERSION = '0.1.0';
const MP = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 7);

// ---------- storage (IndexedDB, key-value) ----------
const db = {
  h: null,
  open() {
    return this.h || (this.h = new Promise((res, rej) => {
      const r = indexedDB.open('lippen-tastatur', 1);
      r.onupgradeneeded = () => r.result.createObjectStore('kv');
      r.onsuccess = () => res(r.result);
      r.onerror = () => rej(r.error);
    }));
  },
  async get(k) {
    try {
      const d = await this.open();
      return await new Promise((res, rej) => { const q = d.transaction('kv').objectStore('kv').get(k); q.onsuccess = () => res(q.result); q.onerror = () => rej(q.error); });
    } catch { return undefined; }
  },
  async set(k, v) {
    try {
      const d = await this.open();
      await new Promise((res, rej) => { const t = d.transaction('kv', 'readwrite'); t.objectStore('kv').put(v, k); t.oncomplete = res; t.onerror = () => rej(t.error); });
    } catch (e) { toast('Speichern ging nicht: ' + e.message); }
  }
};

// ---------- state ----------
const S = {
  phrases: [], samples: [],
  settings: { mode: 'hold', perPhrase: 5, autoCopy: true, addSpace: true },
  model: null, dirty: true,
  inserted: [],          // undo stack of inserted strings
  last: null,            // last recognition {seq, insertedIndex}
  train: null            // {queue:[ids], cur:id}
};

const fresh = () => STARTLISTE.map(p => ({ id: uid(), say: p.say, text: p.text || '', action: p.action || '' }));

async function load() {
  S.phrases = (await db.get('phrases')) || fresh();
  const all = (await db.get('samples')) || [];
  S.samples = all.filter(s => s.v === FEATURE_VERSION);
  if (all.length !== S.samples.length) toast('Alte Aufnahmen passen nicht zu dieser Version und wurden entfernt. Bitte neu einlernen.');
  Object.assign(S.settings, (await db.get('settings')) || {});
  const ids = new Set(S.phrases.map(p => p.id));
  S.samples = S.samples.filter(s => ids.has(s.phraseId));
}
const savePhrases = () => db.set('phrases', S.phrases);
const saveSamples = () => { S.dirty = true; return db.set('samples', S.samples); };
const saveSettings = () => db.set('settings', S.settings);

function model() {
  if (S.dirty) { S.model = buildModel(S.samples); S.dirty = false; }
  return S.model;
}
const count = id => S.samples.filter(s => s.phraseId === id).length;
const phrase = id => S.phrases.find(p => p.id === id);

// ---------- camera and face tracking ----------
let landmarker = null, video = $('video'), cv = $('overlay'), ctx = cv.getContext('2d');
let running = false, lastTime = -1, wake = null;

async function startCamera() {
  const msg = $('camText'), btn = $('startCam');
  btn.disabled = true;
  try {
    msg.textContent = 'Kamera wird geöffnet …';
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    video.srcObject = stream;
    await video.play();
    msg.textContent = 'Lippen-Erkennung wird geladen (einmalig etwa 10 MB) …';
    if (!landmarker) landmarker = await loadLandmarker();
    $('camMsg').hidden = true;
    $('hold').disabled = false;
    running = true;
    try { wake = await navigator.wakeLock?.request('screen'); } catch {}
    requestAnimationFrame(loop);
    updateHint();
  } catch (e) {
    btn.disabled = false;
    msg.textContent = e.name === 'NotAllowedError'
      ? 'Kein Zugriff auf die Kamera. Erlaube die Kamera in den Browser-Einstellungen für diese Seite und tippe nochmals.'
      : 'Start ging nicht: ' + (e.message || e.name);
  }
}

async function loadLandmarker() {
  const { FilesetResolver, FaceLandmarker } = await import(MP + '/vision_bundle.mjs');
  const files = await FilesetResolver.forVisionTasks(MP + '/wasm');
  const opts = d => ({ baseOptions: { modelAssetPath: MODEL, delegate: d }, runningMode: 'VIDEO', numFaces: 1, outputFaceBlendshapes: true });
  try { return await FaceLandmarker.createFromOptions(files, opts('GPU')); }
  catch { return await FaceLandmarker.createFromOptions(files, opts('CPU')); }
}

document.addEventListener('visibilitychange', async () => {
  if (document.visibilityState === 'visible' && running && !wake) { try { wake = await navigator.wakeLock?.request('screen'); } catch {} }
  if (document.visibilityState === 'hidden') wake = null;
});

function loop() {
  if (!running) return;
  if (video.readyState >= 2 && video.currentTime !== lastTime) {
    lastTime = video.currentTime;
    let res = null;
    try { res = landmarker.detectForVideo(video, performance.now()); } catch {}
    const lm = res && res.faceLandmarks && res.faceLandmarks[0];
    draw(lm);
    let f = null;
    if (lm) {
      const blend = {};
      const cats = res.faceBlendshapes && res.faceBlendshapes[0] ? res.faceBlendshapes[0].categories : [];
      for (const c of cats) blend[c.categoryName] = c.score;
      f = frameFeatures(lm, video.videoWidth / video.videoHeight, blend);
    }
    if (!(S.settings.mode === 'auto' && autoPaused)) onFrame(f);
  }
  requestAnimationFrame(loop);
}

function draw(lm) {
  const w = video.videoWidth, h = video.videoHeight;
  if (cv.width !== w) { cv.width = w; cv.height = h; }
  ctx.clearRect(0, 0, w, h);
  if (!lm) return;
  const line = (ids, col, wd) => {
    ctx.beginPath();
    ids.forEach((i, k) => { const x = lm[i].x * w, y = lm[i].y * h; k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.closePath(); ctx.strokeStyle = col; ctx.lineWidth = wd; ctx.stroke();
  };
  const col = rec.on ? '#ff3b52' : '#ffd8de';
  line(LIP_OUTER, col, 3);
  line(LIP_INNER, col, 2);
}

// ---------- recording ----------
const rec = { on: false, frames: [], missing: 0, pre: [], prev: null, noise: 0.006, act: 0, above: 0, below: 0, started: 0 };

function setState(text, cls) {
  const el = $('state');
  el.hidden = !text; el.textContent = text || ''; el.className = 'state ' + (cls || '');
}

function startRec() {
  if (rec.on || !running) return;
  rec.on = true; rec.frames = [...rec.pre]; rec.missing = 0; rec.started = performance.now();
  $('hold').classList.add('on');
  setState('Aufnahme läuft', 'rec');
}

function stopRec() {
  if (!rec.on) return;
  rec.on = false;
  $('hold').classList.remove('on');
  setState('');
  let frames = rec.frames;
  if (S.settings.mode === 'auto') frames = frames.slice(0, Math.max(0, frames.length - 14));
  const total = frames.length + rec.missing;
  if (rec.missing > total * 0.3) return toast('Gesicht war nicht gut sichtbar. Bitte nochmals.');
  if (frames.length < 8) return toast('Zu kurz. Halte länger und sprich deutlich.');
  handleSample(prepare(frames));
}

function onFrame(f) {
  if (!f) {
    if (rec.on) rec.missing++;
    rec.prev = null;
    if (!rec.on) setState('Kein Gesicht im Bild', 'warn');
    return;
  }
  if (!rec.on && $('state').classList.contains('warn')) setState('');
  if (rec.on) {
    rec.frames.push(f);
    if (performance.now() - rec.started > 7000) stopRec();
  }
  if (S.settings.mode === 'auto' && rec.prev) {
    const a = activity(f, rec.prev);
    rec.act = rec.act * 0.5 + a * 0.5;
    const thr = Math.max(rec.noise * 2.5, 0.012);
    if (!rec.on) {
      rec.noise = rec.noise * 0.97 + Math.min(a, thr) * 0.03;
      rec.pre.push(f); if (rec.pre.length > 6) rec.pre.shift();
      rec.above = rec.act > thr ? rec.above + 1 : 0;
      if (rec.above >= 3) { rec.below = 0; startRec(); }
    } else {
      rec.below = rec.act < thr * 0.7 ? rec.below + 1 : 0;
      if (rec.below >= 20) stopRec();
    }
  } else if (!rec.on) { rec.pre = []; }
  rec.prev = f;
}

function handleSample(seq) {
  if (S.train && S.train.cur) return addTrainSample(seq);
  recognize(seq);
}

// ---------- recognition ----------
function recognize(seq) {
  const m = model();
  if (!m || new Set(S.samples.map(s => s.phraseId)).size < 2) {
    showResult(null);
    return toast('Lerne zuerst mindestens zwei Sätze ein (Reiter «Einlernen»).');
  }
  const r = classify(m, seq);
  const top = r.ranked[0];
  const sure = r.known && r.confidence >= 0.4;
  S.last = { seq, ranked: r.ranked.slice(0, 4), applied: null };
  if (sure) apply(top.phraseId);
  showResult(r, sure);
}

function apply(id) {
  const p = phrase(id);
  if (!p) return;
  if (p.action === 'undo') return undo();
  if (p.action === 'copy') return copy();
  let t = p.action === 'newline' ? '\n' : (p.text || p.say);
  const out = $('out');
  if (p.action !== 'newline' && S.settings.addSpace && out.value && !/\s$/.test(out.value)) t = ' ' + t;
  out.value += t;
  S.inserted.push(t);
  if (S.last) S.last.applied = { id, len: t.length };
  if (S.settings.autoCopy) copy(true);
}

function correct(id) {
  const L = S.last;
  if (!L) return;
  // undo the wrong insertion, apply the right one, keep the take as a new sample
  if (L.applied && L.applied.id !== id) {
    const p = phrase(L.applied.id);
    if (p && !p.action) undo(true);
  }
  if (!L.applied || L.applied.id !== id) apply(id);
  S.samples.push({ id: uid(), phraseId: id, seq: L.seq, v: FEATURE_VERSION, t: Date.now() });
  saveSamples();
  toast('Danke, gelernt: «' + phrase(id).say + '»');
  S.last = null;
  showResult(null);
  renderPhrases();
}

function showResult(r, sure) {
  const el = $('result');
  if (!r) { el.innerHTML = ''; return; }
  const top = r.ranked[0], p = phrase(top.phraseId);
  const pct = Math.round(r.confidence * 100);
  const label = q => q.action ? ACTIONS[q.action] : (q.text || q.say);
  const alts = S.last.ranked.filter(x => !sure || x.phraseId !== top.phraseId).slice(0, 3)
    .map(x => { const q = phrase(x.phraseId); return q ? `<button data-fix="${esc(q.id)}">${esc(q.say)}</button>` : ''; }).join('');
  el.innerHTML = sure
    ? `<div class="hit"><span class="say">${esc(p.say)}</span><span class="small">${esc(label(p))}</span>
        <span class="meter" title="Sicherheit ${pct} %"><span style="width:${pct}%"></span></span></div>
       <p class="small">Falsch? Tippe das Richtige an, dann lernt die App dazu:</p><div class="row alts">${alts}</div>`
    : `<div class="hit unsure"><span class="say">Nicht sicher erkannt</span><span class="small">Meintest du …</span></div>
       <div class="row alts">${alts}</div>`;
}

$('result').addEventListener('click', e => { const b = e.target.closest('[data-fix]'); if (b) correct(b.dataset.fix); });

function undo(silent) {
  const t = S.inserted.pop();
  const out = $('out');
  if (t != null && out.value.endsWith(t)) out.value = out.value.slice(0, -t.length);
  else if (!silent) out.value = out.value.replace(/\s*\S+\s*$/, '');
}

async function copy(auto) {
  const t = $('out').value;
  if (!t) return;
  try { await navigator.clipboard.writeText(t); if (!auto) toast('Kopiert. Jetzt im Chat einfügen.'); }
  catch {
    const out = $('out'); out.select();
    try { document.execCommand('copy'); if (!auto) toast('Kopiert.'); }
    catch { if (!auto) toast('Kopieren ging nicht. Text markieren und von Hand kopieren.'); }
  }
}

$('copy').onclick = () => copy();
$('undo').onclick = () => undo();
$('clear').onclick = () => { $('out').value = ''; S.inserted = []; showResult(null); };

// ---------- hold button and keyboard ----------
const hold = $('hold');
hold.addEventListener('pointerdown', e => { e.preventDefault(); hold.setPointerCapture(e.pointerId); if (S.settings.mode === 'hold') startRec(); else toggleAuto(); });
hold.addEventListener('pointerup', () => { if (S.settings.mode === 'hold') stopRec(); });
hold.addEventListener('pointercancel', () => { if (S.settings.mode === 'hold') stopRec(); });
hold.addEventListener('contextmenu', e => e.preventDefault());
const typing = () => /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName);
addEventListener('keydown', e => { if (e.code === 'Space' && !typing() && !e.repeat && S.settings.mode === 'hold') { e.preventDefault(); startRec(); } });
addEventListener('keyup', e => { if (e.code === 'Space' && !typing() && S.settings.mode === 'hold') { e.preventDefault(); stopRec(); } });

// in auto mode the button pauses and resumes listening
let autoPaused = false;
function toggleAuto() {
  autoPaused = !autoPaused;
  if (autoPaused && rec.on) { rec.on = false; setState(''); }
  updateHint();
}
function updateHint() {
  const auto = S.settings.mode === 'auto';
  hold.textContent = auto ? (autoPaused ? 'Zuhören fortsetzen' : 'Zuhören pausieren') : 'Halten und lautlos sprechen';
  const trained = new Set(S.samples.map(s => s.phraseId)).size;
  $('hintSpeak').textContent = trained < 2
    ? 'Noch nichts eingelernt. Wechsle zu «Einlernen» und nimm jeden Satz ein paar Mal auf.'
    : (auto ? 'Sprich einfach lautlos. Die Aufnahme startet und stoppt von selbst.' : 'Halte den Knopf (am PC die Leertaste), sprich den Satz lautlos, dann loslassen.') + ` ${trained} Sätze eingelernt.`;
}

// ---------- training ----------
function startTraining(ids) {
  const need = S.settings.perPhrase;
  const queue = ids.filter(id => count(id) < need);
  if (!queue.length) return toast('Alle gewählten Sätze haben schon genug Aufnahmen.');
  if (!running) toast('Starte zuerst oben die Kamera.');
  S.train = { queue, cur: queue[0] };
  renderTrain();
}

function addTrainSample(seq) {
  const id = S.train.cur;
  S.samples.push({ id: uid(), phraseId: id, seq, v: FEATURE_VERSION, t: Date.now() });
  saveSamples();
  if (count(id) >= S.settings.perPhrase) setTimeout(nextTrain, 500);
  renderTrain();
}

function nextTrain() {
  if (!S.train) return;
  const q = S.train.queue;
  const i = q.indexOf(S.train.cur);
  const rest = q.slice(i + 1).concat(q.slice(0, i)).filter(id => count(id) < S.settings.perPhrase);
  if (!rest.length) { toast('Fertig eingelernt. Prüfe unten die Erkennung.'); return stopTraining(); }
  S.train.cur = rest[0];
  renderTrain();
}

function stopTraining() { S.train = null; renderTrain(); renderPhrases(); updateHint(); }

function renderTrain() {
  const card = $('trainCard'), list = $('trainList');
  if (!S.train) { card.hidden = true; list.hidden = false; return; }
  const p = phrase(S.train.cur);
  card.hidden = false; list.hidden = true;
  $('trainSay').textContent = p.say;
  $('trainText').textContent = p.action ? ACTIONS[p.action] : (p.text && p.text !== p.say ? 'Fügt ein: ' + p.text : '');
  const n = count(p.id), need = S.settings.perPhrase;
  $('trainDots').innerHTML = Array.from({ length: need }, (_, i) => `<span class="${i < n ? 'done' : ''}"></span>`).join('') + `<span class="small">${Math.min(n, need)} von ${need}</span>`;
}

$('trainNext').onclick = nextTrain;
$('trainStop').onclick = stopTraining;
$('trainDrop').onclick = () => {
  const id = S.train?.cur;
  for (let i = S.samples.length - 1; i >= 0; i--) if (S.samples[i].phraseId === id) { S.samples.splice(i, 1); break; }
  saveSamples(); renderTrain();
};
$('trainAll').onclick = () => startTraining(S.phrases.map(p => p.id));

function renderPhrases() {
  const need = S.settings.perPhrase;
  const done = S.phrases.filter(p => count(p.id) >= need).length;
  $('trainSummary').textContent = `${done} von ${S.phrases.length} Sätzen eingelernt (je ${need} Aufnahmen).`;
  $('phrases').innerHTML = S.phrases.map(p => {
    const n = count(p.id);
    return `<li data-id="${esc(p.id)}">
      <div class="fields">
        <input class="say" value="${esc(p.say)}" aria-label="Was du sprichst" maxlength="60">
        ${p.action ? `<span class="small act">${esc(ACTIONS[p.action])}</span>` : `<input class="text" value="${esc(p.text)}" placeholder="Text wie gesprochen" aria-label="Text, der eingefügt wird" maxlength="400">`}
      </div>
      <span class="badge ${n >= need ? 'ok' : ''}">${n}/${need}</span>
      <button data-train>Einlernen</button>
      <button data-del aria-label="Satz löschen">✕</button>
    </li>`;
  }).join('');
}

$('phrases').addEventListener('change', e => {
  const li = e.target.closest('li'); const p = li && phrase(li.dataset.id);
  if (!p) return;
  if (e.target.classList.contains('say')) p.say = e.target.value.trim() || p.say;
  if (e.target.classList.contains('text')) p.text = e.target.value.trim();
  savePhrases();
});
$('phrases').addEventListener('click', async e => {
  const li = e.target.closest('li'); if (!li) return;
  const id = li.dataset.id;
  if (e.target.closest('[data-train]')) {
    if (count(id) >= S.settings.perPhrase) { S.train = { queue: [id], cur: id }; renderTrain(); }
    else startTraining([id]);
  }
  if (e.target.closest('[data-del]')) {
    if (!(await ask(`«${phrase(id).say}» und seine Aufnahmen löschen?`))) return;
    S.phrases = S.phrases.filter(p => p.id !== id);
    S.samples = S.samples.filter(s => s.phraseId !== id);
    savePhrases(); saveSamples(); renderPhrases(); updateHint();
  }
});

$('addForm').addEventListener('submit', e => {
  e.preventDefault();
  const say = $('addSay').value.trim();
  if (!say) return $('addSay').focus();
  S.phrases.push({ id: uid(), say, text: $('addText').value.trim(), action: '' });
  $('addSay').value = ''; $('addText').value = '';
  savePhrases(); renderPhrases();
});

$('runTest').onclick = () => {
  const out = $('testOut');
  const m = model();
  if (!m) { out.innerHTML = '<p class="small">Noch keine Aufnahmen.</p>'; return; }
  const r = selfTest(m, S.samples);
  if (r.accuracy == null) { out.innerHTML = '<p class="small">Pro Satz braucht es mindestens zwei Aufnahmen.</p>'; return; }
  const pct = Math.round(r.accuracy * 100);
  const conf = r.confusions.slice(0, 5).map(c => `<li>«${esc(phrase(c.from)?.say)}» wird mit «${esc(phrase(c.to)?.say)}» verwechselt (${c.count}×)</li>`).join('');
  out.innerHTML = `<p><b>${pct} %</b> der Aufnahmen werden richtig erkannt (${r.tested} geprüft).</p>
    ${conf ? `<ul class="conf">${conf}</ul><p class="small">Tipp: Bei Verwechslungen ein paar Aufnahmen mehr machen oder einen der Sätze anders formulieren (andere Länge, andere Mundform).</p>` : '<p class="small">Keine Verwechslungen gefunden.</p>'}`;
};

// ---------- settings and data ----------
function renderSettings() {
  document.querySelector(`input[name=mode][value=${S.settings.mode}]`).checked = true;
  $('perPhrase').value = S.settings.perPhrase;
  $('autoCopy').checked = S.settings.autoCopy;
  $('addSpace').checked = S.settings.addSpace;
  $('ver').textContent = VERSION;
}
document.querySelectorAll('input[name=mode]').forEach(r => r.onchange = () => { S.settings.mode = r.value; autoPaused = false; rec.on = false; saveSettings(); updateHint(); });
$('perPhrase').onchange = e => { S.settings.perPhrase = Math.max(3, Math.min(10, +e.target.value || 5)); saveSettings(); renderPhrases(); };
$('autoCopy').onchange = e => { S.settings.autoCopy = e.target.checked; saveSettings(); };
$('addSpace').onchange = e => { S.settings.addSpace = e.target.checked; saveSettings(); };

$('export').onclick = () => {
  const data = { app: 'lippen-tastatur', featureVersion: FEATURE_VERSION, exported: new Date().toISOString(), phrases: S.phrases, samples: S.samples, settings: S.settings };
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: 'application/json' }));
  const d = new Date();
  a.download = `lippen-tastatur-${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}.json`;
  document.body.append(a); a.click(); a.remove();
  $('dataMsg').textContent = 'Datei gespeichert. Auf dem anderen Gerät unter «Importieren» laden.';
};
$('import').onchange = async e => {
  const f = e.target.files[0]; e.target.value = '';
  if (!f) return;
  try {
    const d = JSON.parse(await f.text());
    if (d.app !== 'lippen-tastatur') throw new Error('Das ist keine Datei der Lippen-Tastatur.');
    if (d.featureVersion !== FEATURE_VERSION) throw new Error('Die Datei stammt aus einer anderen Version. Bitte neu einlernen.');
    if (!(await ask(`${d.phrases.length} Sätze und ${d.samples.length} Aufnahmen laden? Die Sätze auf diesem Gerät werden ersetzt.`))) return;
    S.phrases = d.phrases.map(p => ({ id: String(p.id), say: String(p.say), text: String(p.text || ''), action: ACTIONS[p.action] ? p.action : '' }));
    S.samples = d.samples.filter(s => Array.isArray(s.seq)).map(s => ({ id: String(s.id), phraseId: String(s.phraseId), seq: s.seq, v: FEATURE_VERSION, t: +s.t || 0 }));
    await savePhrases(); await saveSamples();
    renderPhrases(); updateHint();
    $('dataMsg').textContent = 'Geladen.';
  } catch (err) { $('dataMsg').textContent = 'Import ging nicht: ' + err.message; }
};
$('resetSamples').onclick = async () => {
  if (!(await ask('Alle Aufnahmen löschen? Die Sätze bleiben.'))) return;
  S.samples = []; await saveSamples(); renderPhrases(); updateHint();
};
$('resetAll').onclick = async () => {
  if (!(await ask('Startliste wiederherstellen? Eigene Sätze und alle Aufnahmen werden gelöscht.'))) return;
  S.phrases = fresh(); S.samples = []; await savePhrases(); await saveSamples(); renderPhrases(); updateHint();
};

// ---------- small UI helpers ----------
function ask(text) {
  const d = $('confirm');
  $('confirmText').textContent = text;
  d.showModal();
  return new Promise(res => d.addEventListener('close', () => res(d.returnValue === 'yes'), { once: true }));
}
let toastTimer;
function toast(t) {
  let el = document.querySelector('.toast');
  if (!el) { el = document.createElement('div'); el.className = 'toast'; el.setAttribute('role', 'status'); document.body.append(el); }
  el.textContent = t; el.classList.add('show');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => el.classList.remove('show'), 3500);
}

document.querySelectorAll('[data-tab]').forEach(b => b.onclick = () => {
  document.querySelectorAll('[data-tab]').forEach(x => x.setAttribute('aria-selected', x === b));
  document.querySelectorAll('.tab').forEach(t => t.hidden = t.id !== 'tab-' + b.dataset.tab);
});
$('startCam').onclick = startCamera;

// ---------- start ----------
await load();
renderPhrases(); renderSettings(); renderTrain(); updateHint();
if ('serviceWorker' in navigator && location.protocol === 'https:') navigator.serviceWorker.register('sw.js').catch(() => {});
window.__lt = { S, handleSample, model, VERSION, BLEND };
