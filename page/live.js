// Reading while the person talks: finds where a sentence starts and stops, and keeps features flowing for it.
import { smoothKeys, warp, SIZE } from './reader.js';
const F = SIZE * SIZE, PIECE = 4, REACH = 6;

// Watches the lips. Times are in milliseconds, so any camera rate works.
export class Watcher {
  constructor(on) { this.on = on; this.rest = .008; this.c = { hi: .015, lo: .6, lead: 150, pre: 560, soft: 170, hang: 820, post: 300, min: 500, long: 7000, max: 13500 }; this.clear(); }
  clear() { this.f = []; this.busy = 0; this.quiet = 0; this.open = false; this.held = false; this.level = 0; this.paused = false; this.since = 0; }
  push(f, ms) {
    const L = this.f.at(-1); if (L && (ms - L.ms > 500 || ms < L.ms)) { if (this.open) this.close(); const h = this.held; this.clear(); this.held = h; }
    if (L && ms - L.ms < 22) return;                                   // more than about 40 a second adds nothing
    const gap = this.f.length ? Math.max(1, Math.min(6, Math.round((ms - this.f.at(-1).ms) / 36))) : 1, from = this.f.at(-1)?.ms ?? ms; // a slow camera: hold each picture longer
    for (let k = 1; k <= gap; k++) this.tick({ ...f, ms: gap === 1 ? ms : from + (ms - from) * k / gap, real: k === gap });
  }
  tick(f) {
    const A = this.f, c = this.c; A.push(f); const n = A.length; f.v = 0;
    if (n >= 3) { const a = A[n-3], b = f; let s = 0; for (let i = 0; i < 120; i++) s += (b.p[i] - a.p[i]) ** 2; A[n-2].v = Math.sqrt(s / 40) * 80 / Math.max(20, b.ms - a.ms); }
    const x = n >= 5 ? (A[n-4].v + A[n-3].v + A[n-2].v) / 3 : 0, dt = n > 1 ? f.ms - A[n-2].ms : 0; this.level = x;
    if (!this.open && !this.busy) this.rest += .03 * (Math.min(x, .03) - this.rest); const hi = Math.max(c.hi, 1.8 * this.rest);
    if (!this.open) {
      this.busy = x > hi ? this.busy + dt : 0;
      if (this.busy >= c.lead || this.held) { const t0 = f.ms - (this.held ? 150 : this.busy + c.pre); this.open = true; this.quiet = 0; this.paused = false; this.since = f.ms; this.f = A.filter(q => q.ms >= t0); this.on.open(this.f); }
      else if (n > 90) this.f = A.slice(-50);
      return;
    }
    this.on.frame(f); this.quiet = x < hi * c.lo ? this.quiet + dt : 0; const age = f.ms - this.since;
    if (this.held) { if (age > c.max) this.close(); return; }
    if (this.quiet >= c.soft && !this.paused) { this.paused = true; this.on.pause(); } else if (!this.quiet && this.paused) { this.paused = false; this.on.resume(); }
    if (this.quiet >= (age > c.long ? c.soft + 60 : c.hang)) this.close(); else if (age > c.max) this.close();
  }
  hold() { this.held = true; } release() { this.held = false; if (this.open) this.close(); }
  close() { const short = this.f.at(-1).ms - this.f[0].ms < this.c.min; this.open = false; this.paused = false; this.busy = this.quiet = 0; this.f = this.f.slice(-4); this.on.close(short); }
}

// Shares picture work between the workers, always giving the next piece to the least busy one.
export class Farm {
  constructor(workers) { this.w = workers.map(w => ({ w, n: 0 })); this.id = 0; this.wait = new Map(); for (const q of this.w) q.w.onmessage = ({ data }) => { const k = this.wait.get(data.id); this.wait.delete(data.id); q.n--; data.err ? k[1](Error(data.err)) : k[0](data); }; }
  ask(q, m, tx = []) { return new Promise((ok, no) => { const id = ++this.id; this.wait.set(id, [ok, no]); q.n++; q.w.postMessage({ id, ...m }, tx); }); }
  load(make) { return Promise.all(this.w.map(q => this.ask(q, { op: 'load', ...make() }))); }
  run(crops, from, count) { const q = this.w.reduce((a, b) => b.n < a.n ? b : a); return this.ask(q, { op: 'run', crops, from, count }, [crops.buffer]).then(r => r.f); }
}

// One sentence in progress. Pictures go in one at a time; features come out ready to read.
export class Take {
  constructor(farm) { this.farm = farm; this.fr = []; this.K = []; this.crops = []; this.parts = []; this.sent = 0; this.ready = 0; }
  crop(t, T) { return warp(this.fr[t], smoothKeys(this.K, t, REACH, T)); }
  add(f) {
    this.fr.push(f.f); this.K.push(f.k); const n = this.fr.length;
    while (this.crops.length + REACH < n) this.crops.push(this.crop(this.crops.length, n));      // smoothing looks a few pictures ahead
    while (this.sent + PIECE + 2 <= this.crops.length) { const a = this.sent, k = a / PIECE; this.parts[k] = this.send(this.crops, a, PIECE, this.crops.length).then(r => { this.parts[k].done = r; while (this.parts[this.ready]?.done) this.ready++; return r; }); this.sent += PIECE; }
  }
  send(C, a, count, T) { const l = Math.max(0, a - 2), r = Math.min(T, a + count + 2), x = new Uint8Array((r - l) * F); for (let t = l; t < r; t++) x.set(C[t], (t - l) * F); return this.farm.run(x, a - l, count); }
  // what is ready so far, for the live draft
  soFar() { return join(this.parts.slice(0, this.ready).map(p => p.done)); }
  // everything up to picture T, as if the sentence ends there; safe to call early and again later
  async upTo(T) {
    T = Math.min(T, this.fr.length); const solid = Math.max(0, Math.min(this.sent, Math.floor((T - REACH - 2) / PIECE) * PIECE)), C = this.crops.slice(0, Math.max(0, T - REACH)); for (let t = C.length; t < T; t++) C[t] = this.crop(t, T);
    const tail = []; for (let a = solid; a < T; a += 5) tail.push(this.send(C, a, Math.min(5, T - a), T)); return join(await Promise.all([...this.parts.slice(0, solid / PIECE), ...tail]));
  }
}
const join = P => { const o = new Float32Array(P.reduce((s, p) => s + p.length, 0)); let k = 0; for (const p of P) { o.set(p, k); k += p.length; } return o; };
