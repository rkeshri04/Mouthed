// Mouthed, the recogniser. No page code in here, so it can also be tested in Node.
// Pipeline: 478 face points -> 41 lip and chin points in a head-steady frame (123 numbers)
//           -> small convolutional network -> 24 numbers per frame -> time warping against the user's own takes.

const OUT = [61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185];
const INN = [78,95,88,178,87,14,317,402,318,324,308,415,310,311,312,13,82,81,80,191];
const PTS = [...OUT, ...INN, 152];
export const DIM = 123;
export const FPS = 25;

// Lip points measured against points that hardly move in speech (eye corners, nose bridge, base of the nose),
// so turning the head, or sitting further away, changes the numbers little.
export function faceFeatures(lm, W, H) {
  const g = i => [lm[i].x * W, lm[i].y * H, lm[i].z * W];
  const sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]], dot = (a, b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const len = a => Math.sqrt(dot(a, a));
  const eR = g(33), eL = g(263), br = g(168), sn = g(2);
  let x = sub(eL, eR); const io = len(x); if (!(io > 1)) return null;
  x = x.map(v => v / io);
  let y = sub(sn, br); const yl = len(y), k = dot(y, x);
  y = y.map((v, i) => v - k * x[i]); const yn = len(y) || 1; y = y.map(v => v / yn);
  const z = [x[1]*y[2]-x[2]*y[1], x[2]*y[0]-x[0]*y[2], x[0]*y[1]-x[1]*y[0]], s = (io + yl) / 2;
  const o = new Float32Array(DIM);
  PTS.forEach((p, i) => { const q = sub(g(p), sn).map(v => v / s); o[i*3] = dot(x, q); o[i*3+1] = dot(y, q); o[i*3+2] = dot(z, q); });
  return o;
}

export function b64ToBytes(s) { const b = atob(s), o = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) o[i] = b.charCodeAt(i); return o; }
export function bytesToB64(u) { let s = ''; for (let i = 0; i < u.length; i += 8192) s += String.fromCharCode(...u.subarray(i, i + 8192)); return btoa(s); }
// A take is kept as lip points, not video: 16-bit numbers in units of 1/8192.
export const packTake = f => { const q = new Int16Array(f.length); for (let i = 0; i < f.length; i++) q[i] = Math.max(-32767, Math.min(32767, Math.round(f[i] * 8192))); return bytesToB64(new Uint8Array(q.buffer)); };
export const unpackTake = s => { const u = b64ToBytes(s), q = new Int16Array(u.buffer, 0, u.length >> 1), f = new Float32Array(q.length); for (let i = 0; i < f.length; i++) f[i] = q[i] / 8192; return f; };

export class Engine {
  constructor(m) {
    this.cfg = m.cfg;
    const t = n => { const e = m.t[n], q = new Int16Array(b64ToBytes(e.d).buffer), f = new Float32Array(q.length); for (let i = 0; i < q.length; i++) f[i] = q[i] * e.s; return f; };
    this.sd = t('sd'); this.pca = t('pca'); this.P = m.cfg.P; this.H = m.cfg.H; this.E = m.cfg.E; this.dil = m.cfg.dil;
    this.net = {}; for (const n of ['in', ...this.dil.map((_, i) => 'c' + i), 'emb']) this.net[n] = [t(n + '.w'), t(n + '.b')];
  }
  conv(x, T, I, O, w, b, K, dil) {
    const y = new Float32Array(T * O), c = (K - 1) / 2;
    for (let t = 0; t < T; t++) {
      const yo = t * O; for (let o = 0; o < O; o++) y[yo + o] = b[o];
      for (let k = 0; k < K; k++) {
        const s = t + (k - c) * dil; if (s < 0 || s >= T) continue;
        for (let i = 0; i < I; i++) { const v = x[s * I + i]; if (v === 0) continue; const wo = (k * I + i) * O; for (let o = 0; o < O; o++) y[yo + o] += v * w[wo + o]; }
      }
    }
    return y;
  }
  rms(x, T, H) { for (let t = 0; t < T; t++) { let s = 0; for (let i = 0; i < H; i++) s += x[t*H+i] ** 2; s = 1 / Math.sqrt(s / H + 1e-5); for (let i = 0; i < H; i++) x[t*H+i] *= s; } return x; }
  // f: n frames x 123, mu: the user's average mouth. Returns {n, e: n x E, r: n x P}
  embed(f, mu) {
    const n = f.length / DIM, A = 8, Z = 14, T = n + A + Z, H = this.H, E = this.E;
    const x = new Float32Array(T * DIM * 2), at = t => Math.max(0, Math.min(n - 1, t - A));
    for (let t = 0; t < T; t++) { const a = at(t) * DIM; for (let i = 0; i < DIM; i++) x[t*DIM*2+i] = (f[a+i] - mu[i]) / this.sd[i]; }
    for (let t = 0; t < T - 1; t++) for (let i = 0; i < DIM; i++) x[t*DIM*2+DIM+i] = 3 * (x[(t+1)*DIM*2+i] - x[t*DIM*2+i]);
    const N = this.net, relu = a => { for (let i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0; return a; };
    let h = this.rms(relu(this.conv(x, T, DIM * 2, H, ...N.in, 3, 1)), T, H);
    this.dil.forEach((d, j) => { const r = relu(this.conv(h, T, H, H, ...N['c' + j], 5, d)); for (let i = 0; i < h.length; i++) r[i] += h[i]; h = this.rms(r, T, H); });
    const z = this.conv(h, T, H, E, ...N.emb, 1, 1), e = new Float32Array(n * E), r = new Float32Array(n * this.P);
    for (let t = 0; t < n; t++) {
      let s = 1e-6; for (let i = 0; i < E; i++) s += z[(t+A)*E+i] ** 2; s = 1 / Math.sqrt(s);
      for (let i = 0; i < E; i++) e[t*E+i] = z[(t+A)*E+i] * s;
      for (let p = 0; p < this.P; p++) { let v = 0; for (let i = 0; i < DIM; i++) v += (f[t*DIM+i] - mu[i]) * this.pca[i*this.P+p]; r[t*this.P+p] = v; }
    }
    return { n, e, r };
  }
  dist(a, b) { return dtw(a.e, b.e, a.n, b.n, this.E) + this.cfg.mix * dtw(a.r, b.r, a.n, b.n, this.P); }
}

// How different two movements are once the faster one is stretched to fit the slower one.
export function dtw(a, b, n, m, d) {
  const band = Math.max(6, Math.floor(.25 * Math.max(n, m))) + Math.abs(n - m), INF = 1e18;
  let prev = new Float64Array(m + 1).fill(INF); prev[0] = 0;
  for (let i = 1; i <= n; i++) {
    const cur = new Float64Array(m + 1).fill(INF), c = i * m / n, hi = Math.min(m, Math.trunc(c + band));
    for (let j = Math.max(1, Math.trunc(c - band)); j <= hi; j++) {
      let s = 0; for (let k = 0; k < d; k++) { const t = a[(i-1)*d+k] - b[(j-1)*d+k]; s += t * t; }
      s = Math.sqrt(s); cur[j] = Math.min(prev[j-1] + 2 * s, prev[j] + s, cur[j-1] + s);
    }
    prev = cur;
  }
  return prev[m] / (n + m);
}

// Turns an uneven stream of camera frames into steady 25-per-second frames and cuts out each mouthed phrase:
// opens after a few busy frames, closes once the lips have been still for a moment.
export class Segmenter {
  constructor(cfg, onClip) { this.c = cfg; this.on = onClip; this.rest = .008; this.reset(); }
  reset() { this.buf = []; this.v = []; this.last = null; this.next = null; this.open = false; this.run = 0; this.quiet = 0; this.level = 0; this.start = 0; this.off = 0; }
  push(f, ms) {
    if (!f) { if (this.last && ms - this.last.ms > 400) this.reset(); return; }
    const L = this.last; this.last = { f, ms };
    if (!L || ms - L.ms > 400 || ms <= L.ms) { const keep = this.last; this.reset(); this.last = keep; this.next = ms; return; }
    while (this.next <= ms) {
      const w = Math.max(0, (this.next - L.ms) / (ms - L.ms)), o = new Float32Array(DIM);
      for (let i = 0; i < DIM; i++) o[i] = L.f[i] + w * (f[i] - L.f[i]);
      this.frame(o); this.next += 1000 / FPS;
    }
  }
  frame(o) {
    const B = this.buf, V = this.v; B.push(o); const n = B.length;
    if (n >= 3) { let s = 0; const a = B[n-3]; for (let i = 0; i < 120; i++) s += (o[i] - a[i]) ** 2; V[n-2] = Math.sqrt(s / 40); } else V[0] = V[1] = 0;
    if (n < 4) return;
    const i = n - 3, x = ((V[i-1] || 0) + (V[i] || 0) + (V[i+1] || 0)) / 3, c = this.c; this.level = x;
    // a grainy camera makes still lips look busy, so the bar rises with the usual level at rest
    if (!this.open && !this.run) this.rest += .03 * (Math.min(x, .03) - this.rest);
    const hi = Math.max(c.hi, 1.8 * this.rest), lo = hi * c.lo;
    if (!this.open) {
      this.run = x > hi ? this.run + 1 : 0;
      if (this.run >= c.lead) { this.open = true; this.quiet = 0; this.start = Math.max(0, i - c.lead + 1 - c.pre); }
      else if (n > 60) { B.splice(0, 30); V.splice(0, 30); }
    } else {
      this.quiet = x < lo ? this.quiet + 1 : 0;
      const end = i - c.hang + 1 + c.post, len = end - this.start;
      if (this.quiet >= c.hang || i - this.start > c.max) {
        const clip = B.slice(this.start, Math.min(end, n)), long = i - this.start > c.max;
        this.open = false; this.run = 0; this.quiet = 0; B.splice(0, n - 3); V.splice(0, V.length - 2);
        if (len >= c.min && !long) { const f = new Float32Array(clip.length * DIM); clip.forEach((r, k) => f.set(r, k * DIM)); this.on(f); }
        else if (long) this.on(null);
      }
    }
  }
}

// Compares a clip with every phrase. phrases: [{id, takes:[embedded]}]
export function rank(engine, clip, phrases) {
  return phrases.filter(p => p.takes.length).map(p => ({ id: p.id, d: Math.min(...p.takes.map(t => engine.dist(clip, t))) })).sort((a, b) => a.d - b.d);
}
// Chance that the top guess is right, fitted on recorded speakers who were kept out of the network's training.
export function confidence(engine, r, scale) {
  if (!r.length) return 0; const c = engine.cfg.conf, m = r.length > 1 ? (r[1].d - r[0].d) / r[0].d : .3;
  return 1 / (1 + Math.exp(-(c[0] + c[1] * Math.min(m, 1) + c[2] * (r[0].d / (scale || c[3])))));
}
