// Turns face points and frames into mouth crops, and the network's output into sentences.
// No page code here, so it can be tested in Node against the reference implementation.

export const SIZE = 88, FPS = 25;
// Where right eye, left eye, nose and mouth sit in the picture the network was trained on.
const REF = [[102.07, 94.27], [156.36, 93.58], [129.0, 135.9], [129.31, 157.82]];
const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
export function key4(lm, W, H) { const p = i => [lm[i].x * W, lm[i].y * H]; return [mid(p(33), p(133)), mid(p(362), p(263)), p(1), mid(p(13), p(14))]; }
const mean = P => [P.reduce((s, p) => s + p[0], 0) / P.length, P.reduce((s, p) => s + p[1], 0) / P.length];
// Best scale + turn + shift from points a to points b: [m00, m01, tx, m10, m11, ty]
export function similarity(a, b) {
  const A = mean(a), B = mean(b); let d = 0, c = 0, s = 0;
  a.forEach((p, i) => { const x = p[0] - A[0], y = p[1] - A[1], u = b[i][0] - B[0], v = b[i][1] - B[1]; d += x * x + y * y; c += x * u + y * v; s += x * v - y * u; });
  c /= d; s /= d; return [c, -s, B[0] - c * A[0] + s * A[1], s, c, B[1] - s * A[0] - c * A[1]];
}
export function smoothKeys(K, t, reach = 6, T = K.length) {
  const w = Math.min(reach, t, T - 1 - t), S = [0, 1, 2, 3].map(j => { let x = 0, y = 0; for (let i = t - w; i <= t + w; i++) { x += K[i][j][0]; y += K[i][j][1]; } return [x / (2 * w + 1), y / (2 * w + 1)]; });
  const a = mean(K[t]), b = mean(S); return S.map(p => [p[0] + a[0] - b[0], p[1] + a[1] - b[1]]);
}
const even = v => { const f = Math.floor(v), d = v - f; return d > .5 || (d === .5 && f % 2) ? f + 1 : f; };
// One mouth picture, turned and scaled to the size the network knows.
// F: {g: grey bytes, w, h, x, y, k} - a patch of the camera picture whose top left is (x, y), k camera pixels per patch pixel
export function warp(F, s) {
  const out = new Uint8Array(SIZE * SIZE), M = similarity(s, REF), cx = even(M[0] * s[3][0] + M[1] * s[3][1] + M[2]) - SIZE / 2, cy = even(M[3] * s[3][0] + M[4] * s[3][1] + M[5]) - SIZE / 2;
  const q = M[0] * M[0] + M[3] * M[3], a = M[0] / q, b = M[3] / q, G = F.g, W = F.w, H = F.h, px = (i, j) => i < 0 || j < 0 || i >= W || j >= H ? 0 : G[j * W + i];
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) {
    const u = x + cx - M[2], v = y + cy - M[5], X = (a * u + b * v - F.x + .5) / F.k - .5, Y = (-b * u + a * v - F.y + .5) / F.k - .5, i = Math.floor(X), j = Math.floor(Y), fx = X - i, fy = Y - j;
    out[y * SIZE + x] = Math.round((px(i, j) * (1 - fx) + px(i + 1, j) * fx) * (1 - fy) + (px(i, j + 1) * (1 - fx) + px(i + 1, j + 1) * fx) * fy);
  }
  return out;
}
export function toInput(crops) { const f = new Float32Array(crops.length); for (let i = 0; i < f.length; i++) f[i] = (crops[i] / 255 - .421) / .165; return f; }

/* ---------- from scores to sentences ---------- */
const NO = -1e30, add = (a, b) => { if (a < b) [a, b] = [b, a]; return b <= NO / 2 ? a : a + Math.log1p(Math.exp(b - a)); };
export function beam(lp, V, B = 24, K = 16, floor = -9) {
  const T = lp.length / V; let H = new Map([['', { ids: [], b: 0, n: NO }]]);
  for (let t = 0; t < T; t++) {
    const o = t * V, top = []; for (let i = 0; i < V; i++) { const v = lp[o + i]; if (v <= floor) continue; if (top.length < K) { top.push(i); if (top.length === K) top.sort((x, y) => lp[o + y] - lp[o + x]); } else if (v > lp[o + top[K - 1]]) { let j = K - 1; while (j && lp[o + top[j - 1]] < v) { top[j] = top[j - 1]; j--; } top[j] = i; } }
    const cand = top.filter(i => i && i !== V - 1), N = new Map(), put = (key, ids, b, n) => { const h = N.get(key); if (h) { h.b = add(h.b, b); h.n = add(h.n, n); } else N.set(key, { ids: typeof ids === 'function' ? ids() : ids, b, n }); };
    for (const [key, h] of H) {
      const tot = add(h.b, h.n), last = h.ids.length ? h.ids[h.ids.length - 1] : -1; put(key, h.ids, tot + lp[o], last >= 0 ? h.n + lp[o + last] : NO);
      for (const i of cand) put(key + ',' + i, () => [...h.ids, i], NO, (i === last ? h.b : tot) + lp[o + i]);
    }
    H = new Map([...N].sort((x, y) => add(y[1].b, y[1].n) - add(x[1].b, x[1].n)).slice(0, B));
  }
  return [...H.values()].map(h => ({ ids: h.ids, s: add(h.b, h.n) }));
}
// How well a given sentence fits the lips: total probability of saying exactly these pieces.
export function fit(lp, V, ids) {
  const T = lp.length / V, L = ids.length; let b = new Float64Array(L + 1).fill(NO), n = new Float64Array(L + 1).fill(NO); b[0] = 0;
  for (let t = 0; t < T; t++) {
    const o = t * V, B = new Float64Array(L + 1), N = new Float64Array(L + 1).fill(NO); B[0] = b[0] + lp[o];
    for (let j = 1; j <= L; j++) { const p = lp[o + ids[j - 1]], from = j > 1 && ids[j - 1] === ids[j - 2] ? b[j - 1] : add(b[j - 1], n[j - 1]); B[j] = add(b[j], n[j]) + lp[o]; N[j] = add(n[j], from) + p; }
    b = B; n = N;
  }
  return add(b[L], n[L]);
}
export class Pieces {
  constructor(tokens, scores) { this.t = tokens; this.s = scores; this.at = new Map(tokens.map((x, i) => [x, i])); this.V = tokens.length; this.max = Math.max(...tokens.map(x => x.length)); }
  text(ids) { return ids.map(i => this.t[i]).join('').replace(/▁/g, ' ').trim(); }
  // Splits a sentence the way the training text was split (most probable pieces). Null if it holds signs the network has no piece for.
  ids(text) {
    const c = '▁' + clean(text).replace(/ /g, '▁'), n = c.length, best = new Array(n + 1).fill(-1e9), from = new Array(n + 1).fill(null); best[0] = 0;
    for (let i = 0; i < n; i++) if (best[i] > -1e8) for (let l = 1; l <= this.max && i + l <= n; l++) { const k = this.at.get(c.slice(i, i + l)); if (k == null || !k || k === this.V - 1) continue; const s = best[i] + this.s[k]; if (s > best[i + l]) { best[i + l] = s; from[i + l] = [i, k]; } }
    if (best[n] <= -1e8 || n < 2) return null; const out = []; for (let i = n; i > 0; i = from[i][0]) out.unshift(from[i][1]); return out;
  }
}
export const clean = s => s.toUpperCase().replace(/[’‘]/g, "'").replace(/[^A-Z0-9' ]+/g, ' ').replace(/\s+/g, ' ').trim();
export const pretty = s => { const l = s.toLowerCase().replace(/\bi\b/g, 'I').replace(/\bi'/g, "I'"); return l ? l[0].toUpperCase() + l.slice(1) : ''; };
// Lines up another sentence with the chosen one, word by word. Returns for each chosen word the word(s) standing in its place.
export function align(a, b) {
  const n = a.length, m = b.length, D = Array.from({ length: n + 1 }, (_, i) => Array.from({ length: m + 1 }, (_, j) => i ? (j ? 0 : i) : j));
  for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++) D[i][j] = Math.min(D[i-1][j-1] + (a[i-1] !== b[j-1]), D[i-1][j] + 1, D[i][j-1] + 1);
  const o = a.map(() => ''); let i = n, j = m; while (i && j) { if (D[i][j] === D[i-1][j-1] + (a[i-1] !== b[j-1])) { o[i-1] = b[j-1]; i--; j--; } else if (D[i][j] === D[i-1][j] + 1) i--; else j--; } return o;
}
// Weighs all candidate sentences: how sure each word of the first one is, and what else it might be.
export function words(list) {
  const w0 = clean(list[0].text).split(' ').filter(Boolean), top = Math.max(...list.map(x => x.s)), P = list.map(x => Math.exp(x.s - top)), Z = P.reduce((s, p) => s + p, 0), V = w0.map(() => new Map());
  list.forEach((x, k) => align(w0, clean(x.text).split(' ').filter(Boolean)).forEach((w, i) => V[i].set(w, (V[i].get(w) || 0) + P[k] / Z)));
  return w0.map((w, i) => ({ w, p: V[i].get(w) || 0, alt: [...V[i]].filter(([x]) => x && x !== w).sort((x, y) => y[1] - x[1]).slice(0, 4).map(x => x[0]) }));
}

// Puts the person's own phrases beside the free reading. Phrases are weighed by the lips alone, because general English
// always prefers short ones like "yes". A phrase wins only if the lips support it nearly as well as the free reading,
// and its head start grows with its length.
export const GATE = 35, phrasePlus = x => Math.min(30, 3 * x.n);
export function merge(list, own) {
  const L = list.map(x => ({ ...x })), c = Math.max(...L.map(x => x.c)), h = Math.max(...L.map(x => x.h)), top = Math.max(...L.map(x => x.s));
  for (const x of own) { if (!x || x.h == null || c - x.c > GATE) continue; const s = top + (x.h + phrasePlus(x) - h), old = L.find(y => y.text === x.text); if (old) old.s = Math.max(old.s, s); else L.push({ ...x, s, own: true }); }
  return L.sort((a, b) => b.s - a.s);
}
