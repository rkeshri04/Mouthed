// A small sense of everyday English: how likely a word is after the two before it.
// Learned from the SODA conversations (Kim et al., 2023, CC BY 4.0). Everything is looked up in memory, so it costs almost no time.
export class English {
  constructor(buf, words) {
    const h = new Uint32Array(buf, 0, 4), [N, n2, n3] = h; this.N = N; let o = 16;
    const take = (T, n) => { const a = new T(buf.slice(o, o + n * T.BYTES_PER_ELEMENT)); o += n * T.BYTES_PER_ELEMENT; return a; }, wide = n => { const lo = take(Uint8Array, n), hi = take(Uint8Array, n), a = new Uint16Array(n); for (let i = 0; i < n; i++) a[i] = lo[i] | hi[i] << 8; return a; };
    const starts = c => { const s = new Uint32Array(c.length + 1); for (let i = 0; i < c.length; i++) s[i + 1] = s[i] + c[i]; return s; };
    this.pu = take(Uint8Array, N); this.b1 = take(Uint8Array, N); this.s2 = starts(wide(N)); this.w2 = wide(n2); this.p2 = take(Uint8Array, n2); this.b2 = take(Uint8Array, n2); this.s3 = starts(wide(n2)); this.w3 = wide(n3); this.p3 = take(Uint8Array, n3);
    this.id = new Map(words.map((w, i) => [w, i]));
  }
  find(a, lo, hi, x) { while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < x) lo = m + 1; else hi = m; } return lo; }
  pair(v, w) { const e = this.s2[v + 1], i = this.find(this.w2, this.s2[v], e, w); return i < e && this.w2[i] === w ? i : -1; }
  word(w) { return this.id.get(w) ?? 0; }              // 0 unknown, 1 start, 2 end
  // natural log of the chance of word w after u v; u is -1 at the start of a sentence
  next(u, v, w) {
    if (!w) return -13; const j = this.pair(v, w), low = j >= 0 ? this.p2[j] : this.b1[v] + this.pu[w]; if (u < 0) return -low / 16;
    const h = this.pair(u, v); if (h < 0) return -low / 16; const e = this.s3[h + 1], i = this.find(this.w3, this.s3[h], e, w); return i < e && this.w3[i] === w ? -this.p3[i] / 16 : -(this.b2[h] + low) / 16;
  }
  score(words) { let u = -1, v = 1, s = 0; for (const x of words) { const w = this.word(x); s += this.next(u, v, w); u = v; v = w; } return s + this.next(u, v, 2); }
}
