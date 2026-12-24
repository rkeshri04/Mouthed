// Sentence worker: takes the features gathered so far and writes the sentence.
// `body` reads the movement, `cross` prepares it, `step` writes word piece by word piece, English picks what sounds right.
import * as ort from './ort.wasm.min.mjs';
import { beam, fit, Pieces, clean } from './reader.js';
import { English } from './english.js';
ort.env.wasm.wasmPaths = new URL('./', import.meta.url).href; ort.env.wasm.numThreads = 1;
let body, cross, step, P, en, last = null; const EOS = 5048, D = 768, A = .2;
const LM = .45, WORD = 1;
const T_ = (type, d, dims) => new ort.Tensor(type, d, dims), i64 = a => BigInt64Array.from(a, BigInt), blank = () => T_('float32', new Float32Array(0), [6, 1, 0, D]);
const sense = t => { const w = clean(t).split(' ').filter(Boolean); return LM * en.score(w) + WORD * w.length; };
async function go(tok, n, parent, sk, sv) { return step.run({ tok: T_('int64', i64(tok), [n, tok.length / n]), parent: T_('int64', i64(parent), [n]), ck: last.ck, cv: last.cv, sk, sv }); }
async function write(B = 6, most = 64) {
  let live = [{ ids: [], s: 0 }], done = [], tok = [EOS], parent = [0], sk = blank(), sv = blank();
  for (let k = 0; k < most; k++) {
    const r = await go(tok, live.length, parent, sk, sv), lp = r.lp.data, V = P.V, all = []; sk = r.nk; sv = r.nv;
    live.forEach((h, a) => { const o = a * V, top = []; for (let i = 0; i < V; i++) { const v = lp[o + i]; if (top.length < B || v > top[top.length - 1][1]) { let j = top.length; while (j && top[j - 1][1] < v) j--; top.splice(j, 0, [i, v]); if (top.length > B) top.pop(); } } for (const [i, v] of top) all.push([h.s + v, a, i]); });
    all.sort((x, y) => y[0] - x[0]); const old = live; live = []; tok = []; parent = [];
    for (const [s, a, i] of all.slice(0, B)) { if (i === EOS) done.push({ ids: old[a].ids, s }); else { live.push({ ids: [...old[a].ids, i], s }); tok.push(i); parent.push(a); } }
    if (!live.length || (done.length && Math.max(...done.map(d => d.s)) > live[0].s + (done.length >= B ? 0 : 4))) break;
  }
  return done;
}
async function judge(seqs, texts) {
  const L = Math.max(...seqs.map(s => s.length)) + 1, tok = []; seqs.forEach(s => { tok.push(EOS, ...s); for (let i = s.length + 1; i < L; i++) tok.push(EOS); });
  const r = await go(tok, seqs.length, seqs.map(() => 0), blank(), blank()), lp = r.lp.data, V = P.V;
  return seqs.map((s, n) => { let a = 0; for (let i = 0; i <= s.length; i++) a += lp[(n * L + i) * V + (i < s.length ? s[i] : EOS)]; return weigh(s, texts[n], a); });
}
function weigh(s, text, a) { const V = P.V, c = fit(last.lp, V, s); return { s: A * c + (1 - A) * a + sense(text), h: .3 * c + .7 * a, c, n: s.length }; // h: the lips alone
}
async function see(f) { const T = f.length / 512, r = await body.run({ [body.inputNames[0]]: T_('float32', f, [1, T, 512]) }); return [r[body.outputNames[0]].data, r[body.outputNames[1]].data, T]; }
const ops = {
  async load(m) {
    ort.env.wasm.wasmBinary = m.rt; P = new Pieces(m.tokens, m.scores); en = new English(m.en, m.words); const o = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
    body = await ort.InferenceSession.create(m.body, o); if (!m.step) { await see(new Float32Array(25 * 512)); return 0; } cross = await ort.InferenceSession.create(m.cross, o); step = await ort.InferenceSession.create(m.step, o); const f = new Float32Array(25 * 512); await ops.read({ f }); const t = performance.now(); await see(f); return (performance.now() - t) / 25;
  },
  // while the person is talking: a quick guess at the words so far
  async draft({ f }) { const [lp] = await see(f), L = beam(lp, P.V, 10, 8); let best = ['', -1e9]; for (const h of L) { const t = P.text(h.ids); if (!t) continue; const w = clean(t).split(' '), s = h.s + LM * en.score(w) + WORD * w.length; if (s > best[1]) best = [t, s]; } return best[0]; },
  async read({ f, phrases = [], plus }) {
    const t = performance.now(), [lp, e, T] = await see(f); last = { lp }; const c = await cross.run({ mem: T_('float32', e, [1, T, D]) }); last.ck = c.ck; last.cv = c.cv;
    const t1 = performance.now(), by = new Map(), rest = []; for (const h of await write()) { const text = P.text(h.ids); if (text && !by.has(text)) by.set(text, weigh(h.ids, text, h.s)); }
    const t2 = performance.now(); for (const h of beam(lp, P.V, 16, 12)) { const text = P.text(h.ids); if (text && rest.length < 6 && !by.has(text) && !rest.some(r => r[1] === text)) rest.push([h.ids, text]); }
    // the person's own phrases: first by the lips alone, then the best few in full
    const own = phrases.map(x => clean(x)).map(x => [x, P.ids(x)]).filter(x => x[1] && x[1].length < 60).map(x => [...x, fit(lp, P.V, x[1])]).sort((x, y) => y[2] - x[2]).slice(0, 10), best = Math.max(-1e9, ...[...by.values()].map(x => x.c), ...rest.map(r => fit(lp, P.V, r[0]))), near = own.filter(x => best - x[2] <= 35);
    const all = [...rest, ...near.map(x => [x[1], x[0]])], j = all.length ? await judge(all.map(x => x[0]), all.map(x => x[1])) : []; rest.forEach((r, i) => by.set(r[1], j[i]));
    if (!by.size) return { list: [], ms: performance.now() - t }; const list = [...by].map(([text, x]) => ({ text, ...x })).sort((x, y) => y.s - x.s);
    return { list, own: near.map((x, i) => ({ text: x[0], ...j[rest.length + i] })), ms: performance.now() - t, look: t1 - t, wrote: t2 - t1 };
  },
  async fit({ texts }) { const I = texts.map(x => P.ids(x)), ok = I.map((x, i) => x && x.length < 60 && last ? i : -1).filter(i => i >= 0), out = texts.map(() => null); if (ok.length) (await judge(ok.map(i => I[i]), ok.map(i => texts[i]))).forEach((s, j) => out[ok[j]] = s); return out; },
};
let line = Promise.resolve(); onmessage = ({ data }) => { line = line.then(async () => { try { postMessage({ id: data.id, ok: await ops[data.op](data) }); } catch (e) { postMessage({ id: data.id, err: String(e && e.message || e) }); } }); };
