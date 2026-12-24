// Picture worker: turns a few mouth pictures into features while the person is still talking.
// Several of these run side by side, one per processor core.
import * as ort from './ort.wasm.min.mjs';
import { toInput, SIZE } from './reader.js';
ort.env.wasm.wasmPaths = new URL('./', import.meta.url).href; ort.env.wasm.numThreads = 1;
let mot, pic; const F = SIZE * SIZE, C = 64 * 22 * 22;
async function run(crops, from, count) { // crops hold up to two extra pictures on each side, which the motion part needs
  const n = crops.length / F, d = (await mot.run({ [mot.inputNames[0]]: new ort.Tensor('float32', toInput(crops), [1, 1, n, SIZE, SIZE]) }))[mot.outputNames[0]].data;
  return (await pic.run({ [pic.inputNames[0]]: new ort.Tensor('float32', d.slice(from * C, (from + count) * C), [count, 64, 22, 22]) }))[pic.outputNames[0]].data;
}
let line = Promise.resolve();
onmessage = ({ data: m }) => { line = line.then(async () => {
  try {
    if (m.op === 'load') { ort.env.wasm.wasmBinary = m.rt; const o = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }; mot = await ort.InferenceSession.create(m.mot, o); pic = await ort.InferenceSession.create(m.pic, o); await run(new Uint8Array(6 * F), 1, 4); const t = performance.now(); await run(new Uint8Array(6 * F), 1, 4); return postMessage({ id: m.id, ms: (performance.now() - t) / 4 }); }
    const f = (await run(m.crops, m.from, m.count)).slice(); postMessage({ id: m.id, f }, [f.buffer]);
  } catch (e) { postMessage({ id: m.id, err: String(e && e.message || e) }); }
}); };
