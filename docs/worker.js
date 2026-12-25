// Loads the engine and the two data files, turns text into sound. Messages in: {id, text, speed}; out: see `post` calls.
const V = self.location.search, post = (m, t) => self.postMessage(m, t || []);
let x, id = 0, newest = 0, acc = [], held = 0;

function flush() {
  if (!held) return;
  const all = new Float32Array(held);
  let at = 0;
  for (const a of acc) { all.set(a, at); at += a.length }
  acc = []; held = 0;
  post({ type: "sound", id, sound: all }, [all.buffer]);
}
// called by the engine 300 samples at a time; sent on in tenths of a second
function sound(at, n) {
  acc.push(new Float32Array(x.memory.buffer, at, n).slice());
  if ((held += n) >= 2400) flush();
}
function put(b) {
  const at = x.buffer(b.length); // may move the memory, so before looking at it
  new Uint8Array(x.memory.buffer, at, b.length).set(b);
}
async function file(name, seen) {
  const r = await fetch(name + V);
  if (!r.ok) throw Error(name + ": " + r.status);
  if (!r.body) { const b = new Uint8Array(await r.arrayBuffer()); seen(b.length); return b }
  const parts = [], rd = r.body.getReader();
  let n = 0;
  for (let c; !(c = await rd.read()).done;) { parts.push(c.value); n += c.value.length; seen(c.value.length) }
  const b = new Uint8Array(n);
  n = 0;
  for (const p of parts) { b.set(p, n); n += p.length }
  return b;
}
const ready = (async () => {
  let got = 0;
  const seen = n => post({ type: "loading", bytes: got += n });
  const [w, d, m] = await Promise.all(["tts.wasm", "zh-en.g2p", "bi3.tts"].map(f => file(f, seen)));
  x = (await WebAssembly.instantiate(w, { page: { sound } })).instance.exports;
  put(d); put(m);
  const rate = x.load(d.length, m.length);
  if (!rate) throw Error("data files do not fit the engine");
  post({ type: "ready", rate });
})();
ready.catch(e => post({ type: "error", message: String(e.message || e) }));

const pause = () => new Promise(r => setTimeout(r));
let queue = ready;
self.onmessage = ({ data }) => {
  newest = data.id;
  if (data.text) queue = queue.then(() => speak(data)).catch(e => post({ type: "error", message: String(e.message || e) }));
};
async function speak(q) {
  await pause(); // let a newer message through first
  if (q.id != newest) return;
  id = q.id;
  const t0 = performance.now(), b = new TextEncoder().encode(q.text);
  put(b);
  const n = x.text(b.length);
  const reading = new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.phonemes(), x.phonemes_len()).slice());
  post({ type: "start", id, pieces: n, reading });
  for (let i = 0; i < n; i++) {
    if (!x.say(i, q.speed)) throw Error("synthesis failed");
    await pause();
    if (q.id != newest) { acc = []; held = 0; return }
  }
  flush();
  post({ type: "end", id, ms: performance.now() - t0 });
}
