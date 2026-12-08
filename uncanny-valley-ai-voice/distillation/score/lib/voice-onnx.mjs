// Voice student in ONNX Runtime: voice-convention score -> 24 kHz audio, no Python. 2026-12-06
// Score features follow voice/student/common.py score_features exactly; the graph comes from export_onnx.py.
import {writeFileSync} from "node:fs";
import ort from "onnxruntime-node";

const RATE = 24000, HOP = 240, PER_MS = 24, STRESSED_HZ = 155, LINUX = 1;
const INVENTORY = ["m","ɑ","h","ə","l","oʊ","ɹ","b","t","i","ɪ","ɛ","æ","ʌ","ɔ","ʊ","u","eɪ","aɪ","aʊ",
  "ɔɪ","ɝ","n","ŋ","w","j","s","z","ʃ","ʒ","f","v","θ","ð","p","d","k","ɡ","tʃ","dʒ"];
const PHONE_ID = new Map(INVENTORY.map((p,i) => [p,i + 1]));
const PAUSE_ID = INVENTORY.length + 1;
const LINE = /^(?:phone \/([^/]+)\/|(pause)) (\d+)ms(.*)$/;

export function parseScore(text) {
  const lines = text.trim().split("\n").map(line => line.replace(/\r$/,""));
  if (lines[0] !== "score 1 robot" || lines.at(-1) !== "end") throw new Error("Score must start with 'score 1 robot' and end with 'end'.");
  return lines.slice(1,-1).map(line => {
    const m = LINE.exec(line);
    if (!m || Number(m[3]) < 1) throw new Error(`Unsupported score line: ${line}`);
    if (m[1] && !PHONE_ID.has(m[1])) throw new Error(`Unknown phone /${m[1]}/`);
    return {phone:m[1] ?? "",ms:Number(m[3]),points:[...m[4].matchAll(/(\d+)%=(\d+)Hz/g)].map(p => [Number(p[1]),Number(p[2])])};
  });
}

// Same taper as hybrid.soften_mask_edges: sin² ramps over each run of samples where active is set.
function softenEdges(x,radius) {
  const on = x.map(v => v > 0);
  for (let a = 0; a < on.length; a++) {
    if (!on[a]) continue;
    let b = a;
    while (b < on.length && on[b]) b++;
    const size = Math.min(radius,Math.floor((b - a) / 3));
    for (let i = 0; i < size; i++) {
      const r = Math.sin(size > 1 ? i * (Math.PI / 2) / (size - 1) : 0) ** 2;
      x[a + i] *= r;
      x[b - 1 - i] *= r;
    }
    a = b;
  }
}

export function scoreFeatures(events) {
  const N = events.length;
  const bounds = [0];
  for (const e of events) bounds.push(bounds.at(-1) + e.ms * PER_MS);
  const nSamples = bounds[N], T = Math.ceil(nSamples / HOP);
  const frameTok = new BigInt64Array(T), framePos = new Float32Array(T);
  let i = 0;
  for (let t = 0; t < T; t++) {
    const c = t * HOP + HOP / 2;
    while (i < N - 1 && bounds[i + 1] <= c) i++;
    frameTok[t] = BigInt(i);
    framePos[t] = Math.min(1,Math.max(0,(c - bounds[i]) / Math.max(1,events[i].ms * PER_MS)));
  }
  const active = new Float32Array(T * HOP);
  events.forEach((e,k) => { if (e.phone) active.fill(1,bounds[k],bounds[k + 1]); });
  softenEdges(active,72);
  return {
    tokens:BigInt64Array.from(events,e => BigInt(e.phone ? PHONE_ID.get(e.phone) : PAUSE_ID)),
    stress:BigInt64Array.from(events,e => BigInt(e.points.some(([,hz]) => hz === STRESSED_HZ) ? 1 : 0)),
    ms:BigInt64Array.from(events,e => BigInt(e.ms)),
    frameTok,framePos,active,nSamples,T,
  };
}

function mulberry32(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15),1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7),61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export async function loadVoice(path,{threads = 1} = {}) {
  const session = await ort.InferenceSession.create(path,{intraOpNumThreads:threads,interOpNumThreads:1,executionProviders:["cpu"]});
  return {session};
}

// pitchShift: semitones, a number or one value per 10 ms frame. bassLevel: 1 = trained preset mix.
export async function renderVoice(voice,scoreText,{pitchShift = 0,bassLevel = 1,seed} = {}) {
  const f = scoreFeatures(parseScore(scoreText));
  const N = f.tokens.length, T = f.T;
  const rand = seed === undefined ? Math.random : mulberry32(seed);
  const phase = new Float32Array(2 * T * 257);
  for (let k = 0; k < phase.length; k++) phase[k] = rand() * 2 * Math.PI;
  const shift = typeof pitchShift === "number" ? new Float32Array(T).fill(pitchShift) : Float32Array.from(pitchShift);
  const feeds = {
    tokens:new ort.Tensor("int64",f.tokens,[1,N]),
    stress:new ort.Tensor("int64",f.stress,[1,N]),
    ms:new ort.Tensor("int64",f.ms,[1,N]),
    platform:new ort.Tensor("int64",BigInt64Array.of(BigInt(LINUX)),[1]),
    frame_tok:new ort.Tensor("int64",f.frameTok,[1,T]),
    frame_pos:new ort.Tensor("float32",f.framePos,[1,T]),
    active:new ort.Tensor("float32",f.active,[1,T * HOP]),
    pitch_shift:new ort.Tensor("float32",shift,[1,T]),
    bass_level:new ort.Tensor("float32",Float32Array.of(bassLevel),[1]),
    noise_phase:new ort.Tensor("float32",phase,[1,2 * T,257]),
  };
  const out = await voice.session.run(feeds,["audio"]);
  return out.audio.data.slice(0,f.nSamples);
}

export function writeWav(path,pcm,rate = RATE) {
  const buf = Buffer.alloc(44 + pcm.length * 2);
  buf.write("RIFF",0); buf.writeUInt32LE(36 + pcm.length * 2,4); buf.write("WAVE",8);
  buf.write("fmt ",12); buf.writeUInt32LE(16,16); buf.writeUInt16LE(1,20); buf.writeUInt16LE(1,22);
  buf.writeUInt32LE(rate,24); buf.writeUInt32LE(rate * 2,28); buf.writeUInt16LE(2,32); buf.writeUInt16LE(16,34);
  buf.write("data",36); buf.writeUInt32LE(pcm.length * 2,40);
  for (let i = 0; i < pcm.length; i++) buf.writeInt16LE(Math.max(-32768,Math.min(32767,Math.round(pcm[i] * 32768))),44 + 2 * i);
  writeFileSync(path,buf);
}
