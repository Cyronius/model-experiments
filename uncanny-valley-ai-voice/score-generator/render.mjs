import {readFileSync} from "node:fs";
import {phoneInventory} from "./api.mjs";

export function loadRenderer() {
  // The standalone page bundles the engine, its assets, and the score renderer
  // before its UI code. Load that trusted project code with a file base URI.
  const page = new URL("../dist/index.html",import.meta.url);
  const html = readFileSync(page,"utf8");
  const start = html.indexOf("const bundledEngine =");
  const end = html.indexOf("const byId = id => document.getElementById(id);",start);
  if (start < 0 || end < 0) throw new Error("Could not locate the bundled Voice Score renderer.");
  const load = new Function("document",html.slice(start,end) +
    "\nreturn {bundledEngine,espeakPhones,phones,parseScore,renderRobot,synthesize,sampleRate};");
  return load({baseURI:page.href});
}

function readScore(bytes) {
  if (bytes[0] !== 0x56 || bytes[1] !== 0x53) return bytes.toString("utf8");

  const fail = () => { throw new Error("Invalid or unsupported binary Voice Score."); };
  if (bytes[2] !== 1 || bytes[3] !== 5 || bytes.toString("ascii",4,9) !== "robot") fail();
  let offset = 9;
  const readByte = () => {
    if (offset >= bytes.length) fail();
    return bytes[offset++];
  };
  const readInt = () => {
    const low = readByte();
    if (low < 128) return low;
    const high = readByte();
    if (high >= 128) fail();
    return low - 128 + high * 128;
  };
  const lines = ["score 1 robot"];
  while (true) {
    const id = readByte();
    if (id === 0xff) break;
    if (id !== 0xfe && id >= phoneInventory.length) fail();
    const duration = readInt();
    if (id === 0xfe) {
      lines.push(`pause ${duration}ms`);
      continue;
    }
    const parts = [`phone /${phoneInventory[id]}/ ${duration}ms`];
    const count = readByte();
    if (count > 101) fail();
    for (let index = 0; index < count; index++) {
      const position = readByte();
      parts.push(`${position}%=${readInt()}Hz`);
    }
    lines.push(parts.join(" "));
  }
  if (offset !== bytes.length) fail();
  lines.push("end");
  return lines.join("\n");
}

function encodeWav(pcm,sampleRate) {
  const dataSize = pcm.length * 2;
  const wav = Buffer.alloc(44 + dataSize);
  wav.write("RIFF",0);
  wav.writeUInt32LE(36 + dataSize,4);
  wav.write("WAVEfmt ",8);
  wav.writeUInt32LE(16,16);
  wav.writeUInt16LE(1,20); // PCM
  wav.writeUInt16LE(1,22); // Mono
  wav.writeUInt32LE(sampleRate,24);
  wav.writeUInt32LE(sampleRate * 2,28);
  wav.writeUInt16LE(2,32);
  wav.writeUInt16LE(16,34);
  wav.write("data",36);
  wav.writeUInt32LE(dataSize,40);
  for (let i = 0; i < pcm.length; i++) {
    const sample = Math.max(-1,Math.min(1,pcm[i]));
    wav.writeInt16LE(Math.round(sample * (sample < 0 ? 32768 : 32767)),44 + i * 2);
  }
  return wav;
}

export async function renderWav(bytes) {
  const renderer = loadRenderer();
  const score = renderer.parseScore(readScore(bytes));
  let engine;
  try {
    engine = await renderer.bundledEngine();
  } catch (error) {
    console.warn(`Using the basic synth because the formant renderer could not load. ${error.message}`);
  }
  try {
    const result = engine ? renderer.renderRobot(score,engine) : {pcm:renderer.synthesize(score)};
    if (result.fallbackPhones) console.warn(`The basic synth was used for ${result.fallbackPhones} phones.`);
    return encodeWav(result.pcm,renderer.sampleRate);
  } finally {
    engine?.dispose();
  }
}
