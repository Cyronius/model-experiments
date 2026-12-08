// Text + direction -> timing student (score) -> voice student (uncanny-valley-ai-voice) WAV, all small models on CPU. 2026-12-03
// The voice student was trained on the hybrid's own scores, which carry stress only as a vowel pitch marker:
// robotStressedPitchHz on primary-stressed vowels, robotPitchHz on other vowels, and always a final 200 ms pause.
// So the timing student's durations and pauses are kept, and its pitch is rewritten into that convention.
import {mkdirSync, readFileSync, writeFileSync} from "node:fs";
import {spawnSync} from "node:child_process";
import {parseArgs} from "node:util";
import {fileURLToPath} from "node:url";
import {getRenderer, isVowel, renderText} from "./lib/contract.mjs";
import {phoneStream} from "./lib/phones.mjs";
import {generate, loadStudent} from "./lib/student.mjs";
import {normalizeText} from "./lib/text.mjs";
import {loadVoice,renderVoice,writeWav} from "./lib/voice-onnx.mjs";

const here = fileURLToPath(new URL(".",import.meta.url));
const root = fileURLToPath(new URL("../../",import.meta.url));
const preset = JSON.parse(readFileSync(root + "voice-presets/uncanny-valley-ai-voice/preset.json","utf8"));
const usage = `Usage: node distillation/score/chain.mjs (--text "Hello, robot." [--direction "..."] | --items items.jsonl) --out-dir DIR
  [--timing-model out/student-small-syn2] [--voice onnx|torch] [--voice-model ../voice/work/onnx/voice-int8.onnx]
  [--bass-level 1] [--pitch-shift SEMITONES] [--threads 1] [--seed N]
  torch only: [--voice-ckpt ../voice/work/student/v6-wide/ckpt-final.pt] [--octave learned|rule] [--platform linux|windows]
items.jsonl has one {"id","text","direction"} per line. Writes DIR/<id>.score (voice-convention score), DIR/<id>.wav and DIR/manifest.json.`;

const {values} = parseArgs({options:{
  text:{type:"string"},direction:{type:"string"},items:{type:"string"},"out-dir":{type:"string"},help:{type:"boolean"},
  "timing-model":{type:"string",default:here + "out/student-small-syn2"},
  "voice-ckpt":{type:"string",default:fileURLToPath(new URL("../voice/work/student/v6-wide/ckpt-final.pt",import.meta.url))},
  "voice-python":{type:"string",default:fileURLToPath(new URL("../voice/.venv-train/bin/python",import.meta.url))},
  voice:{type:"string",default:"onnx"},
  "voice-model":{type:"string",default:fileURLToPath(new URL("../voice/work/onnx/voice-int8.onnx",import.meta.url))},
  "bass-level":{type:"string",default:"1"},
  "pitch-shift":{type:"string",default:"0"},
  threads:{type:"string",default:"1"},
  seed:{type:"string"},
  octave:{type:"string",default:"learned"},
  platform:{type:"string",default:"linux"},
  pauses:{type:"string",default:"clause"},
  "scores-only":{type:"boolean",default:false},
  "clause-pause-ms":{type:"string",default:"150"},
}});
if (values.help || !values["out-dir"] || !(values.text || values.items)) {
  console.log(usage);
  process.exit(values.help ? 0 : 1);
}

// pauses: "student" keeps every predicted pause; "clause" keeps pauses only at eSpeak clause ends,
// adding clausePauseMs where the student predicted none (the Qwen labels pause after most words).
export function voiceScore(stream,events,{pauses = "student",clausePauseMs = 150} = {}) {
  let p = 0;
  const lines = [];
  const clauseEnd = i => stream.words[stream.phones[i].word].end === i + 1 && stream.words[stream.phones[i].word].clauseFinal;
  for (const [k,event] of events.entries()) {
    if (event.type === "pause") {
      if (pauses === "student" || clauseEnd(p - 1)) lines.push({type:"pause",ms:event.ms});
      continue;
    }
    lines.push(phoneLine(event));
    if (pauses === "clause" && clauseEnd(p - 1) && events[k + 1]?.type !== "pause") lines.push({type:"pause",ms:clausePauseMs});
  }
  function phoneLine(event) {
    const phone = stream.phones[p++];
    if (phone.phone !== event.phone) throw new Error("timing student events are out of step with the phone stream");
    const hz = phone.stress === 2 ? preset.robotStressedPitchHz : preset.robotPitchHz;
    return {type:"phone",phone:event.phone,ms:event.ms,pitch:isVowel(event.phone) ? [[0,hz]] : []};
  }
  if (lines.at(-1).type === "pause") lines.at(-1).ms = Math.max(lines.at(-1).ms,200);
  else lines.push({type:"pause",ms:200});
  return renderText(lines);
}

const items = values.items
  ? readFileSync(values.items,"utf8").split("\n").filter(Boolean).map(line => JSON.parse(line))
  : [{id:"chain",text:values.text,direction:values.direction ?? ""}];
const outDir = values["out-dir"].replace(/\/?$/,"/");
mkdirSync(outDir,{recursive:true});
const model = loadStudent(values["timing-model"]);
const engine = await getRenderer().bundledEngine();
const manifest = [];
try {
  for (const item of items) {
    const text = normalizeText(item.text);
    const t0 = performance.now();
    const stream = phoneStream(engine,text);
    const {events,text:timingScore} = generate(model,stream,item.direction);
    const score = voiceScore(stream,events,{pauses:values.pauses,clausePauseMs:Number(values["clause-pause-ms"])});
    const timingMs = performance.now() - t0;
    writeFileSync(outDir + item.id + ".timing.score",timingScore + "\n");
    writeFileSync(outDir + item.id + ".score",score);
    manifest.push({...item,text,timingMs:Math.round(timingMs * 100) / 100,score:item.id + ".score",wav:item.id + ".wav"});
  }
} finally {
  engine.dispose();
}
writeFileSync(outDir + "manifest.json",JSON.stringify(manifest,null,2));
if (values["scores-only"]) process.exit(0);
if (values.voice === "torch") {
  const voice = spawnSync(values["voice-python"],[here + "chain_voice.py","--ckpt",values["voice-ckpt"],"--dir",outDir,"--octave",values.octave,"--platform",values.platform],
    {stdio:"inherit"});
  process.exitCode = voice.status ?? 1;
} else {
  const voice = await loadVoice(values["voice-model"],{threads:Number(values.threads)});
  for (const [k,item] of manifest.entries()) {
    const t0 = performance.now();
    const pcm = await renderVoice(voice,readFileSync(outDir + item.score,"utf8"),
      {pitchShift:Number(values["pitch-shift"]),bassLevel:Number(values["bass-level"]),
        seed:values.seed === undefined ? undefined : Number(values.seed) + k});
    item.voiceMs = Math.round((performance.now() - t0) * 10) / 10;
    item.audioS = Math.round(pcm.length / 24000 * 100) / 100;
    writeWav(outDir + item.wav,pcm);
    console.log(`${item.id}: ${item.audioS} s audio, timing ${item.timingMs} ms, voice ${item.voiceMs} ms`);
  }
  writeFileSync(outDir + "manifest.json",JSON.stringify(manifest,null,2));
}
