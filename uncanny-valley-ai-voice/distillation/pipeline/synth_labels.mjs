// Timing labels from the hybrid alone (2026-12-04), for texts Qwen never labelled. Same target convention as
// blend_labels.mjs: hybrid phone durations × a per-direction tempo, pauses only at eSpeak clause ends (150 ms,
// 200 ms at the end). The tempo is the class mean of the blend labels' per-utterance rate, because Qwen's own
// tempo barely depends on the direction. Phones the hybrid does not align fall back to the duration prior.
// Usage: node synth_labels.mjs --items cache/synth-items.jsonl --hybrid cache/hybrid-scores-voice-texts.json --blend ../score/data/blend-labels.jsonl --out OUT.jsonl
import {readFileSync, writeFileSync} from "node:fs";
import {parseArgs} from "node:util";
import {getRenderer, isVowel, isVoiced, renderText, validateScore} from "../score/lib/contract.mjs";
import {phoneStream} from "../score/lib/phones.mjs";
import {prior} from "../score/lib/baseline.mjs";

const {values} = parseArgs({options:{items:{type:"string"},hybrid:{type:"string"},blend:{type:"string"},out:{type:"string"}}});
const hybrid = JSON.parse(readFileSync(values.hybrid,"utf8"));
const rates = {};
for (const l of readFileSync(values.blend,"utf8").split("\n").filter(Boolean)) {
  const r = JSON.parse(l); (rates[r.directionClass] ??= []).push(r.source.blendRate);
}
const rate = Object.fromEntries(Object.entries(rates).map(([k,v]) => [k,v.reduce((a,b) => a + b,0) / v.length]));
const engine = await getRenderer().bundledEngine();
const parseHybrid = text => text.split("\n").map(l => /^phone \/([^/]+)\/ (\d+)ms/.exec(l)).filter(Boolean).map(m => ({phone:m[1],ms:Number(m[2])}));
function lcs(a,b) {
  const n = a.length, m = b.length, t = Array.from({length:n + 1},() => new Int32Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) t[i][j] = a[i] === b[j] ? t[i + 1][j + 1] + 1 : Math.max(t[i + 1][j],t[i][j + 1]);
  const pairs = [];
  for (let i = 0, j = 0; i < n && j < m;) {
    if (a[i] === b[j]) { pairs.push([i,j]); i++; j++; } else if (t[i + 1][j] >= t[i][j + 1]) i++; else j++;
  }
  return pairs;
}
const out = [], stats = {records:0,skipped:0,matched:0,phones:0};
for (const line of readFileSync(values.items,"utf8").split("\n").filter(Boolean)) {
  const item = JSON.parse(line);
  const h = hybrid[item.text];
  if (!h || h.startsWith("ERROR")) { stats.skipped++; continue; }
  const stream = phoneStream(engine,item.text);
  if (!stream.phones.length) { stats.skipped++; continue; }
  const hy = parseHybrid(h);
  const pairs = lcs(stream.phones.map(x => x.phone),hy.map(x => x.phone));
  const r = rate[item.directionClass];
  const ms = stream.phones.map(p => Math.round(prior(p.phone) * r));
  for (const [i,j] of pairs) ms[i] = Math.max(20,Math.round(hy[j].ms * r));
  const events = [];
  stream.phones.forEach((ph,i) => {
    const hz = ph.stress === 2 ? 155 : 140;
    events.push({type:"phone",phone:ph.phone,ms:ms[i],pitch:isVowel(ph.phone) && isVoiced(ph.phone) ? [[0,hz]] : []});
    const word = stream.words[ph.word];
    if (word.end === i + 1 && (word.clauseFinal || word.sentenceFinal))
      events.push({type:"pause",ms:i === stream.phones.length - 1 ? 200 : 150});
  });
  const score = renderText(events);
  if (!validateScore(score).ok) { stats.skipped++; continue; }
  out.push(JSON.stringify({id:item.id,version:1,source:{kind:"hybrid-synth",rate:Math.round(r * 1000) / 1000},
    text:item.text,direction:item.direction,directionClass:item.directionClass,paraphrase:item.paraphrase,split:item.split,score,valid:true,generatorValid:true}));
  stats.records++; stats.matched += pairs.length; stats.phones += stream.phones.length;
}
engine.dispose();
writeFileSync(values.out,out.join("\n") + "\n");
console.log(JSON.stringify({records:stats.records,skipped:stats.skipped,phoneMatch:+(stats.matched / stats.phones).toFixed(3),rate}));
