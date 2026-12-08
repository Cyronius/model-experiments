// Timing labels v2 (2026-12-04): local phone durations from the hybrid's own timing (Piper-measured, the most
// intelligible timing in the evaluation), scaled per utterance to Qwen's tempo for that direction; pauses only at
// eSpeak clause ends (Qwen's length where it gave one); Qwen's pitch unchanged.
// Usage: node blend_labels.mjs --labels ../score/data/qwen-labels-phones.jsonl --hybrid cache/hybrid-scores-timing-texts.json --out OUT.jsonl
import {readFileSync, writeFileSync} from "node:fs";
import {parseArgs} from "node:util";
import {getRenderer, renderText, validateScore} from "../score/lib/contract.mjs";
import {phoneStream} from "../score/lib/phones.mjs";

const {values} = parseArgs({options:{labels:{type:"string"},hybrid:{type:"string"},out:{type:"string"},
  "rate-min":{type:"string",default:"0.8"},"rate-max":{type:"string",default:"1.3"},"clause-pause-ms":{type:"string",default:"150"}}});
const hybrid = JSON.parse(readFileSync(values.hybrid,"utf8"));
const engine = await getRenderer().bundledEngine();
const parseHybrid = text => text.split("\n").map(l => /^phone \/([^/]+)\/ (\d+)ms/.exec(l)).filter(Boolean).map(m => ({phone:m[1],ms:Number(m[2])}));

// Longest common subsequence on phone labels: index pairs [streamIndex, hybridIndex].
function lcs(a,b) {
  const n = a.length, m = b.length, t = Array.from({length:n + 1},() => new Int32Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) t[i][j] = a[i] === b[j] ? t[i + 1][j + 1] + 1 : Math.max(t[i + 1][j],t[i][j + 1]);
  const pairs = [];
  for (let i = 0, j = 0; i < n && j < m;) {
    if (a[i] === b[j]) { pairs.push([i,j]); i++; j++; } else if (t[i + 1][j] >= t[i][j + 1]) i++; else j++;
  }
  return pairs;
}

const out = [], stats = {records:0,skipped:0,matched:0,phones:0,rates:[]};
for (const line of readFileSync(values.labels,"utf8").split("\n").filter(Boolean)) {
  const record = JSON.parse(line);
  const checked = record.failed ? null : validateScore(record.score);
  const h = hybrid[record.text];
  if (!checked?.ok || !h || h.startsWith("ERROR")) { stats.skipped++; continue; }
  const stream = phoneStream(engine,record.text);
  const q = checked.events.filter(e => e.type === "phone");
  const qPause = new Map();     // stream phone index -> Qwen pause after it
  let p = -1;
  for (const e of checked.events) { if (e.type === "phone") p++; else qPause.set(p,e.ms); }
  if (q.length !== stream.phones.length || q.some((e,i) => e.phone !== stream.phones[i].phone)) { stats.skipped++; continue; }
  const hy = parseHybrid(h);
  const pairs = lcs(stream.phones.map(x => x.phone),hy.map(x => x.phone));
  const qSum = pairs.reduce((s,[i]) => s + q[i].ms,0), hSum = pairs.reduce((s,[,j]) => s + hy[j].ms,0);
  const rate = Math.min(Number(values["rate-max"]),Math.max(Number(values["rate-min"]),qSum / hSum));
  const ms = q.map(e => e.ms);
  for (const [i,j] of pairs) ms[i] = Math.max(20,Math.round(hy[j].ms * rate));
  const events = [];
  stream.phones.forEach((ph,i) => {
    events.push({type:"phone",phone:ph.phone,ms:ms[i],pitch:q[i].pitch});
    const word = stream.words[ph.word];
    if (word.end === i + 1 && (word.clauseFinal || word.sentenceFinal)) {
      const final = i === stream.phones.length - 1;
      events.push({type:"pause",ms:Math.max(qPause.get(i) ?? 0,final ? 200 : Number(values["clause-pause-ms"]))});
    }
  });
  const score = renderText(events);
  if (!validateScore(score).ok) { stats.skipped++; continue; }
  out.push(JSON.stringify({...record,score,source:{...record.source,kind:"hybrid-qwen-blend",blendRate:Math.round(rate * 1000) / 1000}}));
  stats.records++; stats.matched += pairs.length; stats.phones += q.length; stats.rates.push(rate);
}
engine.dispose();
writeFileSync(values.out,out.join("\n") + "\n");
const r = stats.rates.sort((a,b) => a - b);
console.log(JSON.stringify({records:stats.records,skipped:stats.skipped,phoneMatch:+(stats.matched / stats.phones).toFixed(3),
  rateP10:+r[Math.floor(r.length * .1)].toFixed(2),rateMedian:+r[r.length >> 1].toFixed(2),rateP90:+r[Math.floor(r.length * .9)].toFixed(2)}));
