// Score student vs heuristic baseline against stored teacher targets; also latency. 2026-12-01
import {readFileSync, writeFileSync} from "node:fs";
import {cpus} from "node:os";
import {parseArgs} from "node:util";
import {renderWav} from "../../score-generator/render.mjs";
import {baselineEvents} from "./lib/baseline.mjs";
import {getRenderer, renderText, validateScore} from "./lib/contract.mjs";
import {cents} from "./lib/features.mjs";
import {phoneStream} from "./lib/phones.mjs";
import {decode, generate, loadStudent, predict} from "./lib/student.mjs";

const {values} = parseArgs({options:{
  model:{type:"string"},data:{type:"string"},split:{type:"string",default:"val"},
  source:{type:"string"},out:{type:"string"},latency:{type:"boolean",default:false},
}});

// Per-phone view of a score: duration, pause after, and start/end pitch in cents. Used for student and baseline alike.
function perPhone(events) {
  const rows = [];
  for (const event of events) {
    if (event.type === "phone") {
      rows.push({ms:event.ms,pause:0,pitch:event.pitch.length ? [cents(event.pitch[0][1]),cents(event.pitch.at(-1)[1])] : null});
    } else if (rows.length) rows.at(-1).pause += event.ms;
  }
  return rows;
}

const mean = list => list.length ? list.reduce((a,b) => a + b,0) / list.length : NaN;
const round = (value,digits = 2) => Number(value.toFixed(digits));
const quantile = (list,q) => [...list].sort((a,b) => a - b)[Math.min(list.length - 1,Math.floor(q * list.length))];

function score(items,streams,eventsOf) {
  const dur = [], pauseBoth = [], pitch = [], total = [];
  let tp = 0, fp = 0, fn = 0, valid = 0;
  const byClass = {};
  for (const [k,item] of items.entries()) {
    const events = eventsOf(item,streams[k]);
    const text = renderText(events);
    const checked = validateScore(text);
    if (checked.ok && checked.generator.ok) valid++;
    const rows = perPhone(events);
    const wordEnds = new Set(streams[k].words.map(w => w.end - 1));
    const cls = (byClass[item.directionClass] ??= {logDur:[],pitch:[],range:[],pause:[],target:{logDur:[],pitch:[],pause:[]}});
    let teacherTotal = 0, studentTotal = 0;
    for (let i = 0; i < rows.length; i++) {
      if (item.durMask[i]) {
        dur.push(Math.abs(rows[i].ms - item.durMs[i]));
        cls.logDur.push(Math.log(rows[i].ms / item.prior[i]));
        cls.target.logDur.push(Math.log(item.durMs[i] / item.prior[i]));
        teacherTotal += item.durMs[i];
        studentTotal += rows[i].ms;
      }
      if (item.pitchMask[i]) {
        const p = rows[i].pitch ?? [0,0];
        pitch.push((Math.abs(p[0] - item.pitch[i][0]) + Math.abs(p[1] - item.pitch[i][1])) / 2);
        cls.pitch.push((p[0] + p[1]) / 2);
        cls.target.pitch.push((item.pitch[i][0] + item.pitch[i][1]) / 2);
      }
      if (item.pauseMask[i] && wordEnds.has(i)) {
        const target = item.pauseMs[i], got = rows[i].pause;
        if (target > 0 && got > 0) { tp++; pauseBoth.push(Math.abs(got - target)); }
        else if (got > 0) fp++;
        else if (target > 0) fn++;
        cls.pause.push(got);
        cls.target.pause.push(target);
      }
    }
    if (teacherTotal) total.push(Math.abs(studentTotal - teacherTotal) / teacherTotal * 100);
  }
  const precision = tp / Math.max(1,tp + fp), recall = tp / Math.max(1,tp + fn);
  const direction = Object.fromEntries(Object.entries(byClass).map(([name,c]) => [name,{
    meanLogDurRatio:[round(mean(c.logDur),3),round(mean(c.target.logDur),3)],
    meanPitchCents:[round(mean(c.pitch),1),round(mean(c.target.pitch),1)],
    meanPauseMs:[round(mean(c.pause),1),round(mean(c.target.pause),1)],
  }]));
  return {examples:items.length,validationRate:round(valid / items.length,4),
    durationMAEms:round(mean(dur)),durationExamplesTotalErrPct:round(mean(total)),
    pauseF1:round(2 * precision * recall / Math.max(1e-9,precision + recall),3),pauseMAEmsWhereBoth:round(mean(pauseBoth)),
    pitchMAEcents:round(mean(pitch)),direction};
}

const data = JSON.parse(readFileSync(values.data,"utf8")).splits[values.split]
  .filter(item => !values.source || item.source === values.source);
const engine = await getRenderer().bundledEngine();
const model = loadStudent(values.model);
try {
  const streams = data.map(item => phoneStream(engine,item.text));
  const report = {
    model:values.model,parameters:model.parameters,bytes:model.bytes,data:values.data,split:values.split,source:values.source ?? "all",
    student:score(data,streams,(item,stream) => generate(model,stream,item.direction).events),
    baseline:score(data,streams,(item,stream) => baselineEvents(stream,item.directionClass ?? "neutral")),
  };
  const paraphrase = group => {
    const subset = data.map((item,k) => [item,streams[k]]).filter(([item]) => group(item.paraphrase));
    return subset.length ? score(subset.map(p => p[0]),subset.map(p => p[1]),(item,stream) => generate(model,stream,item.direction).events) : null;
  };
  report.studentSeenParaphrases = paraphrase(p => p !== null && p < 4);
  report.studentHeldOutParaphrases = paraphrase(p => p !== null && p >= 4);

  if (values.latency) {
    const sample = data.slice(0,24);
    const timings = {phonemize:[],model:[],total:[],render:[]};
    for (let repeat = 0; repeat < 3; repeat++) {
      for (const item of sample) {
        const t0 = performance.now();
        const stream = phoneStream(engine,item.text);
        const t1 = performance.now();
        const events = decode(stream,predict(model,stream,item.direction));
        const t2 = performance.now();
        const text = renderText(events);
        timings.phonemize.push(t1 - t0);
        timings.model.push(t2 - t1);
        timings.total.push(performance.now() - t0);
        if (repeat === 0 && timings.render.length < 6) {
          const r0 = performance.now();
          await renderWav(Buffer.from(text));
          timings.render.push(performance.now() - r0);
        }
      }
    }
    report.latencyMs = Object.fromEntries(Object.entries(timings).map(([k,v]) =>
      [k,{median:round(quantile(v,0.5)),p95:round(quantile(v,0.95)),n:v.length}]));
    report.cpu = `${cpus()[0].model.trim()} x${cpus().length} threads (single-threaded JS)`;
  }
  const json = JSON.stringify(report,null,2);
  if (values.out) writeFileSync(values.out,json + "\n");
  console.log(json);
} finally {
  engine.dispose();
}
