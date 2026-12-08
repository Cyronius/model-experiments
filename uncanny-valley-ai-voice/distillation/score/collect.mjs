// Collect or replay teacher labels. Needs a running teacher server unless --replay. 2026-12-01
// --mode espeak-phones (default since 2026-12-02) fixes the phones to eSpeak; --mode free uses the root generator prompt.
import {parseArgs} from "node:util";
import {appendFileSync, mkdirSync} from "node:fs";
import {fileURLToPath} from "node:url";
import {loadConfig} from "../../score-generator/config.mjs";
import {getRenderer} from "./lib/contract.mjs";
import {buildRequests} from "./lib/requests.mjs";
import {labelOne} from "./lib/teacher.mjs";
import {sha} from "./lib/text.mjs";

const {values} = parseArgs({options:{
  mode:{type:"string",default:"espeak-phones"},
  cache:{type:"string"},
  concurrency:{type:"string",default:"1"},
  split:{type:"string",default:"train,val,test"},
  limit:{type:"string",default:"0"},
  "max-minutes":{type:"string",default:"0"},
  replay:{type:"boolean",default:false},
}});

if (!["free","espeak-phones"].includes(values.mode)) throw new Error("--mode is free or espeak-phones");
values.cache ??= fileURLToPath(new URL(values.mode === "free" ? "data/qwen-labels.jsonl" : "data/qwen-labels-phones.jsonl",import.meta.url));
const env = loadConfig();
// Hash order spreads a partial run across texts, splits and direction classes.
const requests = buildRequests({splits:values.split.split(",")})
  .map(r => ({r, k:sha(r.text + "\u0000" + r.direction)})).sort((a,b) => a.k < b.k ? -1 : 1).map(x => x.r);
const limit = Number(values.limit) || requests.length;
const deadline = Number(values["max-minutes"]) ? Date.now() + Number(values["max-minutes"]) * 60000 : Infinity;
const latencyLog = values.cache.replace(/\.jsonl$/,"") + "-latency.jsonl";
mkdirSync(new URL("data/",import.meta.url),{recursive:true});

const engine = await getRenderer().bundledEngine();
const tally = {requested:0,cached:0,valid:0,invalid:0,unreachable:0};
let stop = false;
const queue = requests.slice(0,limit);
async function worker() {
  while (!stop && queue.length) {
    if (Date.now() > deadline) break;
    const request = queue.shift();
    const started = performance.now();
    const result = await labelOne(request,{env,engine,cachePath:values.cache,replayOnly:values.replay,mode:values.mode});
    tally.requested++;
    if (result.cached) tally.cached++;
    else if (result.record && !result.record.failed) tally.valid++;
    else if (result.record?.failed) tally.invalid++;
    else if (!values.replay) {
      tally.unreachable++;
      console.error("stopping:",result.error);
      stop = true;
    }
    if (!result.cached && result.record) {
      const seconds = +((performance.now() - started) / 1000).toFixed(2);
      appendFileSync(latencyLog,JSON.stringify({id:result.record.id,seconds,ok:!result.record.failed,
        completionTokens:result.record.usage?.completion_tokens ?? null,concurrency:Number(values.concurrency)}) + "\n");
      if (!values.replay) console.error(`${result.record.failed ? "FAIL" : "ok  "} ${seconds}s ${request.split} ${request.directionClass} ${request.text.slice(0,50)}${result.record.failed ? " :: " + result.record.error : ""}`);
    }
  }
}
try {
  await Promise.all(Array.from({length:Math.max(1,Number(values.concurrency))},worker));
} finally {
  engine.dispose();
}
console.log(JSON.stringify(tally));
