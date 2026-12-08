// Writes heuristic-baseline labels for every request. For pipeline checks only; never a Qwen substitute. 2026-12-01
import {mkdirSync, writeFileSync} from "node:fs";
import {fileURLToPath} from "node:url";
import {baselineScore} from "./lib/baseline.mjs";
import {getRenderer} from "./lib/contract.mjs";
import {phoneStream} from "./lib/phones.mjs";
import {buildRequests} from "./lib/requests.mjs";
import {buildRecord, cacheKey} from "./lib/teacher.mjs";

const out = fileURLToPath(new URL("data/bootstrap-labels.jsonl",import.meta.url));
mkdirSync(new URL("data/",import.meta.url),{recursive:true});
const engine = await getRenderer().bundledEngine();
const source = {kind:"heuristic-baseline",model:null,promptRevision:"baseline-v1"};
const lines = buildRequests().map(request => {
  const stream = phoneStream(engine,request.text);
  const scoreText = baselineScore(stream,request.directionClass);
  const record = buildRecord({text:request.text,direction:request.direction,scoreText,source,engine});
  return JSON.stringify({...record,id:cacheKey(request.text,request.direction,source),tag:request.tag,paraphrase:request.paraphrase});
});
writeFileSync(out,lines.join("\n") + "\n");
engine.dispose();
console.log(`${lines.length} bootstrap labels -> ${out}`);
