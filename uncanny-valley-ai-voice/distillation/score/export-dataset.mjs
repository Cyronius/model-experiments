// Convert label caches to per-split arrays for training. Alignment is recomputed from each stored score. 2026-12-01
import {readFileSync, writeFileSync} from "node:fs";
import {parseArgs} from "node:util";
import {getRenderer, validateScore} from "./lib/contract.mjs";
import {inputFeatures, targetsFor} from "./lib/features.mjs";
import {phoneStream} from "./lib/phones.mjs";
import {augmentationPool, buildRequests} from "./lib/requests.mjs";
import {directionTokens} from "./lib/text.mjs";

const {values} = parseArgs({options:{inputs:{type:"string"},out:{type:"string"}}});
const engine = await getRenderer().bundledEngine();
// Teacher records before 2026-12-02 do not store the paraphrase index; recover it from the request list.
const paraphraseOf = new Map(buildRequests().map(r => [r.text + "\u0000" + r.direction,r.paraphrase]));
const splits = {train:[],val:[],test:[]};
const dropped = {failed:0,invalid:0,generatorInvalid:0,unusable:0,ambiguousPhones:0};
let kept = 0;
for (const path of values.inputs.split(",")) {
  for (const line of readFileSync(path,"utf8").split("\n").filter(Boolean)) {
    const record = JSON.parse(line);
    if (record.failed) { dropped.failed++; continue; }
    const checked = validateScore(record.score);
    if (!checked.ok) { dropped.invalid++; continue; }
    if (!checked.generator.ok) { dropped.generatorInvalid++; continue; }
    const stream = phoneStream(engine,record.text);
    const {alignment,targets} = targetsFor(stream,checked.events);
    if (!alignment.usable) { dropped.unusable++; continue; }
    dropped.ambiguousPhones += alignment.targets.filter(t => t.ambiguous).length;
    splits[record.split].push({id:record.id,source:record.source.kind,text:record.text,direction:record.direction,
      directionClass:record.directionClass,paraphrase:record.paraphrase ?? paraphraseOf.get(record.text + "\u0000" + record.direction) ?? null,dirTokens:directionTokens(record.direction),
      dirAug:record.split === "train" && record.directionClass ? augmentationPool(record.directionClass).map(directionTokens) : [],
      ...inputFeatures(stream),...targets});
    kept++;
  }
}
engine.dispose();
writeFileSync(values.out,JSON.stringify({splits,dropped,kept}));
console.log(JSON.stringify({kept,dropped,sizes:Object.fromEntries(Object.entries(splits).map(([k,v]) => [k,v.length]))}));
