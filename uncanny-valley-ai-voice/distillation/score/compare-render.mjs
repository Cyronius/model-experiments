// Render baseline, cached Qwen, and student scores for the same inputs through one renderer. 2026-12-01
import {mkdirSync, readFileSync, writeFileSync} from "node:fs";
import {parseArgs} from "node:util";
import {renderWav} from "../../score-generator/render.mjs";
import {baselineScore} from "./lib/baseline.mjs";
import {getRenderer, validateScore} from "./lib/contract.mjs";
import {phoneStream} from "./lib/phones.mjs";
import {generate, loadStudent} from "./lib/student.mjs";

const {values} = parseArgs({options:{model:{type:"string"},cache:{type:"string"},out:{type:"string",default:"out/compare"}}});
mkdirSync(values.out,{recursive:true});
const engine = await getRenderer().bundledEngine();
const model = loadStudent(values.model);
const rows = [];
try {
  for (const line of readFileSync(values.cache,"utf8").split("\n").filter(Boolean)) {
    const record = JSON.parse(line);
    if (record.failed) continue;
    const stream = phoneStream(engine,record.text);
    const inputs = {
      baseline:baselineScore(stream,record.directionClass ?? "neutral"),
      qwen:record.score,
      student:generate(model,stream,record.direction).text,
    };
    for (const [system,score] of Object.entries(inputs)) {
      const checked = validateScore(score);
      const started = performance.now();
      const wav = await renderWav(Buffer.from(score));
      const name = `${values.out}/${record.id}-${system}`;
      writeFileSync(name + ".score",score + "\n");
      writeFileSync(name + ".wav",wav);
      rows.push({text:record.text,direction:record.direction,system,totalMs:checked.totalMs,
        phones:checked.events.filter(e => e.type === "phone").length,pauses:checked.events.filter(e => e.type === "pause").length,
        renderMs:Math.round(performance.now() - started),file:name + ".wav"});
    }
  }
} finally {
  engine.dispose();
}
writeFileSync("results/compare-render.json",JSON.stringify(rows,null,2) + "\n");
console.table(rows.map(({file,...row}) => row));
