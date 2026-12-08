// Check the JS runtime against torch outputs for the same weights. Exits 1 on mismatch. 2026-12-01
import {readFileSync} from "node:fs";
import {parseArgs} from "node:util";
import {forward, loadStudent} from "./lib/student.mjs";

const {values} = parseArgs({options:{model:{type:"string"},data:{type:"string"},torch:{type:"string"}}});
const model = loadStudent(values.model);
const items = Object.fromEntries(JSON.parse(readFileSync(values.data,"utf8")).splits.val.map(x => [x.id,x]));
let worst = 0;
for (const reference of JSON.parse(readFileSync(values.torch,"utf8"))) {
  const item = items[reference.id];
  const rows = forward(model,item,item.dirTokens);
  for (const [i,row] of rows.entries()) row.forEach((v,j) => { worst = Math.max(worst,Math.abs(v - reference.outputs[i][j])); });
}
console.log(`max abs difference ${worst.toExponential(2)}`);
process.exitCode = worst < 1e-3 ? 0 : 1;
