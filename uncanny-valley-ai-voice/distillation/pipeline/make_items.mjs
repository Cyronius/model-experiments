// Held-out evaluation items: each holdout sentence with one direction, rotating classes and all six paraphrases. 2026-12-04
import {readFileSync, writeFileSync} from "node:fs";
import {directionClasses} from "../score/lib/text.mjs";
const directions = JSON.parse(readFileSync(new URL("../score/corpus/directions.json",import.meta.url),"utf8"));
const lines = readFileSync(new URL("holdout.txt",import.meta.url),"utf8").trim().split("\n");
const items = lines.map((text,i) => {
  const cls = directionClasses[i % 4], list = directions[cls], pick = Math.floor(i / 4) % list.length;
  return {id:`h${String(i).padStart(2,"0")}`, text, direction:list[pick], directionClass:cls, paraphrase:pick};
});
writeFileSync(new URL("items.jsonl",import.meta.url),items.map(x => JSON.stringify(x)).join("\n") + "\n");
console.log(items.length,"items");
