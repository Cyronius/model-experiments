// Builds the teacher request list: split by source text first, then expand delivery directions. 2026-12-01
import {readFileSync} from "node:fs";
import {directionClasses, lexicon, sha, splitOf} from "./text.mjs";

const load = name => JSON.parse(readFileSync(new URL(`../corpus/${name}.json`,import.meta.url),"utf8"));
export const corpusTexts = () => Object.entries(load("texts")).flatMap(([tag,list]) => list.map(text => ({text,tag})));
const paraphrases = load("directions");
const TRAIN_PARAPHRASES = 4;

// Train texts use one rotating training paraphrase per class. Val and test texts also get the
// two held-out paraphrases, which no train text uses.
export function buildRequests({splits = ["train","val","test"]} = {}) {
  const requests = [];
  for (const {text,tag} of corpusTexts()) {
    const split = splitOf(text);
    if (!splits.includes(split)) continue;
    for (const name of directionClasses) {
      const list = paraphrases[name];
      const pick = parseInt(sha(text + name,6),16) % TRAIN_PARAPHRASES;
      requests.push({text,tag,split,direction:list[pick],directionClass:name,paraphrase:pick});
      if (split !== "train") {
        for (let held = TRAIN_PARAPHRASES; held < list.length; held++) {
          requests.push({text,tag,split,direction:list[held],directionClass:name,paraphrase:held});
        }
      }
    }
  }
  return requests;
}

const heldOutWords = new Set(Object.values(paraphrases).flatMap(list => list.slice(TRAIN_PARAPHRASES))
  .flatMap(text => text.toLowerCase().match(/[a-z]+/g)));
const templates = [
  w => `Speak ${w[0]}.`, w => `${w[0]} and ${w[1]}.`, w => `Say it in a ${w[0]} voice.`,
  w => `A ${w[0]}, ${w[1]} delivery.`, w => `${w[0]}, ${w[1]}, ${w[2]}.`, w => `Read this ${w[0]} and ${w[1]}.`,
];

// Same-class wordings for consistency augmentation. Words from the held-out paraphrases are excluded.
export function augmentationPool(directionClass,count = 16) {
  const words = lexicon[directionClass].filter(word => !heldOutWords.has(word));
  return Array.from({length:count},(_,i) => {
    const pick = offset => words[parseInt(sha(`${directionClass}${i}${offset}`,6),16) % words.length];
    return templates[i % templates.length]([pick(0),pick(1),pick(2)]);
  });
}
