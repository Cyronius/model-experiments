// Text and direction normalization for teacher inputs. 2026-12-01
import {createHash} from "node:crypto";

export const directionClasses = ["neutral","calm","deadpan","emphatic"];

export const lexicon = {
  neutral:["neutral","plain","normal","natural","naturally","conversational","even","default","standard","ordinary","regular"],
  calm:["calm","calmly","soothing","gentle","gently","soft","softly","relaxed","slow","slowly","quiet","quietly","peaceful","serene","mellow","unhurried"],
  deadpan:["deadpan","flat","monotone","robotic","expressionless","emotionless","dry","unemotional","monotonous","affectless"],
  emphatic:["emphatic","emphatically","emphasis","emphasize","forceful","forcefully","urgent","urgently","excited","intense","intensely","insistent","passionate","energetic","strong","strongly","punchy","dramatic"],
};

export const DIRECTION_BUCKETS = 1024;

const fnv = text => {
  let hash = 0x811c9dc5;
  for (const byte of Buffer.from(text)) hash = Math.imul(hash ^ byte,0x01000193) >>> 0;
  return hash % DIRECTION_BUCKETS;
};

// Each word plus its character trigrams, so "calm", "calmly" and "calming" share features.
export function directionTokens(direction) {
  const words = String(direction ?? "").toLowerCase().match(/[a-z]+/g) ?? [];
  return words.flatMap(word => {
    const padded = `<${word}>`;
    return [fnv(word),...Array.from({length:Math.max(0,padded.length - 2)},(_,i) => fnv(padded.slice(i,i + 3)))];
  }).slice(0,96);
}

export function normalizeText(text) {
  return String(text).normalize("NFKC")
    .replace(/[\u2018\u2019]/g,"'").replace(/[\u201c\u201d]/g,'"')
    .replace(/[\u2013\u2014]/g," - ").replace(/\u2026/g,"...")
    .replace(/\s+/g," ").trim();
}

export function classifyDirection(direction) {
  const words = String(direction ?? "").toLowerCase().match(/[a-z]+/g) ?? [];
  const hits = Object.fromEntries(directionClasses.map(name =>
    [name, words.filter(word => lexicon[name].includes(word))]));
  const scores = directionClasses.map(name => [name,hits[name].length]).sort((a,b) => b[1] - a[1]);
  if (!scores[0][1]) return {class:null, reason:"no keyword", hits};
  if (scores[1][1] === scores[0][1]) return {class:null, reason:"tie", hits};
  return {class:scores[0][0], hits};
}

// Digits collapse so numeral-only variants of one template land in one split.
export const textKey = text => normalizeText(text).toLowerCase().replace(/\d+/g,"#").replace(/[^a-z#]+/g," ").trim();

export const sha = (value,length = 16) =>
  createHash("sha256").update(typeof value === "string" ? value : JSON.stringify(value)).digest("hex").slice(0,length);

export function splitOf(text,{valPercent = 10,testPercent = 10} = {}) {
  const bucket = parseInt(sha(textKey(text),8),16) % 100;
  return bucket < testPercent ? "test" : bucket < testPercent + valPercent ? "val" : "train";
}
