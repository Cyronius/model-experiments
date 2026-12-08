// Align the deterministic phone stream to a teacher score and derive phone-level targets. 2026-12-01
import {isVowel} from "./contract.mjs";

const near = [["i","ɪ"],["u","ʊ"],["ɛ","æ"],["ɑ","ɔ"],["ə","ʌ"],["ə","ɪ"],["ɝ","ə"],["ɝ","ɹ"],["ɔ","oʊ"],["ɑ","ʌ"],["ɛ","eɪ"],["ɪ","ɛ"]];
const voicing = [["s","z"],["ʃ","ʒ"],["f","v"],["θ","ð"],["p","b"],["t","d"],["k","ɡ"],["tʃ","dʒ"],["n","ŋ"]];
const pairs = list => new Set(list.flatMap(([a,b]) => [a + "|" + b,b + "|" + a]));
const nearPairs = pairs(near);
const voicingPairs = pairs(voicing);
const INDEL = 15;

function substitution(a,b) {
  if (a === b) return 0;
  const key = a + "|" + b;
  if (nearPairs.has(key)) return 6;
  if (voicingPairs.has(key)) return 8;
  return isVowel(a) === isVowel(b) ? 16 : 30;
}

export function alignPhones(reference,observed) {
  const rows = reference.length + 1;
  const cols = observed.length + 1;
  const cost = Array.from({length:rows},() => new Array(cols).fill(Infinity));
  const forward = Array.from({length:rows},() => new Array(cols).fill(0));
  cost[0][0] = 0;
  forward[0][0] = 1;
  const steps = (i,j) => [
    i > 0 && j > 0 && [i - 1,j - 1,substitution(reference[i - 1],observed[j - 1])],
    i > 0 && [i - 1,j,INDEL],
    j > 0 && [i,j - 1,INDEL],
  ].filter(Boolean);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      if (!i && !j) continue;
      const options = steps(i,j).map(([pi,pj,step]) => [pi,pj,cost[pi][pj] + step]);
      const best = Math.min(...options.map(option => option[2]));
      cost[i][j] = best;
      forward[i][j] = options.filter(option => option[2] === best).reduce((sum,[pi,pj]) => sum + forward[pi][pj],0);
    }
  }
  const backward = Array.from({length:rows},() => new Array(cols).fill(0));
  backward[rows - 1][cols - 1] = 1;
  for (let i = rows - 1; i >= 0; i--) {
    for (let j = cols - 1; j >= 0; j--) {
      for (const [ni,nj,step] of [[i + 1,j + 1,i < rows - 1 && j < cols - 1 ? substitution(reference[i],observed[j]) : 0],
        [i + 1,j,INDEL],[i,j + 1,INDEL]]) {
        if (ni < rows && nj < cols && cost[i][j] + step === cost[ni][nj]) backward[i][j] += backward[ni][nj];
      }
    }
  }
  const total = forward[rows - 1][cols - 1];
  const ops = [];
  let i = rows - 1;
  let j = cols - 1;
  while (i || j) {
    const [pi,pj,step] = steps(i,j).find(([pi,pj,step]) => cost[pi][pj] + step === cost[i][j]);
    const unique = forward[pi][pj] * backward[i][j] === total;
    ops.push({
      op:pi === i ? "ins" : pj === j ? "del" : step === 0 ? "match" : "sub",
      ref:pi === i ? null : i - 1, obs:pj === j ? null : j - 1, ambiguous:!unique,
    });
    [i,j] = [pi,pj];
  }
  return {ops:ops.reverse(), cost:cost[rows - 1][cols - 1], optimalPaths:total};
}

// Below this the whole example is dropped; above it, unmatched or ambiguous phones are masked one by one.
export const MIN_MATCH_RATE = 0.6;

// Teacher events use the internal form. Returns diagnostics plus per-phone targets and per-word pause labels.
export function alignTeacher(stream,events) {
  const teacher = events.filter(event => event.type === "phone");
  const {ops,cost,optimalPaths} = alignPhones(stream.phones.map(p => p.phone),teacher.map(e => e.phone));
  const count = kind => ops.filter(op => op.op === kind).length;
  const counts = {match:count("match"),sub:count("sub"),ins:count("ins"),del:count("del")};
  const matchRate = counts.match / Math.max(1,stream.phones.length,teacher.length);
  const unmapped = stream.unmapped.length;
  const usable = matchRate >= MIN_MATCH_RATE && !unmapped;
  const byRef = new Map(ops.filter(op => op.ref !== null).map(op => [op.ref,op]));
  const targets = stream.phones.map((phone,index) => {
    const op = byRef.get(index);
    const exact = op?.op === "match" && !op.ambiguous;
    const event = op?.obs === null || op === undefined ? null : teacher[op.obs];
    return {index, phone:phone.phone, matched:exact && usable,
      observed:event?.phone ?? null, ms:event?.ms ?? null, pitch:event?.pitch ?? null, ambiguous:Boolean(op?.ambiguous)};
  });
  const teacherIndexOfPhone = [];
  for (const [position,event] of events.entries()) if (event.type === "phone") teacherIndexOfPhone.push(position);
  const refOfTeacher = new Map(ops.filter(op => op.obs !== null && op.ref !== null).map(op => [op.obs,op.ref]));
  const pauseAfterWord = stream.words.map(() => 0);
  const pauseDiagnostics = {leading:0,insideWord:0,unplaced:0};
  let phonesSeen = 0;
  for (const event of events) {
    if (event.type === "phone") {
      phonesSeen++;
      continue;
    }
    if (!phonesSeen) {
      pauseDiagnostics.leading++;
      continue;
    }
    const refIndex = refOfTeacher.get(phonesSeen - 1);
    if (refIndex === undefined) {
      pauseDiagnostics.unplaced++;
      continue;
    }
    const word = stream.words.findIndex(w => refIndex >= w.start && refIndex < w.end);
    if (refIndex === stream.words[word].end - 1) pauseAfterWord[word] += event.ms;
    else pauseDiagnostics.insideWord++;
  }
  const disagreements = ops.filter(op => op.op !== "match").map(op => ({
    op:op.op, expected:op.ref === null ? null : stream.phones[op.ref].phone,
    observed:op.obs === null ? null : teacher[op.obs].phone, word:op.ref === null ? null : stream.phones[op.ref].word,
  }));
  return {usable, matchRate:Number(matchRate.toFixed(4)), counts, cost, optimalPaths,
    ambiguousOps:ops.filter(op => op.ambiguous).length, unmappedCodes:stream.unmapped,
    pauses:pauseDiagnostics, pauseAfterWord, disagreements, targets};
}
