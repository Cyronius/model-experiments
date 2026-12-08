// Deterministic eSpeak phone stream mapped to the v1 score inventory. 2026-12-01
import {getRenderer, isVowel} from "./contract.mjs";
import {normalizeText} from "./text.mjs";

const direct = new Map(getRenderer().espeakPhones.map((code,id) => [code,getRenderer().phones[id][0]]));
const alias = {
  "@2":["ə"], "a#":["ə"], "i":["i"], "I#":["ɪ"], "I2":["ɪ"], "aa":["æ"], "3":["ɝ"],
  "O2":["ɔ"], "0":["ɑ"], "t#":["t"], "d#":["d"], "t2":["t"], "r-":["ɹ"], "@L":["ə","l"],
  "@-":["ə"], "aI@":["aɪ","ə"], "aI3":["aɪ","ɝ"], "aU@":["aʊ","ɝ"], "U@":["ʊ","ɹ"], "o@":["ɔ","ɹ"], "A@":["ɑ","ɹ"], "e@":["ɛ","ɹ"], "O@":["ɔ","ɹ"],
};
const skipped = /^(;|_.*|\(.*)$/;

function expand(code,next) {
  if (code === "i@") return next === undefined ? ["ɪ","ɹ"] : next === "r" || next === "r-" ? ["ɪ"] : ["i","ə"];
  if (code === "i@3") return ["ɪ","ɹ"];   // "hear", "years": /ɪɹ/ as the hybrid has it (2026-12-04)
  // 2026-12-04: en-us "aa" is the BATH vowel /æ/ (eSpeak's own IPA says æ; it was mapped to ɑ), and "U@" is /ʊɹ/
  // ("sure"), as Piper and the hybrid have them; both mismatches showed up against the hybrid's phones.
  const rhotic = ["o@","A@","e@","O@","U@"].includes(code) && (next === "r" || next === "r-");
  const phones = alias[code] ?? (direct.has(code) ? [direct.get(code)] : null);
  return rhotic ? phones.slice(0,1) : phones;
}

const punctuationOf = token => {
  const tail = /[^A-Za-z0-9']+$/.exec(token)?.[0] ?? "";
  if (/\?/.test(tail)) return "question";
  if (/!/.test(tail)) return "exclaim";
  if (/\.\.\.|\.$/.test(tail)) return "period";
  if (/[,;:]|-/.test(tail)) return "comma";
  return "none";
};

// Returns the phone stream plus word and clause structure. Punctuation per word needs
// eSpeak and whitespace tokens to agree on the word count; otherwise only breaks are known.
export function phoneStream(engine,input) {
  const text = normalizeText(input);
  const raw = engine.phonemes(text,{ipa:false,separator:"|"});
  const tokens = text.split(" ");
  const phones = [];
  const words = [];
  const unmapped = [];
  const clauses = raw.split("\n").filter(Boolean);
  const wordsPerClause = clauses.map(clause => clause.split(/\s+/).filter(Boolean));
  const wordCount = wordsPerClause.flat().length;
  const tokenMatch = tokens.length === wordCount;
  let wordIndex = 0;
  for (const [clauseIndex,clauseWords] of wordsPerClause.entries()) {
    for (const [inClause,word] of clauseWords.entries()) {
      const codes = word.split("|").filter(Boolean);
      const wordStart = phones.length;
      for (const [position,full] of codes.entries()) {
        const marker = /^['%,]*/.exec(full)[0];
        const code = full.slice(marker.length);
        if (!code || skipped.test(code)) continue;
        const mapped = expand(code,codes[position + 1]?.replace(/^['%,]+/,""));
        if (!mapped) {
          unmapped.push(code);
          continue;
        }
        for (const [part,phone] of mapped.entries()) {
          phones.push({phone, stress:part === 0 && marker.includes("'") ? 2 : part === 0 && marker.includes(",") ? 1 : 0,
            word:wordIndex, clause:clauseIndex, vowel:isVowel(phone)});
        }
      }
      if (phones.length === wordStart) continue;
      words.push({index:wordIndex, clause:clauseIndex, start:wordStart, end:phones.length,
        clauseFinal:inClause === clauseWords.length - 1,
        punctuation:tokenMatch ? punctuationOf(tokens[wordIndex]) : "unknown"});
      wordIndex++;
    }
  }
  const last = words.at(-1);
  if (last) last.sentenceFinal = true;
  return {text, raw, phones, words, unmapped, punctuationMapped:tokenMatch};
}
