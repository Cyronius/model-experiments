// Model inputs and training targets for one example. 2026-12-01
import {phoneInventory} from "./contract.mjs";
import {prior} from "./baseline.mjs";
import {alignTeacher} from "./align.mjs";

export const PUNCT = ["none","comma","period","question","exclaim","unknown"];
export const BASE_HZ = 145;
export const cents = hz => 1200 * Math.log2(hz / BASE_HZ);
export const hzOf = value => Math.round(BASE_HZ * 2 ** (value / 1200));

export function inputFeatures(stream) {
  const wordOf = phone => stream.words[phone.word];
  return {
    phone:stream.phones.map(p => phoneInventory.indexOf(p.phone)),
    stress:stream.phones.map(p => p.stress),
    wordFirst:stream.phones.map((p,i) => Number(i === wordOf(p).start)),
    wordLast:stream.phones.map((p,i) => Number(i === wordOf(p).end - 1)),
    clauseFinal:stream.phones.map(p => Number(wordOf(p).clauseFinal)),
    sentenceFinal:stream.phones.map(p => Number(Boolean(wordOf(p).sentenceFinal))),
    punct:stream.phones.map(p => PUNCT.indexOf(wordOf(p).punctuation)),
    prior:stream.phones.map(p => prior(p.phone)),
  };
}

// Targets exist only where the phone aligned exactly and unambiguously; everything else is masked out.
export function targetsFor(stream,events) {
  const alignment = alignTeacher(stream,events);
  const n = stream.phones.length;
  const durMs = new Array(n).fill(0);
  const durMask = new Array(n).fill(0);
  const pitch = Array.from({length:n},() => [0,0]);
  const pitchMask = new Array(n).fill(0);
  const pauseMs = new Array(n).fill(0);
  const pauseMask = new Array(n).fill(0);
  for (const t of alignment.targets) {
    if (!t.matched) continue;
    durMs[t.index] = t.ms;
    durMask[t.index] = 1;
    if (stream.phones[t.index].vowel && t.pitch?.length) {
      pitch[t.index] = [cents(t.pitch[0][1]),cents(t.pitch.at(-1)[1])];
      pitchMask[t.index] = 1;
    }
  }
  for (const [w,word] of stream.words.entries()) {
    const last = word.end - 1;
    if (!alignment.targets[last].matched) continue;
    pauseMs[last] = alignment.pauseAfterWord[w];
    pauseMask[last] = 1;
  }
  return {alignment,targets:{durMs,durMask,pitch,pitchMask,pauseMs,pauseMask}};
}
