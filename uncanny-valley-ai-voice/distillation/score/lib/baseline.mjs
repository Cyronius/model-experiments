// Heuristic baseline: duration priors plus fixed direction styles; the student must beat or explain it. 2026-12-01
import {durationReference} from "../../../score-generator/phoneme-durations.mjs";
import {isVoiced, isVowel, serialize} from "./contract.mjs";

export const prior = phone => durationReference.phonemes[phone].meanMs;

export const styles = {
  neutral:{rate:1, stressGain:1.12, finalGain:1.2, pause:{comma:150,period:260,question:260,exclaim:260,break:130}, base:145, stress:155, fall:-6, bendStress:0},
  calm:{rate:1.18, stressGain:1.05, finalGain:1.3, pause:{comma:220,period:380,question:380,exclaim:380,break:200}, base:135, stress:140, fall:-12, bendStress:0},
  deadpan:{rate:1, stressGain:1, finalGain:1, pause:{comma:120,period:220,question:220,exclaim:220,break:110}, base:145, stress:145, fall:0, bendStress:0},
  emphatic:{rate:0.92, stressGain:1.3, finalGain:1.25, pause:{comma:170,period:300,question:300,exclaim:320,break:150}, base:155, stress:195, fall:-15, bendStress:20},
};

// Per-phone duration prior, scaled by style, stress, and phrase-final lengthening.
export function priorDuration(stream,index,style) {
  const phone = stream.phones[index];
  const word = stream.words[phone.word];
  let ms = prior(phone.phone) * style.rate;
  if (phone.stress === 2) ms *= style.stressGain;
  if (word.clauseFinal && phone.vowel && index >= word.end - 2) ms *= style.finalGain;
  return Math.max(20,Math.round(ms));
}

export function baselineEvents(stream,directionClass = "neutral") {
  const style = styles[directionClass ?? "neutral"] ?? styles.neutral;
  const events = [];
  const vowelTotal = stream.phones.filter(p => p.vowel).length;
  let vowelSeen = 0;
  for (const [index,phone] of stream.phones.entries()) {
    let pitch = [];
    if (isVoiced(phone.phone) && phone.vowel) {
      const slope = style.fall * vowelSeen / Math.max(1,vowelTotal - 1);
      const hz = Math.round((phone.stress === 2 ? style.stress : style.base) * 2 ** (slope / 100));
      pitch = style.bendStress && phone.stress === 2
        ? [[0,hz - style.bendStress],[100,hz + style.bendStress]] : [[0,hz]];
      vowelSeen++;
    }
    events.push({type:"phone", phone:phone.phone, ms:priorDuration(stream,index,style), pitch});
    const word = stream.words[phone.word];
    if (index === word.end - 1) {
      const kind = word.sentenceFinal ? null : word.punctuation !== "none" && word.punctuation !== "unknown"
        ? word.punctuation : word.clauseFinal ? "break" : null;
      if (kind && !word.sentenceFinal) events.push({type:"pause", ms:style.pause[kind]});
    }
  }
  return events;
}

export const baselineScore = (stream,directionClass) => serialize(baselineEvents(stream,directionClass));
