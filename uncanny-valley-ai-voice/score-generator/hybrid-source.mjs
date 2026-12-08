import {readFileSync} from "node:fs";
import {loadRenderer,renderWav} from "./render.mjs";
import {durationReference} from "./phoneme-durations.mjs";

const aliases = {
  "U@":["U"], "@2":["@"], "I#":["I"], "a#":["@"], "3":["3:"],
  "0":["A:"], "r-":["r"], "@L":["@","l"], i:["i:"], "o@":["O:","r"],
  "@-":["@"], "I2":["I"], "t#":["t"], "d#":["d"],
};

function measureSentence(engine,text,rate,names) {
  const audio = engine.synthesize(text,{rate});
  const marks = audio.events.filter(e => e.type === "phoneme");
  const events = [];
  for (const [i,event] of marks.entries()) {
    const raw = event.phoneme;
    const duration = (marks[i + 1]?.audioPosition ?? audio.duration * 1000) - event.audioPosition;
    if (raw.startsWith("_")) {
      if (duration >= 45 && events.at(-1)?.kind === "phone") {
        events.push({kind:"pause",ms:Math.min(200,Math.round(duration))});
      }
    } else if (raw !== ";") {
      const label = raw.replace(/^['%,]+/,"");
      const codes = aliases[label] ?? [label];
      for (const [part,code] of codes.entries()) {
        const fraction = codes.length === 1 ? 1 : part === 0 ? .67 : .33;
        events.push({kind:"phone",phone:names.get(code) ?? null,ms:Math.max(20,Math.round(duration * fraction)),
          stressed:raw.startsWith("'")});
      }
    }
  }
  return events;
}

const input = readFileSync(0);
try {
  if (process.argv[2] === "render") {
    process.stdout.write(await renderWav(input));
  } else {
    const {text,rate} = JSON.parse(input);
    const {bundledEngine,espeakPhones,phones} = loadRenderer();
    const engine = await bundledEngine();
    try {
      const names = new Map(espeakPhones.map((phone,i) => [phone,phones[i][0]]));
      const textParts = new Intl.Segmenter("en",{granularity:"sentence"}).segment(text);
      const sentences = [...textParts].map(({segment}) => segment.trim()).filter(Boolean)
        .map(text => ({text,events:measureSentence(engine,text,rate,names)}));
      const averages = Object.fromEntries(Object.entries(durationReference.phonemes).map(([phone,row]) => [phone,row.meanMs]));
      const vowels = phones.filter(([,data]) => data.voice === 1).map(([phone]) => phone);
      process.stdout.write(JSON.stringify({sentences,averages,vowels}));
    } finally {
      engine.dispose();
    }
  }
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
