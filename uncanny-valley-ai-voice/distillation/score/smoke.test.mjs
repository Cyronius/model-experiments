// Offline smoke test for the score student pipeline: no server, GPU, or network. 2026-12-01
import assert from "node:assert/strict";
import {mkdtempSync, readFileSync, rmSync} from "node:fs";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath} from "node:url";
import {spawnSync} from "node:child_process";
import {after, before, describe, it} from "node:test";
import {renderWav} from "../../score-generator/render.mjs";
import {alignPhones, alignTeacher} from "./lib/align.mjs";
import {baselineEvents, baselineScore, prior} from "./lib/baseline.mjs";
import {getRenderer, isVowel, phoneInventory, renderText, serialize, validateScore} from "./lib/contract.mjs";
import {phoneStream} from "./lib/phones.mjs";
import {buildRecord, cacheKey, labelOne, readCache} from "./lib/teacher.mjs";
import {buildRequest as buildPhoneRequest} from "./lib/teacher-phones.mjs";
import {decode, forward, generate, loadStudent} from "./lib/student.mjs";
import {classifyDirection, directionTokens, normalizeText, splitOf, textKey} from "./lib/text.mjs";

const preset = new URL("../../voice-presets/uncanny-valley-ai-voice/",import.meta.url);
const referenceText = readFileSync(new URL("reference.txt",preset),"utf8");
const referenceScore = readFileSync(new URL("reference.score",preset),"utf8");
let engine;
let dir;

before(async () => {
  engine = await getRenderer().bundledEngine();
  dir = mkdtempSync(join(tmpdir(),"score-smoke-"));
});
after(() => {
  engine.dispose();
  rmSync(dir,{recursive:true,force:true});
});

describe("score contract", () => {
  it("parses the reference fixture and reports the generator event cap separately", () => {
    const result = validateScore(referenceScore);
    assert.equal(result.ok,true);
    assert.equal(result.events.length,206);
    assert.equal(result.totalMs,16666);
    assert.equal(result.generator.ok,false);
    assert.match(result.generator.error,/event count/);
  });

  it("round-trips events through serialize and the renderer parser", () => {
    const events = [
      {type:"phone",phone:"h",ms:75,pitch:[]},
      {type:"phone",phone:"ɛ",ms:130,pitch:[[0,145],[60,150],[100,140]]},
      {type:"pause",ms:145},
      {type:"phone",phone:"oʊ",ms:235,pitch:[[0,160]]},
    ];
    const result = validateScore(serialize(events));
    assert.equal(result.ok,true);
    assert.deepEqual(result.events,events);
    assert.equal(result.generator.text,serialize(events));
  });

  for (const [name,text] of Object.entries({
    "unknown phone":"score 1 robot\nphone /x/ 80ms\nend",
    "missing end":"score 1 robot\nphone /h/ 80ms",
    "pitch not increasing":"score 1 robot\nphone /i/ 80ms 50%=140Hz 50%=150Hz\nend",
    "over 30 seconds":"score 1 robot\n" + "pause 10000ms\n".repeat(4) + "end",
  })) {
    it(`renderer rejects ${name}`,() => assert.equal(validateScore(text).ok,false));
  }

  it("generator contract rejects pitch on an unvoiced phone that the renderer accepts",() => {
    const result = validateScore("score 1 robot\nphone /s/ 90ms 0%=145Hz\nend");
    assert.equal(result.ok,true);
    assert.equal(result.generator.ok,false);
    assert.match(result.generator.error,/Unvoiced/);
  });
});

describe("normalization", () => {
  it("folds quotes, dashes, ellipses, and whitespace",() => {
    assert.equal(normalizeText("  It\u2019s   \u201cready\u201d \u2014 now\u2026 "),`It's "ready" - now...`);
  });

  it("maps direction paraphrases to one class each",() => {
    const cases = {
      neutral:["Speak in a neutral, conversational way","plain and natural"],
      calm:["Speak calmly and softly","a gentle, relaxed, unhurried delivery"],
      deadpan:["Speak in a low, flat voice","deadpan monotone, like a robot"],
      emphatic:["Speak with strong emphasis","urgent, forceful and intense"],
    };
    for (const [name,list] of Object.entries(cases)) {
      for (const direction of list) assert.equal(classifyDirection(direction).class,name,direction);
    }
  });

  it("leaves unknown or conflicting directions unclassified",() => {
    assert.equal(classifyDirection("Sing it like a pirate").class,null);
    assert.equal(classifyDirection("calm but forceful").class,null);
  });

  it("splits by source text, not by direction or numeral variant",() => {
    assert.equal(splitOf("I have 3 cats."),splitOf("I have 47 cats!"));
    assert.equal(textKey("I have 3 cats."),textKey("I have 47 cats"));
    const splits = new Set(Array.from({length:200},(_,i) => splitOf("Sentence number " + "x".repeat(i))));
    assert.deepEqual([...splits].sort(),["test","train","val"]);
  });
});

describe("phone stream", () => {
  it("keeps word and clause structure and punctuation",() => {
    const stream = phoneStream(engine,"Hello, robot.");
    assert.equal(stream.phones.map(p => p.phone).join(" "),"h ə l oʊ ɹ oʊ b ɑ t");
    assert.deepEqual(stream.words.map(w => [w.start,w.end,w.clauseFinal,w.punctuation]),
      [[0,4,true,"comma"],[4,9,true,"period"]]);
    assert.equal(stream.words[1].sentenceFinal,true);
    assert.equal(stream.phones[3].stress,2);
  });

  it("expands numerals and abbreviations",() => {
    const phones = phoneStream(engine,"I have 3 cats, Dr. Smith's.").phones.map(p => p.phone).join(" ");
    assert.match(phones,/θ ɹ i k æ t s/);
    assert.match(phones,/d ɑ k t ɝ/);
  });

  it("maps names and exceptions without unmapped codes and only to the score inventory",() => {
    const inputs = ["Nguyen and Siobhan met Xavier at the U.S. embassy.","Is it real? Zero here.",
      "The robot's name is R2-D2; it costs $4.50!","Call 555-0134 on 12/25/2024 at 3:45pm."];
    for (const input of inputs) {
      const stream = phoneStream(engine,input);
      assert.deepEqual(stream.unmapped,[],input);
      assert.ok(stream.phones.length > 10,input);
      assert.ok(stream.phones.every(p => phoneInventory.includes(p.phone)),input);
    }
  });

  it("maps eSpeak composite vowel codes seen in the corpus",() => {
    const inputs = ["The path winds through tall quiet trees.","Wednesday is when the choir rehearses."];
    for (const input of inputs) assert.deepEqual(phoneStream(engine,input).unmapped,[],input);
  });

  it("flags punctuation as unknown when eSpeak and text disagree on word count",() => {
    assert.equal(phoneStream(engine,"It costs $4.50!").punctuationMapped,false);
  });
});

describe("alignment", () => {
  it("matches the reference fixture exactly, so its labels are eSpeak-derived",() => {
    const stream = phoneStream(engine,referenceText);
    const result = alignTeacher(stream,validateScore(referenceScore).events);
    assert.equal(result.usable,true);
    assert.deepEqual(result.counts,{match:197,sub:0,ins:0,del:0});
    assert.equal(result.optimalPaths,1);
    assert.equal(result.pauseAfterWord.filter(Boolean).length,9);
    assert.equal(result.pauseAfterWord.at(-1),200);
    assert.ok(result.targets.every(t => t.matched));
  });

  it("reports substitution, insertion, and deletion",() => {
    const {ops} = alignPhones(["h","ə","l","oʊ"],["h","l","oʊ","t"]);
    assert.deepEqual(ops.map(o => o.op),["match","del","match","match","ins"]);
    const sub = alignPhones(["s","ɪ","t"],["z","ɪ","t"]);
    assert.deepEqual(sub.ops.map(o => o.op),["sub","match","match"]);
    assert.equal(alignPhones(["a"],[]).ops[0].op,"del");
  });

  it("marks repeated phones as ambiguous and excludes them from regression",() => {
    const {ops} = alignPhones(["ɑ","n","n","b"],["ɑ","n","b"]);
    assert.deepEqual(ops.map(o => o.ambiguous),[false,true,true,false]);
  });

  it("excludes a whole example when too few phones match, and keeps the disagreements",() => {
    const stream = phoneStream(engine,"Hello, robot.");
    const events = baselineEvents(stream,"neutral").map(e => e.type === "phone" ? {...e,phone:"s",pitch:[]} : e);
    const result = alignTeacher(stream,events);
    assert.equal(result.usable,false);
    assert.ok(result.disagreements.length > 0);
    assert.ok(result.targets.every(t => !t.matched));
  });

  it("counts inserted phones against the match rate and masks the repeated word",() => {
    const stream = phoneStream(engine,"The lights are steady.");
    const events = baselineEvents(stream,"neutral");
    events.splice(6,0,...events.slice(2,6));
    const result = alignTeacher(stream,events);
    assert.equal(result.counts.ins,4);
    assert.ok(result.matchRate < 1);
    assert.ok(result.ambiguousOps > 0);
    assert.equal(result.targets.slice(2,5).every(t => !t.matched),true);
    assert.equal(result.targets.at(-1).matched,true);
  });

  it("places a teacher pause after the right word and flags a mid-word pause",() => {
    const stream = phoneStream(engine,"Hello, robot.");
    const events = baselineEvents(stream,"deadpan");
    const comma = events.findIndex(e => e.type === "pause");
    assert.ok(comma > 0);
    assert.equal(alignTeacher(stream,events).pauseAfterWord[0],120);
    events.splice(comma,1,{type:"pause",ms:90});
    events.splice(2,0,{type:"pause",ms:50});
    const result = alignTeacher(stream,events);
    assert.equal(result.pauses.insideWord,1);
    assert.equal(result.pauseAfterWord[0],90);
  });
});

describe("heuristic baseline", () => {
  const stream = () => phoneStream(engine,"The lights are steady. Wait, really?");

  it("is deterministic, valid for every direction class, and uses the duration prior",() => {
    for (const name of ["neutral","calm","deadpan","emphatic"]) {
      const text = baselineScore(stream(),name);
      assert.equal(text,baselineScore(stream(),name));
      const result = validateScore(text);
      assert.equal(result.ok && result.generator.ok,true,name);
    }
    const events = baselineEvents(stream(),"deadpan");
    const s = stream();
    const index = s.phones.findIndex(p => p.phone === "ð");
    assert.equal(events.filter(e => e.type === "phone")[index].ms,Math.round(prior("ð")));
  });

  it("responds to direction in pitch range, pace, and pauses",() => {
    const measure = name => {
      const events = baselineEvents(stream(),name);
      const hz = events.flatMap(e => e.type === "phone" ? e.pitch.map(p => p[1]) : []);
      return {range:Math.max(...hz) - Math.min(...hz),total:events.reduce((sum,e) => sum + e.ms,0)};
    };
    assert.equal(measure("deadpan").range,0);
    assert.ok(measure("emphatic").range > 30);
    assert.ok(measure("calm").total > measure("neutral").total * 1.1);
  });
});

describe("teacher cache", () => {
  const env = {OPENAI_BASE_URL:"http://127.0.0.1:9/v1",OPENAI_MODEL:"fixture-mock",OPENAI_API_KEY:"sk-test-secret"};
  const text = "The lights are steady.";
  const direction = "Speak in a low, flat voice";
  const mockSend = () => {
    const calls = [];
    const send = async (url,init) => {
      calls.push({url:String(url),auth:init.headers.Authorization});
      const events = baselineEvents(phoneStream(engine,text),"deadpan").map(e => e.type === "pause"
        ? {type:"pause",duration_ms:e.ms}
        : {type:"phone",phone:e.phone,duration_ms:e.ms,pitch:e.pitch.map(([at,hz]) => ({at_percent:at,hz}))});
      return Response.json({model:"fixture-mock-served",choices:[{finish_reason:"stop",message:{content:JSON.stringify({events})}}]});
    };
    return {send,calls};
  };

  it("labels once, replays from cache with no request, and stores no credential",async () => {
    const cachePath = join(dir,"labels.jsonl");
    const mock = mockSend();
    const options = {env,engine,cachePath,send:mock.send,kind:"fixture-mock"};
    const first = await labelOne({text,direction},options);
    assert.equal(first.cached,false);
    assert.equal(mock.calls.length,1);
    assert.equal(mock.calls[0].auth,"Bearer sk-test-secret");
    const record = first.record;
    assert.equal(record.source.kind,"fixture-mock");
    assert.equal(record.source.model,"fixture-mock");
    assert.equal(record.source.served,"fixture-mock-served");
    assert.match(record.source.promptRevision,/^[0-9a-f]{12}$/);
    assert.equal(record.directionClass,"deadpan");
    assert.equal(record.valid && record.generatorValid,true);
    assert.equal(record.alignment.usable,true);
    assert.equal(record.alignment.matchRate,1);
    const second = await labelOne({text,direction},{...options,replayOnly:true,send:() => assert.fail("network used")});
    assert.equal(second.cached,true);
    assert.deepEqual(second.record,record);
    assert.equal(mock.calls.length,1);
    const stored = readFileSync(cachePath,"utf8");
    assert.ok(!stored.includes("sk-test-secret") && !stored.includes("127.0.0.1"));
    assert.equal(readCache(cachePath).size,1);
  });

  it("eSpeak-phones mode fixes the phones in the schema and aligns every phone",async () => {
    const cachePath = join(dir,"labels-phones.jsonl");
    const stream = phoneStream(engine,text);
    const {schema,input} = buildPhoneRequest(stream,text,direction);
    assert.equal(schema.properties.words.prefixItems.length,stream.words.length);
    assert.equal(input.words.map(w => w.phones).join(" ").replace(/[ˈˌ]/g,""),stream.phones.map(p => p.phone).join(" "));
    let body;
    const reply = mutate => async (url,init) => {
      body = JSON.parse(init.body);
      const words = body.response_format.json_schema.schema.properties.words.prefixItems.map(w => ({
        ...(w.properties.word ? {word:w.properties.word.const} : {}),
        phones:w.properties.phones.prefixItems.map(p => ({phone:p.properties.phone.const,duration_ms:80,
          pitch:p.properties.pitch.maxItems === 0 ? [] : [{at_percent:0,hz:150},{at_percent:100,hz:140}]})),
        pause_ms:120}));
      mutate?.(words);
      return Response.json({model:"fixture-mock-served",choices:[{finish_reason:"stop",message:{content:JSON.stringify({words})}}]});
    };
    const options = {env,engine,cachePath,mode:"espeak-phones"};
    const {record} = await labelOne({text,direction},{...options,send:reply()});
    assert.equal(body.messages[0].content.includes("Do not change the pronunciation"),true);
    assert.equal(record.source.kind,"qwen-espeak-phones");
    assert.equal(record.source.promptMode,"espeak-phones");
    assert.equal(record.valid && record.generatorValid,true);
    assert.equal(record.alignment.matchRate,1);
    assert.deepEqual(record.alignment.pauseAfterWord,stream.words.map(() => 120));
    assert.equal((await labelOne({text,direction},{...options,replayOnly:true})).cached,true);
    const bad = await labelOne({text,direction:"Speak calmly"},{...options,send:reply(words => { words[1].phones[0].phone = "m"; })});
    assert.equal(bad.record.failed,true);
    assert.match(bad.record.error,/phone changed/);
  });

  it("separates cache entries by direction and by model",() => {
    const source = {model:"a",promptRevision:"p"};
    assert.notEqual(cacheKey(text,direction,source),cacheKey(text,"Speak calmly",source));
    assert.notEqual(cacheKey(text,direction,source),cacheKey(text,direction,{...source,model:"b"}));
    assert.equal(cacheKey(text,direction,source),cacheKey("  The lights are steady. ",direction,source));
  });

  it("labels the reference fixture separately from Qwen examples",() => {
    const record = buildRecord({text:referenceText,direction:null,scoreText:referenceScore,
      source:{kind:"fixture-reference",model:null,promptRevision:null},engine});
    assert.equal(record.source.kind,"fixture-reference");
    assert.equal(record.valid,true);
    assert.equal(record.generatorValid,false);
    assert.equal(record.alignment.usable,true);
  });
});

describe("renderer", () => {
  it("renders a baseline score to a WAV whose length follows the score",async () => {
    const stream = phoneStream(engine,"Hello, robot.");
    const text = baselineScore(stream,"neutral");
    const total = validateScore(text).totalMs;
    const wav = await renderWav(Buffer.from(text));
    assert.equal(wav.toString("ascii",0,4),"RIFF");
    const seconds = (wav.length - 44) / 2 / getRenderer().sampleRate;
    assert.ok(Math.abs(seconds * 1000 - total) < 60,`${seconds * 1000} vs ${total}`);
  });
});

describe("student runtime", () => {
  const base = fileURLToPath(new URL("fixtures/tiny-student",import.meta.url));
  const expected = JSON.parse(readFileSync(base + ".expected.json","utf8"));

  it("reproduces torch outputs from the exported weights",() => {
    const rows = forward(loadStudent(base),expected.example,expected.example.dirTokens);
    assert.equal(rows.length,expected.outputs.length);
    for (const [i,row] of rows.entries()) row.forEach((v,j) => assert.ok(Math.abs(v - expected.outputs[i][j]) < 1e-4,`${i},${j}`));
  });

  it("hashes direction words and shared trigrams deterministically",() => {
    assert.deepEqual(directionTokens("Calm"),directionTokens("calm"));
    assert.deepEqual(directionTokens(""),[]);
    const shared = directionTokens("calmly").filter(t => directionTokens("calm").includes(t));
    assert.equal(shared.length,3);
  });

  it("decodes any model output into a score the renderer accepts",() => {
    const stream = phoneStream(engine,"Hello, robot.");
    const model = loadStudent(base);
    const {events,text} = generate(model,stream,"Speak calmly");
    assert.equal(events.filter(e => e.type === "phone").length,stream.phones.length);
    assert.equal(validateScore(text).ok,true);
    const extreme = stream.phones.map(() => [9,9,9,9,-9]);
    const clamped = validateScore(renderText(decode(stream,extreme)));
    assert.equal(clamped.ok,true);
    for (const e of clamped.events) {
      assert.ok(e.ms >= 20 && e.ms <= 900);
      for (const [,hz] of e.pitch ?? []) assert.ok(hz >= 60 && hz <= 500);
    }
    const voicedConsonants = clamped.events.filter(e => e.type === "phone" && e.pitch.length && !isVowel(e.phone));
    assert.equal(voicedConsonants.length,0);
  });

  it("CLI writes a valid score and fails clearly without weights",() => {
    const cli = fileURLToPath(new URL("student-cli.mjs",import.meta.url));
    const ok = spawnSync("node",[cli,"--text","Hello, robot.","--direction","Speak in a low, flat voice","--model",base],{encoding:"utf8"});
    assert.equal(ok.status,0,ok.stderr);
    assert.equal(validateScore(ok.stdout).ok,true);
    const missing = spawnSync("node",[cli,"--text","Hello.","--model",join(dir,"none")],{encoding:"utf8"});
    assert.equal(missing.status,1);
    assert.match(missing.stderr,/No student weights/);
  });
});
