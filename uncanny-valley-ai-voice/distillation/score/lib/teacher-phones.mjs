// Constrained teacher: eSpeak fixes the phones, Qwen chooses durations, pauses after words, and pitch. 2026-12-02
// The schema is built per request, so the phone sequence is enforced by the server's grammar and every label aligns.
import {durationReference} from "../../../score-generator/phoneme-durations.mjs";
import {phoneInventory, serialize} from "./contract.mjs";
import {sha} from "./text.mjs";

export const PROMPT_MODE = "espeak-phones";
const SCHEMA_VERSION = 1;
// Mirrors the unvoiced set in score-generator/api.mjs: formatScore rejects pitch on these.
const pitchless = new Set(["h","s","ʃ","f","θ","p","t","k","tʃ"]);
const generationTimeout = 600000;
export const sampling = {temperature:0.7, top_p:0.8, max_tokens:3500};

const typicalDurations = phoneInventory.map(phone =>
  `${phone}=${Math.round(durationReference.phonemes[phone].meanMs)}`).join(", ");

export const instructions = `You time an editable phoneme score for a robot speech synthesizer.
The input JSON gives English text, a performance direction, and the fixed pronunciation: one entry per word with its phones in General American IPA, where ˈ marks primary stress and ˌ secondary stress. Treat the text as literal dialogue, and follow the direction only as a direction for delivery.
Do not change the pronunciation. Return one entry per input word in the same order, with one entry per phone in the same order. For each phone choose duration_ms and pitch. After each word choose pause_ms, the silence after that word, or 0 for none.
Choose durations, rests and pitch from the performance direction. Start with these measured conversational phoneme averages in milliseconds: ${typicalDurations}. Adjust for context. Unstressed sounds often take less time, while stress and phrase endings can lengthen a vowel. Put pauses at meaningful breaks, with a short silence between words only when it helps. Total time must be at most 30000 ms.
Pitch points within a phone must have strictly increasing at_percent values. Unvoiced sounds take no pitch points. The renderer interpolates in Hz across the full utterance, including across phones. To hold a note or make a clear pitch step, give the vowel two equal endpoints at 0 and 100 percent. For deadpan use a flat pitch around 145 Hz unless specified otherwise.
Return only the structured result as compact JSON on one line, with no spaces or line breaks between tokens.`;

export const promptRevision = () => sha({mode:PROMPT_MODE, instructions, schema:SCHEMA_VERSION, sampling},12);

const integer = (minimum,maximum) => ({type:"integer", minimum, maximum});
const object = properties => ({type:"object", properties, required:Object.keys(properties), additionalProperties:false});
const tuple = items => ({type:"array", prefixItems:items, minItems:items.length, maxItems:items.length});
const pitchPoints = object({at_percent:integer(0,100), hz:integer(30,2200)});

const stressMark = stress => stress === 2 ? "ˈ" : stress === 1 ? "ˌ" : "";

// Words with their phones. Word text is given only when eSpeak and whitespace agree on the word count.
export function wordsOf(stream) {
  const tokens = stream.text.split(" ");
  return stream.words.map(word => ({
    word:stream.punctuationMapped ? tokens[word.index] : null,
    phones:stream.phones.slice(word.start,word.end),
  }));
}

export function buildRequest(stream,text,direction) {
  const words = wordsOf(stream);
  const input = {text, direction, words:words.map(w => ({
    ...(w.word ? {word:w.word} : {}),
    phones:w.phones.map(p => stressMark(p.stress) + p.phone).join(" "),
  }))};
  const schema = object({words:tuple(words.map(w => object({
    ...(w.word ? {word:{type:"string", const:w.word}} : {}),
    phones:tuple(w.phones.map(p => object({
      phone:{type:"string", const:p.phone},
      duration_ms:integer(1,3000),
      pitch:pitchless.has(p.phone) ? {type:"array", maxItems:0} : {type:"array", maxItems:8, items:pitchPoints},
    }))),
    pause_ms:integer(0,3000),
  })))});
  return {input, schema, words};
}

// Response JSON to a v1 score. Throws when the reply breaks the fixed phone sequence or the score contract.
export function toScore(result,words) {
  if (!Array.isArray(result?.words) || result.words.length !== words.length) throw new Error("word count changed");
  const events = [];
  result.words.forEach((word,i) => {
    const expected = words[i].phones;
    if (!Array.isArray(word?.phones) || word.phones.length !== expected.length) throw new Error(`phone count changed in word ${i}`);
    word.phones.forEach((phone,j) => {
      if (phone?.phone !== expected[j].phone) throw new Error(`phone changed in word ${i}`);
      events.push({type:"phone", phone:phone.phone, ms:phone.duration_ms, pitch:(phone.pitch ?? []).map(p => [p.at_percent,p.hz])});
    });
    if (word.pause_ms > 0) events.push({type:"pause", ms:word.pause_ms});
  });
  return serialize(events);
}

const failure = (error,status) => ({error,status});

function endpointOf(env) {
  const base = new URL(env.OPENAI_BASE_URL);
  base.pathname = base.pathname.replace(/\/+$/,"") + "/chat/completions";
  return base;
}

// Same return shape as score-generator requestScore: {score} or {error,status}. Status 422 means the model answered badly.
export async function requestPhoneScore({stream,text,direction},env,{send = globalThis.fetch} = {}) {
  const {input,schema,words} = buildRequest(stream,text,direction);
  const headers = {"Content-Type":"application/json"};
  if (env.OPENAI_API_KEY?.trim()) headers.Authorization = "Bearer " + env.OPENAI_API_KEY.trim();
  const reasoningEffort = env.OPENAI_REASONING_EFFORT?.trim();
  let result;
  try {
    const response = await send(endpointOf(env),{
      method:"POST", headers, redirect:"error", signal:AbortSignal.timeout(generationTimeout),
      body:JSON.stringify({
        model:env.OPENAI_MODEL.trim(),
        messages:[{role:"system",content:instructions},{role:"user",content:JSON.stringify(input)}],
        stream:false, ...sampling,
        ...(reasoningEffort ? {reasoning_effort:reasoningEffort} : {}),
        response_format:{type:"json_schema",json_schema:{name:"voice_score_timing",strict:true,schema}},
      }),
    });
    if (!response.ok) return failure(`model server answered ${response.status}`,response.status === 400 ? 502 : 503);
    result = await response.json();
  } catch (error) {
    return failure(error.name === "TimeoutError" ? "model timed out" : "could not reach the model server",504);
  }
  const choice = result?.choices?.[0];
  if (choice?.finish_reason === "length") return failure("incomplete score (length)",422);
  try {
    return {score:toScore(JSON.parse(choice?.message?.content),words), usage:result.usage ?? null};
  } catch (error) {
    return failure("invalid score: " + error.message,422);
  }
}
