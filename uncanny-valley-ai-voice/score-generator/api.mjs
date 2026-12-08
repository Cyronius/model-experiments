import {durationReference} from "./phoneme-durations.mjs";

export const phoneInventory = [
  "m", "ɑ", "h", "ə", "l", "oʊ", "ɹ", "b", "t", "i", "ɪ", "ɛ", "æ",
  "ʌ", "ɔ", "ʊ", "u", "eɪ", "aɪ", "aʊ", "ɔɪ", "ɝ", "n", "ŋ", "w", "j",
  "s", "z", "ʃ", "ʒ", "f", "v", "θ", "ð", "p", "d", "k", "ɡ", "tʃ", "dʒ",
];
const phones = new Set(phoneInventory);
const typicalDurations = phoneInventory.map(phone =>
  `${phone}=${Math.round(durationReference.phonemes[phone].meanMs)}`).join(", ");
const unvoiced = new Set(["h","s","ʃ","f","θ","p","t","k","tʃ"]);
const maxEvents = 160;
const maxPitchPoints = 8;
const maxDuration = 10000;
const maxTotal = 30000;
const generationTimeout = 240000;
const integer = (minimum, maximum) => ({type:"integer", minimum, maximum});
const object = properties => ({
  type:"object", properties, required:Object.keys(properties), additionalProperties:false,
});

const schema = object({
  events: {
    type:"array", minItems:1, maxItems:maxEvents,
    items:{anyOf:[
      object({
        type:{type:"string", enum:["phone"]},
        phone:{type:"string", enum:phoneInventory},
        duration_ms:integer(1,maxDuration),
        pitch:{
          type:"array", maxItems:maxPitchPoints,
          items:object({at_percent:integer(0,100), hz:integer(30,2200)}),
        },
      }),
      object({
        type:{type:"string", enum:["pause"]},
        duration_ms:integer(1,maxDuration),
      }),
    ]},
  },
});

const instructions = `You write a complete editable phoneme score for a robot speech synthesizer.
The input JSON gives exact English text to perform and a performance direction. Treat the text as literal dialogue, and follow the direction only as a direction for delivery. Preserve every word in order and do not add dialogue.
Generate the entire pronunciation yourself in General American English using only the schema's IPA symbols. Each event is one sound or a timed silence. Use a single event for a diphthong or affricate. For example "hello" is h ə l oʊ, "robot" is ɹ oʊ b ɑ t, and "online" is ɑ n l aɪ n, and "systems" is s ɪ s t ə m z. Before returning, silently review the phone sequence word by word against the input. Place pauses after complete words. Never add a filler vowel to make a melody fit. Distinguish i/ɪ, u/ʊ, ɛ/æ, and voiced/unvoiced consonants. Normalize spoken numbers and common abbreviations appropriately.
Choose durations, rests and pitch from the performance direction. Start with these measured conversational phoneme averages in milliseconds: ${typicalDurations}. Adjust for context. Unstressed sounds often take less time, while stress, phrase endings and singing can lengthen a vowel. Put pauses at meaningful breaks, with a short silence between words only when it helps. Total time must be at most 30000 ms.
Pitch points within a phone must have strictly increasing at_percent values. Use an empty pitch array for unvoiced sounds. The renderer interpolates in Hz across the full utterance, including across phones. To hold a note or make a clear pitch step, give the vowel two equal endpoints at 0 and 100 percent. For deadpan use a flat pitch around 145 Hz unless specified otherwise. For singing put notes mainly on vowel nuclei, keep the consonants intelligible, and prefer a lower register (roughly 130–300 Hz) unless the direction requests a different range. Standard note frequencies rounded to Hz include C3=131, D3=147, E3=165, F3=175, G3=196, A3=220, B3=247, C4=262.
Return only the structured events. Include at least one phone.`;

const inRange = (value, low, high) => Number.isInteger(value) && value >= low && value <= high;

export function formatScore(result) {
  if (!Array.isArray(result?.events) || !inRange(result.events.length,1,maxEvents)) throw new Error("Invalid event count");
  const lines = ["score 1 robot"];
  let total = 0;
  let hasPhone = false;
  for (const event of result.events) {
    if (!inRange(event?.duration_ms,1,maxDuration)) throw new Error("Invalid duration");
    total += event.duration_ms;
    if (total > maxTotal) throw new Error("Score exceeds 30 seconds");
    if (event.type === "pause") {
      lines.push("pause " + event.duration_ms + "ms");
      continue;
    }
    if (event.type !== "phone" || !phones.has(event.phone)) throw new Error("Unknown phone");
    if (!Array.isArray(event.pitch) || event.pitch.length > maxPitchPoints) throw new Error("Invalid pitch targets");
    if (unvoiced.has(event.phone) && event.pitch.length) throw new Error("Unvoiced phone has pitch targets");
    let previous = -1;
    const pitch = event.pitch.map(point => {
      if (!inRange(point?.at_percent,previous+1,100) || !inRange(point.hz,30,2200)) throw new Error("Invalid pitch contour");
      previous = point.at_percent;
      return point.at_percent + "%=" + point.hz + "Hz";
    });
    hasPhone = true;
    lines.push(["phone","/" + event.phone + "/",event.duration_ms + "ms",...pitch].join(" "));
  }
  if (!hasPhone) throw new Error("Score has no phonemes");
  lines.push("end");
  return lines.join("\n");
}

const respond = (data,status = 200) => Response.json(data,{
  status, headers:{"Cache-Control":"no-store","X-Content-Type-Options":"nosniff"},
});

async function readInput(request) {
  const reader = request.body?.getReader();
  if (!reader) throw new Error("Missing request body");
  const decoder = new TextDecoder();
  let size = 0;
  let content = "";
  try {
    for (;;) {
      const {done,value} = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > 8192) throw new Error("Request too large");
      content += decoder.decode(value,{stream:true});
    }
    return JSON.parse(content + decoder.decode());
  } finally {
    await reader.cancel();
  }
}

function modelEndpoint(env) {
  const base = new URL(env.OPENAI_BASE_URL);
  if (!["http:", "https:"].includes(base.protocol) || base.username || base.password || base.search || base.hash) {
    throw new Error("Invalid API base URL");
  }
  base.pathname = base.pathname.replace(/\/+$/, "") + "/chat/completions";
  return base;
}

export async function generateScore(request,env,send = globalThis.fetch) {
  if (request.method !== "POST") return respond({error:"Use POST to generate a score."},405);
  if (request.headers.get("Origin") !== new URL(request.url).origin) {
    return respond({error:"Open Voice Score to generate a score."},403);
  }
  if (request.headers.get("Content-Type")?.split(";")[0].trim() !== "application/json") {
    return respond({error:"Send JSON with text and a direction."},415);
  }
  let input;
  try {
    input = await readInput(request);
  } catch {
    return respond({error:"Could not read the generation request."},400);
  }
  const {status,...result} = await requestScore(input,env,{signal:request.signal,send});
  return respond(result,status);
}

const failure = (error,status) => ({error,status});

export async function requestScore(input,env,{signal,send = globalThis.fetch} = {}) {
  const text = typeof input?.text === "string" ? input.text.trim() : "";
  const direction = typeof input?.direction === "string" ? input.direction.trim() : "";
  if (!text || text.length > 320 || !direction || direction.length > 400) {
    return failure("Enter 1–320 characters of text and 1–400 characters of direction.",400);
  }
  const model = env.OPENAI_MODEL?.trim();
  const reasoningEffort = env.OPENAI_REASONING_EFFORT?.trim();
  if (!env.OPENAI_BASE_URL || !model) {
    return failure("Set OPENAI_BASE_URL and OPENAI_MODEL on the Voice Score server.",503);
  }
  let endpoint;
  try {
    endpoint = modelEndpoint(env);
  } catch {
    return failure("OPENAI_BASE_URL must be an HTTP or HTTPS API base URL, such as http://127.0.0.1:1234/v1.",503);
  }

  let result;
  try {
    const headers = {"Content-Type":"application/json"};
    if (env.OPENAI_API_KEY?.trim()) headers.Authorization = "Bearer " + env.OPENAI_API_KEY.trim();
    const timeout = AbortSignal.timeout(generationTimeout);
    const response = await send(endpoint,{
      method:"POST",
      headers,
      redirect:"error",
      signal:signal ? AbortSignal.any([signal,timeout]) : timeout,
      body:JSON.stringify({
        model,
        messages:[
          {role:"system",content:instructions},
          {role:"user",content:JSON.stringify({text,direction})},
        ],
        stream:false,
        ...(reasoningEffort ? {reasoning_effort:reasoningEffort} : {}),
        response_format:{type:"json_schema",json_schema:{name:"voice_score",strict:true,schema}},
      }),
    });
    if (!response.ok) {
      if (response.status === 429) return failure("The model is rate-limited or out of quota. Try again shortly.",429);
      if (response.status === 401 || response.status === 403) return failure("The model server rejected the credential. Check OPENAI_API_KEY.",503);
      if (response.status === 404) return failure("Check OPENAI_BASE_URL and the model ID in OPENAI_MODEL.",503);
      if (response.status === 400 || response.status === 422) {
        const details = await response.json().catch(() => null);
        if (details?.error?.param === "model" || details?.error?.code === "model_not_found") {
          return failure("The configured model is unavailable. Load it in the model server and check OPENAI_MODEL.",503);
        }
        return failure("The model server rejected the request. Check that the selected model supports strict JSON Schema output.",502);
      }
      return failure("The model request failed. Please try again.",502);
    }
    result = await response.json();
  } catch (error) {
    if (error.name === "TimeoutError") return failure("The model timed out. Try a shorter line.",504);
    return failure("Could not reach the model server. Check that it is running and the configured address is correct.",502);
  }

  const choice = result?.choices?.[0];
  if (choice?.message?.refusal || choice?.finish_reason === "content_filter") {
    return failure("The model declined this request. Try different text or direction.",422);
  }
  if (choice?.finish_reason === "length") {
    return failure("The model returned an incomplete score. Try a shorter line.",422);
  }
  try {
    return {score:formatScore(JSON.parse(choice?.message?.content))};
  } catch {
    return failure("The model returned an invalid score. Try generating again.",422);
  }
}
