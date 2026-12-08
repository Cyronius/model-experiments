// Replayable teacher labels: request via the root generator, cache by input and version. 2026-12-01
import {appendFileSync, existsSync, mkdirSync, readFileSync} from "node:fs";
import {dirname} from "node:path";
import {requestScore} from "../../../score-generator/api.mjs";
import {alignTeacher} from "./align.mjs";
import * as phonesMode from "./teacher-phones.mjs";
import {validateScore} from "./contract.mjs";
import {phoneStream} from "./phones.mjs";
import {classifyDirection, normalizeText, sha, splitOf} from "./text.mjs";

export const LABEL_VERSION = 1;

export const cacheKey = (text,direction,source) =>
  sha({text:normalizeText(text), direction:direction?.trim() ?? null, model:source.model, promptRevision:source.promptRevision, v:LABEL_VERSION});

export function buildRecord({text,direction,scoreText,source,engine}) {
  const normalized = normalizeText(text);
  const checked = validateScore(scoreText);
  const stream = phoneStream(engine,normalized);
  const dir = classifyDirection(direction);
  const base = {
    id:cacheKey(text,direction,source), version:LABEL_VERSION, source,
    text:normalized, direction:direction ?? null, directionClass:dir.class, directionNote:dir.reason ?? null,
    split:splitOf(normalized), score:scoreText, valid:checked.ok, generatorValid:Boolean(checked.generator?.ok),
    validationError:checked.ok ? checked.generator.ok ? null : checked.generator.error : checked.error,
  };
  if (!checked.ok) return {...base, alignment:null};
  const {targets,...alignment} = alignTeacher(stream,checked.events);
  return {...base, totalMs:checked.totalMs, phones:stream.phones.map(p => p.phone), alignment, targets};
}

export function readCache(path) {
  if (!existsSync(path)) return new Map();
  const lines = readFileSync(path,"utf8").split("\n").filter(Boolean);
  return new Map(lines.map(line => {
    const record = JSON.parse(line);
    return [record.id,record];
  }));
}

export function appendCache(path,record) {
  mkdirSync(dirname(path),{recursive:true});
  appendFileSync(path,JSON.stringify(record) + "\n");
}

// Wraps fetch to capture the served model name and the system prompt without storing headers or URLs.
export function recordingSend(send = globalThis.fetch) {
  const seen = {};
  const wrapped = async (url,init) => {
    const body = JSON.parse(init.body);
    seen.promptRevision = sha(body.messages.find(m => m.role === "system").content,12);
    const response = await send(url,init);
    seen.served = (await response.clone().json().catch(() => null))?.model ?? null;
    return response;
  };
  return {send:wrapped, seen};
}

// The prompt is private to api.mjs, so capture it from a request that never leaves the process.
export async function promptRevision(env) {
  const recorder = recordingSend(async () => new Response("{}",{status:500}));
  await requestScore({text:"x",direction:"x"},env,{send:recorder.send});
  return recorder.seen.promptRevision;
}

// Replay returns the cached record or null. It never contacts the server.
// mode "free": the root generator's prompt, Qwen writes the phones. mode "espeak-phones": eSpeak fixes the phones (teacher-phones.mjs).
export async function labelOne({text,direction},{env,engine,cachePath,send,replayOnly = false,kind,mode = "free"}) {
  const model = env.OPENAI_MODEL.trim();
  const fixed = mode === phonesMode.PROMPT_MODE;
  const revision = fixed ? phonesMode.promptRevision() : await promptRevision(env);
  const key = cacheKey(text,direction,{model,promptRevision:revision});
  const hit = readCache(cachePath).get(key);
  if (hit) return {record:hit,cached:true};
  if (replayOnly) return {record:null,cached:false};
  const recorder = recordingSend(send);
  const result = fixed
    ? await phonesMode.requestPhoneScore({stream:phoneStream(engine,text),text:normalizeText(text),direction},env,{send:recorder.send})
    : await requestScore({text,direction},env,{send:recorder.send});
  const source = {kind:kind ?? (fixed ? "qwen-espeak-phones" : "qwen"), model, served:recorder.seen.served, promptRevision:revision,
    promptMode:mode, reasoningEffort:env.OPENAI_REASONING_EFFORT?.trim() || null,
    ...(fixed ? {sampling:phonesMode.sampling} : {})};
  if (result.error) {
    if (result.status !== 422) return {record:null,cached:false,error:result.error};
    const failure = {id:key, version:LABEL_VERSION, source, text:normalizeText(text), direction, failed:true,
      error:result.error, split:splitOf(text), directionClass:classifyDirection(direction).class};
    appendCache(cachePath,failure);
    return {record:failure,cached:false,error:result.error};
  }
  const record = {...buildRecord({text,direction,scoreText:result.score,source,engine}), ...(result.usage ? {usage:result.usage} : {})};
  appendCache(cachePath,record);
  return {record,cached:false};
}
