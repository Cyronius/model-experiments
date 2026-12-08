// Adapter over the root score contract: formatScore (generator) and parseScore (renderer). 2026-12-01
import {formatScore, phoneInventory} from "../../../score-generator/api.mjs";
import {loadRenderer} from "../../../score-generator/render.mjs";

export {phoneInventory};

let renderer;
export const getRenderer = () => (renderer ??= loadRenderer());

const phoneData = new Map(getRenderer().phones);
export const isVoiced = phone => phoneData.get(phone).voice > 0;
export const isVowel = phone => phoneData.get(phone).voice === 1;

// Internal event: {type:"phone", phone, ms, pitch:[[percent, hz]...]} or {type:"pause", ms}.
export function serialize(events) {
  return formatScore({events:events.map(event => event.type === "pause"
    ? {type:"pause", duration_ms:event.ms}
    : {type:"phone", phone:event.phone, duration_ms:event.ms,
      pitch:event.pitch.map(([at,hz]) => ({at_percent:at, hz}))})});
}

// Same text as serialize() without the generator's event cap. The renderer accepts up to 30 s.
export function renderText(events) {
  const lines = events.map(event => event.type === "pause" ? `pause ${event.ms}ms`
    : ["phone",`/${event.phone}/`,`${event.ms}ms`,...event.pitch.map(([at,hz]) => `${at}%=${hz}Hz`)].join(" "));
  return ["score 1 robot",...lines,"end"].join("\n");
}

// ok: the renderer accepts the score. generator: it also meets the Qwen-path limits (formatScore).
export function validateScore(text) {
  let parsed;
  try {
    parsed = getRenderer().parseScore(text);
  } catch (error) {
    return {ok:false, error:error.message};
  }
  const events = parsed.events.map(event => event.name
    ? {type:"phone", phone:event.name, ms:event.ms, pitch:event.points}
    : {type:"pause", ms:event.ms});
  try {
    return {ok:true, events, totalMs:parsed.total, generator:{ok:true, text:serialize(events)}};
  } catch (error) {
    return {ok:true, events, totalMs:parsed.total, generator:{ok:false, error:error.message}};
  }
}
