// Dependency-free CPU runtime for the exported student, plus score decoding. 2026-12-01
import {readFileSync} from "node:fs";
import {prior} from "./baseline.mjs";
import {hzOf, inputFeatures} from "./features.mjs";
import {isVoiced, renderText} from "./contract.mjs";
import {directionTokens} from "./text.mjs";

const prod = shape => shape.reduce((a,b) => a * b,1);
const gelu = x => 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));

export function loadStudent(base) {
  const meta = JSON.parse(readFileSync(base + ".json","utf8"));
  const bytes = readFileSync(base + ".bin");
  const floats = new Float32Array(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset + bytes.byteLength));
  const tensor = name => {
    const {shape,offset} = meta.tensors[name];
    return {shape,data:floats.subarray(offset,offset + prod(shape))};
  };
  const parameters = Object.values(meta.tensors).reduce((sum,t) => sum + prod(t.shape),0);
  return {meta,tensor,parameters,bytes:bytes.length};
}

function linear(x,rows,inSize,weight,bias) {
  const outSize = weight.shape[0];
  const out = new Float32Array(rows * outSize);
  for (let r = 0; r < rows; r++) {
    for (let o = 0; o < outSize; o++) {
      let sum = bias.data[o];
      const w = o * inSize;
      const xr = r * inSize;
      for (let i = 0; i < inSize; i++) sum += x[xr + i] * weight.data[w + i];
      out[r * outSize + o] = sum;
    }
  }
  return out;
}

function layerNorm(x,rows,size,weight,bias) {
  const out = new Float32Array(x.length);
  for (let r = 0; r < rows; r++) {
    let mean = 0;
    for (let i = 0; i < size; i++) mean += x[r * size + i];
    mean /= size;
    let variance = 0;
    for (let i = 0; i < size; i++) variance += (x[r * size + i] - mean) ** 2;
    const scale = 1 / Math.sqrt(variance / size + 1e-5);
    for (let i = 0; i < size; i++) out[r * size + i] = (x[r * size + i] - mean) * scale * weight.data[i] + bias.data[i];
  }
  return out;
}

// Returns n x outputs raw values for one example. Mirrors student/model.py.
export function forward(model,input,tokens) {
  const {d,layers,heads,ff,dir_dim:dirDim} = model.meta.config;
  const t = model.tensor;
  const n = input.phone.length;
  const x = new Float32Array(n * d);
  const phone = t("phone.weight");
  const stress = t("stress.weight");
  const punct = t("punct.weight");
  const flagWeight = t("flags.weight");
  const flagBias = t("flags.bias");
  for (let i = 0; i < n; i++) {
    const flags = [input.wordFirst[i],input.wordLast[i],input.clauseFinal[i],input.sentenceFinal[i],Math.log(input.prior[i] / 60)];
    for (let c = 0; c < d; c++) {
      let v = phone.data[input.phone[i] * d + c] + stress.data[input.stress[i] * d + c] + punct.data[input.punct[i] * d + c] + flagBias.data[c];
      for (let f = 0; f < 5; f++) v += flags[f] * flagWeight.data[c * 5 + f];
      const pair = c >> 1 << 1;
      const angle = i * Math.exp(pair * (-Math.log(10000) / d));
      x[i * d + c] = v + (c % 2 ? Math.cos(angle) : Math.sin(angle));
    }
  }
  const mean = new Float32Array(dirDim);
  const words = t("word_emb.weight");
  for (const token of tokens) for (let c = 0; c < dirDim; c++) mean[c] += words.data[token * dirDim + c] / tokens.length;
  const direction = linear(mean,1,dirDim,t("dir_mlp.weight"),t("dir_mlp.bias")).map(gelu);
  const headSize = d / heads;
  for (let l = 0; l < layers; l++) {
    const p = name => t(`blocks.${l}.${name}`);
    const film = linear(direction,1,dirDim,p("film.weight"),p("film.bias"));
    const modulate = h => {
      for (let r = 0; r < n; r++) for (let c = 0; c < d; c++) h[r * d + c] = h[r * d + c] * (1 + film[c]) + film[d + c];
      return h;
    };
    const qkv = linear(modulate(layerNorm(x,n,d,p("ln1.weight"),p("ln1.bias"))),n,d,p("qkv.weight"),p("qkv.bias"));
    const attended = new Float32Array(n * d);
    for (let h = 0; h < heads; h++) {
      for (let i = 0; i < n; i++) {
        const scores = new Float32Array(n);
        let max = -Infinity;
        for (let j = 0; j < n; j++) {
          let dot = 0;
          for (let c = 0; c < headSize; c++) dot += qkv[i * 3 * d + h * headSize + c] * qkv[j * 3 * d + d + h * headSize + c];
          scores[j] = dot / Math.sqrt(headSize);
          max = Math.max(max,scores[j]);
        }
        let total = 0;
        for (let j = 0; j < n; j++) total += scores[j] = Math.exp(scores[j] - max);
        for (let j = 0; j < n; j++) {
          const w = scores[j] / total;
          for (let c = 0; c < headSize; c++) attended[i * d + h * headSize + c] += w * qkv[j * 3 * d + 2 * d + h * headSize + c];
        }
      }
    }
    const projected = linear(attended,n,d,p("proj.weight"),p("proj.bias"));
    for (let i = 0; i < x.length; i++) x[i] += projected[i];
    const hidden = linear(modulate(layerNorm(x,n,d,p("ln2.weight"),p("ln2.bias"))),n,d,p("ff1.weight"),p("ff1.bias")).map(gelu);
    const down = linear(hidden,n,ff,p("ff2.weight"),p("ff2.bias"));
    for (let i = 0; i < x.length; i++) x[i] += down[i];
  }
  const head = t("head.weight");
  const outputs = head.shape[0];
  const rows = linear(layerNorm(x,n,d,t("ln_out.weight"),t("ln_out.bias")),n,d,head,t("head.bias"));
  return Array.from({length:n},(_,i) => Array.from(rows.subarray(i * outputs,(i + 1) * outputs)));
}

const clamp = (value,low,high) => Math.min(high,Math.max(low,value));

// Turn raw outputs into score events, one phone event per stream phone.
export function decode(stream,rows) {
  const events = [];
  for (const [i,phone] of stream.phones.entries()) {
    const [dur,pauseLogit,pauseLog,start,end] = rows[i];
    const ms = Math.round(clamp(prior(phone.phone) * Math.exp(dur),20,900));
    const pitch = phone.vowel && isVoiced(phone.phone)
      ? [[0,clamp(hzOf(start * 100),60,500)],[100,clamp(hzOf(end * 100),60,500)]] : [];
    events.push({type:"phone",phone:phone.phone,ms,pitch});
    const word = stream.words[phone.word];
    if (i === word.end - 1 && pauseLogit > 0) events.push({type:"pause",ms:Math.round(clamp(100 * Math.exp(pauseLog),40,900))});
  }
  return events;
}

export function predict(model,stream,direction) {
  const features = inputFeatures(stream);
  return forward(model,features,directionTokens(direction));
}

// text -> score text. The stream must come from phoneStream.
export function generate(model,stream,direction) {
  const events = decode(stream,predict(model,stream,direction));
  return {events,text:renderText(events)};
}
