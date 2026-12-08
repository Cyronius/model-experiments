import assert from "node:assert/strict";
import {readFileSync, writeFileSync, mkdirSync} from "node:fs";
import {phoneInventory} from "./api.mjs";

const read = name => readFileSync(new URL(name,import.meta.url),"utf8").replace(/^\uFEFF/,"");
const base = read("../dist/index.html");
const panel = read("./panel.html");
const styles = read("./panel.css");
const browser = read("./panel.js");
const phoneBlock = base.split("const phones = Object.entries({")[1]?.split("\n});")[0];
assert(phoneBlock, "Missing renderer phone table");
assert.deepEqual([...phoneBlock.matchAll(/"([^"]+)":(?:voiced|hiss|stop|vowel)\(/g)].map(match => match[1]),phoneInventory);
assert(base.includes('<div class="workspace">'));
assert(base.includes("</script>\n</body>"));
const html = base.replace("</style>",styles + "\n</style>")
  .replace('<div class="workspace">',panel + '\n<div class="workspace">')
  .replace("</script>\n</body>",browser + "\n</script>\n</body>");
const worker = `import {generateScore} from "./api.mjs";
const html = ${JSON.stringify(html)};
export default {
  async fetch(request,env) {
    const path = new URL(request.url).pathname;
    if (path === "/api/score") return generateScore(request,env);
    if (path === "/favicon.ico") return new Response(null,{status:204});
    if (path !== "/" && path !== "/index.html") return new Response("Not found",{status:404});
    if (request.method !== "GET" && request.method !== "HEAD") return new Response("Method not allowed",{status:405});
    return new Response(request.method === "HEAD" ? null : html,{
      headers:{"Content-Type":"text/html; charset=utf-8","Cache-Control":"no-store"},
    });
  },
};
`;
mkdirSync(new URL("../dist/server/",import.meta.url),{recursive:true});
writeFileSync(new URL("../dist/server/index.js",import.meta.url),worker);
writeFileSync(new URL("../dist/server/api.mjs",import.meta.url),read("./api.mjs"));
writeFileSync(new URL("../dist/server/phoneme-durations.mjs",import.meta.url),read("./phoneme-durations.mjs"));
