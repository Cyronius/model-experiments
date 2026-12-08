import { createServer } from "node:http";
import { Readable } from "node:stream";
import worker from "../dist/server/index.js";
import { loadConfig } from "./config.mjs";

const env = loadConfig();
const port = 8768;
const hosts = new Set([`127.0.0.1:${port}`, `localhost:${port}`]);

const server = createServer(async (incoming, outgoing) => {
  const host = incoming.headers.host;
  if (!hosts.has(host) || !incoming.url?.startsWith("/") || incoming.url.startsWith("//")) {
    outgoing.writeHead(400).end();
    return;
  }
  const cancellation = new AbortController();
  outgoing.on("close", () => {
    if (!outgoing.writableEnded) cancellation.abort();
  });
  try {
    const init = { method: incoming.method, headers: incoming.headers, signal: cancellation.signal };
    if (incoming.method !== "GET" && incoming.method !== "HEAD") {
      init.body = Readable.toWeb(incoming);
      init.duplex = "half";
    }
    const response = await worker.fetch(new Request(`http://${host}${incoming.url}`, init), env);
    outgoing.writeHead(response.status, Object.fromEntries(response.headers));
    if (response.body) Readable.fromWeb(response.body).pipe(outgoing);
    else outgoing.end();
  } catch {
    if (!outgoing.headersSent) outgoing.writeHead(500);
    outgoing.end();
  }
});

server.listen(port, "127.0.0.1", () => console.log(`Voice Score · http://127.0.0.1:${port}`));
