import {readFileSync} from "node:fs";
import {parseEnv} from "node:util";

export function loadConfig() {
  try {
    const local = readFileSync(new URL("../.env.local",import.meta.url),"utf8");
    return {...process.env,...parseEnv(local)};
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
    return {...process.env};
  }
}
