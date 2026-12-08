import {spawnSync} from "node:child_process";
import {readFileSync,writeFileSync} from "node:fs";
import {parseArgs} from "node:util";
import {requestScore} from "./api.mjs";
import {loadConfig} from "./config.mjs";
import {renderWav} from "./render.mjs";

const usage = `Usage
  node score-generator/cli.mjs generate --text "Hello, robot." --direction "Speak in a low, flat voice" [--output hello.score]
  node score-generator/cli.mjs play <score-file>
  node score-generator/cli.mjs render <score-file> <output.wav>

Generate writes editable score text to stdout unless --output is given.
Play uses the default Windows audio device. Render saves a WAV file.
Both accept editable score text or a binary .vs export. Use - to read stdin.`;

function playOnWindows(wav) {
  const command = `
    $ErrorActionPreference = 'Stop'
    $audio = [System.IO.MemoryStream]::new()
    [Console]::OpenStandardInput().CopyTo($audio)
    $audio.Position = 0
    $player = [System.Media.SoundPlayer]::new($audio)
    try {
      $player.Load()
      $player.PlaySync()
    } finally {
      $player.Dispose()
      $audio.Dispose()
    }
  `;
  const result = spawnSync("powershell.exe",["-NoProfile","-NonInteractive","-Command",command],{
    input:wav,encoding:"utf8",windowsHide:true,stdio:["pipe","ignore","pipe"],
  });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(result.stderr.trim() || "Windows audio playback failed.");
}

async function run([command,...args]) {
  if (!command || command === "--help" || (args.length === 1 && args[0] === "--help")) {
    console.log(usage);
    return;
  }
  if (command === "generate") {
    const {values} = parseArgs({args,options:{
      text:{type:"string"},
      direction:{type:"string"},
      output:{type:"string"},
    }});
    const result = await requestScore(values,loadConfig());
    if (result.error) throw new Error(result.error);
    const text = result.score + "\n";
    if (values.output !== undefined) writeFileSync(values.output,text);
    else process.stdout.write(text);
    return;
  }
  if (command === "render" && args.length === 2) {
    const [input,output] = args;
    const wav = await renderWav(readFileSync(input === "-" ? 0 : input));
    writeFileSync(output,wav);
    return;
  }
  if (command === "play" && args.length === 1) {
    if (process.platform !== "win32") throw new Error("Direct playback is available on Windows.");
    const [input] = args;
    const wav = await renderWav(readFileSync(input === "-" ? 0 : input));
    playOnWindows(wav);
    return;
  }
  throw new Error(usage);
}

try {
  await run(process.argv.slice(2));
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
