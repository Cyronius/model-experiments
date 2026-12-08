// Text and optional direction in, editable v1 score out. Runs offline on CPU. 2026-12-01
import {existsSync, writeFileSync} from "node:fs";
import {parseArgs} from "node:util";
import {fileURLToPath} from "node:url";
import {renderWav} from "../../score-generator/render.mjs";
import {getRenderer, validateScore} from "./lib/contract.mjs";
import {phoneStream} from "./lib/phones.mjs";
import {generate, loadStudent} from "./lib/student.mjs";
import {normalizeText} from "./lib/text.mjs";

const usage = `Usage: node distillation/score/student-cli.mjs --text "Hello, robot." [--direction "Speak in a low, flat voice"]
  [--model <weights path without extension>] [--output hello.score] [--wav hello.wav]
The score goes to stdout unless --output is given. Play it with: node score-generator/cli.mjs play hello.score`;

const {values} = parseArgs({options:{
  text:{type:"string"},direction:{type:"string"},output:{type:"string"},wav:{type:"string"},help:{type:"boolean"},
  model:{type:"string",default:process.env.STUDENT_MODEL ?? fileURLToPath(new URL("out/student",import.meta.url))},
}});
if (values.help || !values.text) {
  console.log(usage);
  process.exit(values.help ? 0 : 1);
}

const engine = await getRenderer().bundledEngine();
try {
  const text = normalizeText(values.text);
  if (!text || text.length > 320) throw new Error("Enter 1–320 characters of text.");
  const stream = phoneStream(engine,text);
  if (!stream.phones.length) throw new Error("No speakable sounds in the text.");
  if (stream.unmapped.length) console.error(`Skipped unmapped eSpeak codes: ${stream.unmapped.join(" ")}`);
  if (!existsSync(values.model + ".json")) throw new Error(`No student weights at ${values.model}.json. Train one or pass --model.`);
  const {text:score} = generate(loadStudent(values.model),stream,values.direction);
  const checked = validateScore(score);
  if (!checked.ok) throw new Error(`The student produced an invalid score: ${checked.error}`);
  if (!checked.generator.ok) console.error(`Note: ${checked.generator.error}. The renderer still plays this score.`);
  if (values.output) writeFileSync(values.output,score + "\n");
  else process.stdout.write(score + "\n");
  if (values.wav) writeFileSync(values.wav,await renderWav(Buffer.from(score)));
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
} finally {
  engine.dispose();
}
