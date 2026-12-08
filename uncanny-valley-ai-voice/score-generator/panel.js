const generator = byId("generator");
const generateButton = generator.querySelector('button[type="submit"]');
const spokenText = byId("spoken-text");
const direction = byId("performance-direction");
const generationStatus = byId("generation-status");
const applyGenerated = byId("apply-generated");
const pronunciationCheck = byId("pronunciation-check");
let generating = false;
let pendingScore = null;
let editRevision = 0;

function showGenerationStatus(message, error = false) {
  generationStatus.textContent = message;
  generationStatus.classList.toggle("error",error);
}

function loadGeneratedScore(text) {
  editor.value = text;
  editor.scrollTop = editor.scrollLeft = 0;
  edit(true);
  showGenerationStatus("Score ready. Edit it or press Play score.");
}

editor.addEventListener("input",() => { editRevision++; });
for (const button of presetButtons) {
  button.addEventListener("click",() => { editRevision++; });
}

applyGenerated.addEventListener("click",() => {
  if (!pendingScore) return;
  loadGeneratedScore(pendingScore);
  pendingScore = null;
  applyGenerated.hidden = true;
});

generator.addEventListener("submit",async event => {
  event.preventDefault();
  if (generating) return;
  const text = spokenText.value.trim();
  const performance = direction.value.trim();
  if (!text || !performance) {
    showGenerationStatus("Enter text and a direction.",true);
    (text ? direction : spokenText).focus();
    return;
  }
  generating = true;
  pronunciationCheck.hidden = true;
  pronunciationCheck.open = false;
  const previousRevision = editRevision;
  pendingScore = null;
  applyGenerated.hidden = true;
  generateButton.disabled = true;
  generateButton.textContent = "Generating…";
  showGenerationStatus("Writing pronunciation, timing, and pitch…");
  try {
    const response = await fetch("/api/score",{
      method:"POST",
      headers:{"Content-Type":"application/json"},
      signal:AbortSignal.timeout(250000),
      body:JSON.stringify({text,direction:performance}),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(result.error || "Generation is unavailable. Try again.");
    if (typeof result.score !== "string") throw new Error("The model did not return a score.");
    const generated = parseScore(result.score);
    if (previousRevision === editRevision) loadGeneratedScore(result.score);
    else {
      pendingScore = result.score;
      applyGenerated.hidden = false;
      showGenerationStatus("The score is ready. Your edits are still in the editor.");
    }
    await checkPronunciation(text,generated);
  } catch (error) {
    showGenerationStatus(error.name === "TimeoutError" ? "Generation timed out. Try a shorter line." : error.message,true);
  } finally {
    generating = false;
    generateButton.disabled = false;
    generateButton.textContent = "Generate score";
  }
});

if (location.protocol === "file:") {
  generateButton.disabled = true;
  showGenerationStatus("Open Voice Score from its server to generate with the model.");
}

async function checkPronunciation(text, generated) {
  await engineLoading;
  if (!engine) return;
  try {
    const reference = engine.phonemes(text,{ipa:false,separator:"|"});
    const comparison = generated.events.filter(event => event.phone).map(event => espeakPhones[event.phone.id]);
    const equivalent = {0:"A:", "3":"3:"};
    const normalize = sequence => sequence.flatMap(item => {
      const phone = item.replace(/^['%]+/,"");
      if (!phone || /^\(|^_/.test(phone)) return [];
      if (phone === "O@") return ["O:","r"];
      return [equivalent[phone] ?? phone];
    }).join("|");
    const matches = normalize(reference.split(/[|\s]+/)) === normalize(comparison);
    byId("check-result").textContent = matches
      ? "The phone sequence matches the eSpeak reference."
      : "The phone sequence differs from eSpeak. Listen for missing or different sounds. Accent differences can be valid.";
    byId("model-phones").textContent = comparison.join(" ");
    byId("reference-phones").textContent = reference.replaceAll("|"," ");
    pronunciationCheck.hidden = false;
  } catch {
    // A reference failure does not invalidate a score returned by the model.
  }
}
