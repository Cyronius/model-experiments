# Carving Qwen3.5-9B into a mixture of experts: the record so far

*Covers 2026-11-17 to 2026-11-29. Last updated 2026-11-29 17:00.*

## Summary

We turn the dense Qwen3.5-9B into a mixture of experts after the fact, then repair it. Three weeks of work in one paragraph:

- Repairing the carved model in four-layer pieces works and is cheap, but it stalls: more of it lowers the distance to the original model without bringing back knowledge.
- Four hand-written neurons stop the model's greedy thinking loops with no training, but they also cut short answers that repeat lines by right.
- The first run that trains the whole carved model on plain text, instead of imitating the original, took it from 41% to 80% of the 9B's benchmark accuracy above chance in one million tokens, confirmed on the test questions. On MMLU it is 3.4 points behind Qwen3.5-2B; averaged over the four benchmarks it is ahead, though part of that is question format. All of the gain came in the first half-million tokens.
- Two scans of the architecture found little slack: dropping DeltaNet blocks compounds quickly, and moving experts from early layers to late ones hurts. Merging experts into pairs is nearly free; routing barely matters in layers 8–15.
- By active size we are not there: the carve runs 3.3B parameters per token, the 2B has 1.4B.

## The setup

**The carve.** Each of the 32 layers has an MLP of 12,288 neurons. They are grouped into 96 experts of 128 neurons, and a small learned router per layer picks 24 experts for each token, so a quarter of the MLP runs. Nothing is deleted. The token mixers (DeltaNet and attention) are untouched.

**The sizes**, counted from the weight files, text path, without embeddings:

| | Parameters |
|---|---:|
| Qwen3.5-9B MLPs (32 × 151M) | 4.83B |
| Qwen3.5-9B DeltaNet blocks (24 × 67M) | 1.62B |
| Qwen3.5-9B full-attention blocks (8 × 59M) | 0.47B |
| **The carve, active per token** (all mixers + 25% of the MLPs) | **3.3B** |
| Qwen3.5-2B | 1.40B |
| Qwen3.5-4B | 3.62B |

**The goal.** Beat dense models of the carve's active size. Qwen3.5-2B is the gate we measure against; the 4B is the true same-size peer and has not been scored. Matching the 9B is not the goal. We judge quality (MMLU, ARC-Challenge, ARC-Easy, HellaSwag, GSM8K), not distance from the 9B.

**The machine.** One AMD integrated GPU with about 62 GiB of shared memory, shared with other sessions. Whole-model training runs at about 120 tokens per second.

## What we did

### 1. Healing in pieces (2026-11-17 to 11-28)

Each four-layer piece is trained to reproduce what the dense model computes four layers further up, reading the output of the pieces already healed below it. The top piece trains on the whole model's output. Streams are cached on disk so a step runs only the piece.

Findings on layers 12–19 (distance to the dense model's output, lower is better; unhealed 0.172):

| Variant | Result |
|---|---:|
| Four-layer pieces | 0.123 |
| Training all 8 layers jointly on the output, same time | 0.143 |
| One-layer pieces | 0.159 |
| 28 experts instead of 24 | 0.109 |
| A fitted correction module beside each MLP (same extra size as 4 experts) | 0.115 |
| Untrained extra capacity beside each MLP | 0.122 |
| 20 experts + untrained capacity (same size as plain) | 0.136 |
| 20 experts + 640 always-on trained neurons (same size as plain) | 0.132 |
| Overlapping pieces | 0.123 |

Whole model, all 32 layers:

| | Unhealed | ~200 steps a piece | 375 steps a piece | 9B | 2B |
|---|---:|---:|---:|---:|---:|
| Distance to the 9B (KL) | 1.165 | 0.578 | 0.519 | 0 | |
| MMLU | | 41.1 | 38.9 | 67.1 | 53.4 |
| ARC-Challenge | | 32.0 | 30.8 | 54.3 | 39.5 |
| ARC-Easy | | 56.0 | 54.7 | 76.2 | 60.5 |
| HellaSwag | | 50.3 | 49.3 | 70.5 | 59.7 |
| GSM8K right and finished, of 96 (greedy, 2,048-token cap) | | 36 | 55 | 47 | |
| GSM8K loops | | 28 | 21 | 0 | |

### 2. Loop-breaker neurons (2026-11-27 to 11-28)

Under greedy decoding the carve gets stuck repeating itself while thinking. Four neurons written by hand beside the last MLP detect "the text is repeating and this is a line end" and write the end-of-thinking token, or the end-of-answer token once thinking is closed. No training. Full write-up: [`loop-breaker.md`](loop-breaker.md).

- On 96 unseen GSM8K questions: loops 36 → 1, right answers 46 → 56, with no new loops. A control with a random write changed nothing.
- On 36 prompts whose correct answers repeat lines (lists, code, refrains) they failed the safety test we set beforehand: they changed 9 of the 14 answers the model had finished, and the 6 of those we read were all cut short.
- With sampling, the model does not loop and the neurons stay silent.

### 3. Taking turns with the GPU (2026-11-28)

Training jobs had been holding the GPU for hours. Now every training run saves its full state and steps aside when another session has waited, then resumes at the same step. A run that steps aside after every step ends with weights identical to one that never stopped.

### 4. The knowledge stage (2026-11-29)

A new trainer updates every expert of the whole carved model end to end. The data mix gives each benchmark category a share in proportion to how far we trail the 2B and the 9B in it, with fixed floors for chat, code, math and thinking-format text. Dev questions that are never test questions steer it.

The first test was designed to compare two losses on the same mix, 1M tokens each: plain next-token prediction on the text, against imitating the 9B's output. Only the first arm ran. The own-text arm at 0.5M tokens, on 1,050 dev questions:

| | Before | After 0.5M tokens | 2B | 9B |
|---|---:|---:|---:|---:|
| MMLU (mean of four subject groups) | 34.7 | 50.0 | 50.5 | 63.8 |
| ARC-Challenge | 29.3 | 44.0 | 40.0 | 52.7 |
| ARC-Easy | 44.7 | 74.7 | 52.0 | 70.7 |
| HellaSwag | 47.3 | 65.3 | 61.3 | 68.7 |
| Mean of the seven categories | 37.1 | 54.9 | 50.8 | 63.9 |

At 1M tokens the dev mean was 53.9: the second half-million tokens added nothing. The finished model on the 2,735 test questions every earlier model was scored on, and on GSM8K (96 questions, greedy, 2,048-token cap):

| | Pieces only (375 steps) | Own-text, 1M tokens | 2B | 9B |
|---|---:|---:|---:|---:|
| MMLU | 38.9 | 50.0 | 53.4 | 67.1 |
| ARC-Challenge | 30.8 | 50.7 | 39.5 | 54.3 |
| ARC-Easy | 54.7 | 75.2 | 60.5 | 76.2 |
| HellaSwag | 49.3 | 59.5 | 59.7 | 70.5 |
| Share of the 9B's accuracy above chance | 0.41 | 0.80 | 0.68 | 1 |
| GSM8K right and finished, of 96 | 55 | 57 | | 47 |
| GSM8K loops | 21 | 20 | | 0 |
| Distance to the 9B (KL) | 0.519 | 0.575 | | 0 |

Against the 2B: MMLU −3.4 points (95% interval −7.7 to +0.6), HellaSwag level, ARC +11 and +15. ARC's training questions were in the mix in the benchmark's own layout, so the ARC lead is inflated; MMLU has no training split and is the clean measure. Reasoning survived: GSM8K did not change (16 answers gained, 14 lost), although the model moved away from the 9B on chat text (KL 0.73 to 1.21). The loops are still there.

### 5. Is there slack in the architecture? (2026-11-29)

Two evaluation-only scans, nothing retrained, so each number is a floor for a model repaired after the change.

**Dropping token mixers** (on the 375-step model, KL 0.519). Each block's mixer skipped alone: layer 0 +3.92; the other DeltaNet blocks +0.014 to +0.089; full-attention blocks +0.020 to +0.115, about twice a DeltaNet block's cost for fewer parameters. Removed together the costs compound:

| DeltaNet blocks removed | Parameters saved | KL | Dev score (chance 25) |
|---|---:|---:|---:|
| none | | 0.52 | 35.2 |
| cheapest 4 | 0.27B | 0.64 | 35.7 |
| cheapest 8 | 0.54B | 0.81 | 26.9 |
| cheapest 12 | 0.81B | 1.09 | 24.0 |
| one in every group of four layers | 0.54B | 0.81 | 29.5 |

Not pursued: four blocks save 8% of the work, eight nearly destroy the model before repair.

**Routing and experts by depth** (on the own-text model, KL 0.574). Change in KL when one group of four layers is changed alone:

| Layers | Random experts | Experts merged in pairs | Least-used half deleted | 12 run instead of 24 | 36 run instead of 24 |
|---|---:|---:|---:|---:|---:|
| 0–3 | +0.177 | +0.009 | +0.049 | +0.038 | −0.013 |
| 4–7 | +0.057 | +0.006 | +0.013 | +0.029 | −0.016 |
| 8–11 | +0.006 | +0.001 | +0.006 | +0.021 | −0.015 |
| 12–15 | +0.007 | +0.001 | +0.003 | +0.016 | −0.012 |
| 16–19 | +0.106 | +0.004 | +0.011 | +0.024 | −0.013 |
| 20–23 | +0.156 | +0.008 | +0.033 | +0.035 | −0.015 |
| 24–27 | +0.105 | +0.009 | +0.024 | +0.029 | −0.015 |
| 28–31 | +0.695 | +0.008 | +0.016 | +0.052 | −0.013 |

Several depths at once, with 420 dev questions (unchanged: KL 0.574, dev 53.1):

| Change | KL | Dev score |
|---|---:|---:|
| Random experts in layers 0–7 | 1.09 | 39.5 |
| Least-used half of the experts deleted in layers 0–7 | 0.64 | 47.4 |
| Experts merged in pairs in layers 0–7 | 0.59 | 51.0 |
| 12 run in layers 0–7 | 0.65 | 45.0 |
| 28 run in layers 8–31 | 0.54 | 52.9 |
| Both: 12 early, 28 late (the same work per token) | 0.61 | 48.1 |

- Which experts run matters most in the first and last layers and least in layers 8–15, where random experts do almost as well as the router's.
- Merging experts into pairs (the two the router most often picks together, run as one) is nearly free at every depth.
- An extra expert is worth about the same at every depth, and removing one costs more than adding one gains, so moving work from early layers to late ones loses. The even split of 24 per layer is close to right.

## What worked

- **Four-layer pieces** beat joint training at equal time and need a fraction of the memory.
- **Trained capacity** helps wherever it is added: 28 experts beat 24, and beat every other way of spending the same parameters.
- **Longer piece healing fixed reasoning tasks.** GSM8K right-and-finished went from 36 to 55 of 96 (paired p = 0.0003).
- **Hand-written neurons** end thinking loops, with an attributable cause and a clean control.
- **Plain-text training of the whole model** moved the knowledge benchmarks further in under two hours of GPU time than all the earlier work combined, and it held on the test set without hurting GSM8K.
- **Cheap evaluation-only scans** settled three architecture ideas in an afternoon, before any training was spent on them.
- **Stating predictions and criteria before each run.** It caught the neurons' side effect and several wrong guesses of ours.
- **Smoke tests on the real model.** One caught a resume bug the unit tests could not see.

## What did not work

- **Untrained capacity** and **always-on shared neurons**: both lose to simply routing more trained experts.
- **One-layer pieces**: errors pile up layer by layer.
- **More imitation of the 9B.** 375 steps a piece lowered KL by 10% and made every knowledge benchmark slightly worse (pooled over 2,735 questions, p = 0.04). The second half of each piece's training gained only 1–9%.
- **Removing a "loop direction" from the weights** (two earlier attempts): no better than a random direction.
- **The loop-breaker neurons outside reasoning prompts**: they cut repetitive answers short.
- **The neurons under sampling**: nothing to fix there, and they do not help answers that wander.
- **Dropping DeltaNet blocks** to shrink the active size: the costs compound, and the safe amount is too small to matter.
- **Shifting experts from early layers to late ones**: taking from the early layers costs more than the later layers gain.
- **A second half-million tokens of the same plain-text training**: no further gain.

## What we got wrong along the way

- "The neurons tie the parent on GSM8K." That used the parent's score from an older software build. On the same build the parent is ahead (47 against 45 on the check questions, 60 against 56 on the unseen ones).
- "The carve runs about 1.5 times the 2B's active parameters." That figure came from an older model with compressed mixers. The real ratio is 2.4.
- "The gap is capacity; training this small will gain a few points." Wrong at the first measurement: +18 points in 0.5M tokens. An older experiment did show capacity matters (running 56% of the MLP instead of 25% recovered most of the 9B's accuracy with no retraining), but every training run before this one imitated the teacher, and none trained on text directly.
- "The healing data already contains thinking turns." It contains 1,053 thinking blocks and all of them are empty, so the pieces never saw a thought close into an answer. That is the likely source of the loops.
- Greedy answers depend heavily on the software build: the same weights on two PyTorch versions share no identical answer in 96. Only same-build comparisons count.

## Open questions

1. **How much of the knowledge-stage gain is format?** It is confirmed on the test questions, but ARC and HellaSwag training text was in the mix in the benchmarks' own layout, and MMLU's layout is similar, so some of the gain is practice the 2B and 9B never had. A control arm without that text would separate the two. The gain also arrived early and then stopped, which looks more like a fast repair than steady learning; checks at 50K, 100K and 200K tokens would show how fast.
2. **What does more training buy?** The second half-million tokens added nothing, so a long run of the same recipe may not keep climbing. The loops (20 of 96) are untouched; the training data's thinking turns are a small share of the mix.
3. **Own text or the teacher?** Not measured. The teacher arm was dropped on 2026-11-29: every earlier run that imitated the 9B had lowered KL without lifting the benchmarks, so the GPU time goes to the own-text path.
4. **Can the active size come down?** Not by dropping mixers (section 5). Finer experts remain the untested lever: an earlier sweep found much lower KL for smaller experts before repair (1.17 at 128 neurons, 0.79 at 22), and in the one earlier comparison about 40% of a pre-repair difference survived repair. It would mean carving and healing again.
5. **What is the same-size bar?** Qwen3.5-4B is unscored.
6. **Trainer risks:** weights are stored at low precision with random rounding, which may add noise over a long run (unverified); the trainer holds 47–52 GiB of GPU memory, and the desktop crashed twice while it ran.

## Planned next

1. Find out what the plain-text gain is made of and how fast it arrives, before a long run.
2. A longer knowledge run with the winning loss, the mix re-weighted as the gaps change, stopping when they stop shrinking. About a third of it goes to the owner's own interests (private notes, web, Rust, SQL, C++ kernels, command-line and tool documentation), each with held-out text to track it.
3. Last, an output-style stage: clipped technical English in the manner of ASD-STE100, with markdown and without word bans.
4. Refit the loop-breaker neurons on the final weights, with a guard so they act only inside thinking.

## Status (2026-11-29 17:00)

- Own-text arm: finished and checked on the test set and GSM8K.
- Mixer scan and routing scan: finished.
- Teacher arm: dropped before it started. Nothing is running.

## Files

In this repository:

- The lab notebook, every run dated: `results/moe-carve-v2-20261029/heal_pieces/results.md`.
- The carve's earlier history (sections 1–20, including the experts-per-token sweep): `results/moe-carve-v2-20261029/README.md`.
- Checks of the two piece-healed models: `results/moe-carve-v2-20261029/heal_pieces/checks/` and `checks-375steps/`.
- Dev questions' counts and the reference scores of the 9B, the 2B and the starting model: `results/moe-carve-v2-20261029/knowledge/dev/`.
- The scans: `mixer_scan.py`, `routing_scan.py` and their tests; results in `results/moe-carve-v2-20261029/knowledge/mixer_scan/` and `routing_scan/`.
- The own-text model's run record and checks: `results/moe-carve-v2-20261029/knowledge/runs/own-text/run.json`, `knowledge/checks-own-text/`.
- The loop breaker: `loop-breaker.md`, `loop_breaker.py`, `loop_breaker2.py`, with their rules, prompts and answers.

Not in the repository yet: the carve and healing pipeline (`moe_carve.py`, `slim_*.py`, `heal_block.py`, `heal_block_check.py`) and the knowledge-stage scripts (`knowledge_data.py`, `heal_knowledge.py`, which name private data sources). The scripts that are here document the method but do not run from a fresh clone.
