# Carving Qwen3.5-9B into a mixture of experts: the record so far

*Covers 2026-11-17 to 2026-11-29. Written 2026-11-29 while two runs were still in progress; the status section says which.*

## Summary

We turn the dense Qwen3.5-9B into a mixture of experts after the fact, then repair it. Three weeks of work in one paragraph:

- Repairing the carved model in four-layer pieces works and is cheap, but it stalls: more of it lowers the distance to the original model without bringing back knowledge.
- Four hand-written neurons stop the model's greedy thinking loops with no training, but they also cut short answers that repeat lines by right.
- The first run that trains the whole carved model on plain text, instead of imitating the original, raised held-out benchmark scores by 18 points in half a million tokens and reached Qwen3.5-2B's level. That is the first result that moves the number we care about. It is not confirmed on the test questions yet, and part of it is question format.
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

## What worked

- **Four-layer pieces** beat joint training at equal time and need a fraction of the memory.
- **Trained capacity** helps wherever it is added: 28 experts beat 24, and beat every other way of spending the same parameters.
- **Longer piece healing fixed reasoning tasks.** GSM8K right-and-finished went from 36 to 55 of 96 (paired p = 0.0003).
- **Hand-written neurons** end thinking loops, with an attributable cause and a clean control.
- **Plain-text training of the whole model** moved the knowledge benchmarks further in under two hours of GPU time than all the earlier work combined.
- **Stating predictions and criteria before each run.** It caught the neurons' side effect and several wrong guesses of ours.
- **Smoke tests on the real model.** One caught a resume bug the unit tests could not see.

## What did not work

- **Untrained capacity** and **always-on shared neurons**: both lose to simply routing more trained experts.
- **One-layer pieces**: errors pile up layer by layer.
- **More imitation of the 9B.** 375 steps a piece lowered KL by 10% and made every knowledge benchmark slightly worse (pooled over 2,735 questions, p = 0.04). The second half of each piece's training gained only 1–9%.
- **Removing a "loop direction" from the weights** (two earlier attempts): no better than a random direction.
- **The loop-breaker neurons outside reasoning prompts**: they cut repetitive answers short.
- **The neurons under sampling**: nothing to fix there, and they do not help answers that wander.

## What we got wrong along the way

- "The neurons tie the parent on GSM8K." That used the parent's score from an older software build. On the same build the parent is ahead (47 against 45 on the check questions, 60 against 56 on the unseen ones).
- "The carve runs about 1.5 times the 2B's active parameters." That figure came from an older model with compressed mixers. The real ratio is 2.4.
- "The gap is capacity; training this small will gain a few points." Wrong at the first measurement: +18 points in 0.5M tokens. An older experiment did show capacity matters (running 56% of the MLP instead of 25% recovered most of the 9B's accuracy with no retraining), but every training run before this one imitated the teacher, and none trained on text directly.
- "The healing data already contains thinking turns." It contains 1,053 thinking blocks and all of them are empty, so the pieces never saw a thought close into an answer. That is the likely source of the loops.
- Greedy answers depend heavily on the software build: the same weights on two PyTorch versions share no identical answer in 96. Only same-build comparisons count.

## Open questions

1. **Is the knowledge-stage gain real?** It must be confirmed on the test questions. ARC and HellaSwag training text is in the mix in the benchmarks' own layout (ARC-Easy rose above the 9B, the mark of that), and MMLU's layout is similar, so some of the gain is format the 2B and 9B never practised. A control arm without that text would separate the two.
2. **Did plain-text training hurt chat?** Distance to the 9B on chat text rose from 0.73 to 1.15. Generations need checking.
3. **Own text or the teacher?** Not measured. The teacher arm was dropped on 2026-11-29: every earlier run that imitated the 9B had lowered KL without lifting the benchmarks, so the GPU time goes to the own-text path.
4. **Can the active size come down?** DeltaNet blocks hold 1.62B. If some can be dropped cheaply, the savings would fund more MLP experts at the same size. A scan is measuring each block's cost. Full attention (0.47B, the only exact lookup into the context) is left alone.
5. **What is the same-size bar?** Qwen3.5-4B is unscored.
6. **Trainer risks:** weights are stored at low precision with random rounding, which may add noise over a long run (unverified); the trainer holds 47–52 GiB of GPU memory, and the desktop crashed twice while it ran.

## Planned next

1. Confirm the first result on the test set and GSM8K. Read the mixer scan and decide whether to trade DeltaNet blocks for MLP experts before the long run.
2. A longer knowledge run with the winning loss, the mix re-weighted as the gaps change, stopping when they stop shrinking. About a third of it goes to the owner's own interests (private notes, web, Rust, SQL, C++ kernels, command-line and tool documentation), each with held-out text to track it.
3. Last, an output-style stage: clipped technical English in the manner of ASD-STE100, with markdown and without word bans.
4. Refit the loop-breaker neurons on the final weights, with a guard so they act only inside thinking.

## Status when written (2026-11-29 12:45)

- Own-text arm: step 464 of 488, stepping aside for other sessions.
- Mixer scan: queued.
- Teacher arm: dropped before it started.

## Files

In this repository:

- The lab notebook, every run dated: `results/moe-carve-v2-20261029/heal_pieces/results.md`.
- The carve's earlier history (sections 1–20, including the experts-per-token sweep): `results/moe-carve-v2-20261029/README.md`.
- Checks of the two piece-healed models: `results/moe-carve-v2-20261029/heal_pieces/checks/` and `checks-375steps/`.
- Dev questions' counts and the reference scores of the 9B, the 2B and the starting model: `results/moe-carve-v2-20261029/knowledge/dev/`.
- The mixer scan: `mixer_scan.py`, `test_mixer_scan.py`.
- The loop breaker: `loop-breaker.md`, `loop_breaker.py`, `loop_breaker2.py`, with their rules, prompts and answers.

Not in the repository yet: the carve and healing pipeline (`moe_carve.py`, `slim_*.py`, `heal_block.py`, `heal_block_check.py`) and the knowledge-stage scripts (`knowledge_data.py`, `heal_knowledge.py`, which name private data sources). The scripts that are here document the method but do not run from a fresh clone.
