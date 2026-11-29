# heal_pieces results (2026-11-17/18)

Qwen3.5-9B, MLP-only S0_K24 carve (96 experts x 128 neurons, 24 per token), everything else dense.
Measure: output KL from the dense model on the 100 eval documents (mean of 10 domains).

## One layer, teacher input, local loss (factored Adam, lr 1e-4)
- layer 15, 1M tokens: 0.0138 -> 0.0114 (3e-5), 0.0112 (1e-4), 0.0130 (3e-4)
- layer 12, 4M tokens: 0.0178 -> 0.0148 (1M), 0.0141 (2M), 0.0136 (3M), 0.0138 (4M). Levels off near 0.014.

## Loss comparison, layer 12, 608 s of training each
local 0.0147 (122 steps); 4 layers ahead 0.0169 (55); 8 ahead 0.0215 (33); output KL 0.0226 (15).
Unfair to the costly losses: lr 1e-4 made the output-KL training loss rise in 15 steps.

## Layers 12-19 (unhealed together: 0.1723; the 8 layers' separate costs sum to 0.1276)
| arm | training s | output KL |
|---|---|---|
| front-to-back, local loss, 500K tokens a layer | 4698 | 0.1579 |
| teacher-input, each layer alone, joined | ~2750 | 0.1601 (separate healed costs sum to 0.1100) |
| joint output KL, lr 1e-4 | 4839 | 0.1726 |
| joint output KL, lr 3e-5 | 1198 / 4831 | 0.1445 / 0.1427 |

Joint output KL at 3e-5 closed 17% of the gap (most of it in the first 1200 s) while the layers'
local errors stayed flat (0.39-0.55 at the start, 0.37-0.52 at the end): the output improves without
the layers matching the dense stream. Front-to-back barely beat the separately healed layers.

## Ahead losses as a cheaper stand-in for output KL (layers 12-19 jointly, factored optimizer, 1200 s)

Unhealed 0.1723; joint output KL at 3e-5 reached 0.1445 at 1198 s.

| Loss | LR | KL at ~300 / 600 / 950 / 1250 s | Step time |
|---|---|---|---|
| error 4 layers ahead (layer 23) | 3e-5 | 0.1898 / 0.1741 / 0.1876 / 0.1762 | 36 s |
| error 8 layers ahead (layer 27) | 3e-5 | 0.1645 / 0.1763 / (GPU memory fault at 18:55, rerun queued in ahead3.sh) | 46 s |

At 3e-5 the 4-ahead loss never beat the unhealed model, and its KL swings by 0.01-0.015 from one eval to the next. Runs at 1e-5 queued in ahead3.sh.

### Update 2026-11-20: the rest of the ahead runs, the same-budget control, bridges, cached pieces

All on layers 12-19 carved (unhealed 0.1723), end-to-end KL after training (lower is better).

| Arm | Training | Final KL |
|---|---|---|
| joint output KL, 3e-5, 1200 s with its own decay (control) | 1240 s | 0.1651 |
| joint 4-ahead, 1e-5 (seed 26111601 / 26111602) | 1265 / 1245 s | 0.1441 / 0.1593 |
| joint 4-ahead, 2e-5 / 5e-6 | 1246 / 1050 s | 0.1507 / 0.1534 |
| joint 8-ahead, 1e-5 / 3e-5 (rerun) | 1232 / 1234 s | 0.1525 / 0.1627 |
| bridge linear rank 256, local target, closed form | 35 min fit, no SGD | 0.1456 |
| bridge linear rank 256, drift target, closed form | 34 min fit | 0.1525 |
| bridge SwiGLU 512, local target, closed form | 31 min fit | 0.1486 |
| bridge SwiGLU 512, drift target, closed form | 31 min fit | 0.1474 |
| linear-local bridge, then joint output KL 3e-5 | + 1177 s | 0.1451 |
| SwiGLU-drift bridge, then joint output KL 3e-5 | + 1215 s | **0.1325** |
| one-layer 4-ahead pieces from cached streams, front to back, 500K tokens each, 1e-5 | 8 x ~420 s | 0.1586 |
| four-layer 4-ahead pieces from cached streams, 12-15 then 16-19, 2M tokens each, 1e-5 | 2941 + 3978 s | **0.1200** |

Readings:
- At a 1200 s budget every joint run lands within noise of the others (evals swing +-0.015 between
  milestones; one seed gave 0.1441, the other 0.1593). No loss is shown better at that budget.
- Bridges: rank-256 linear fits explain 15-23% of each layer's local error on held-out tokens
  (27-36% at full rank); SwiGLU-512 13-20%. Drift targets grow through the block (0.56 -> ~1.5 of
  the dense MLP output) and fits explain less. A closed-form linear bridge alone matches 20 min of
  joint output-KL training; a SwiGLU bridge (+6.3M parameters per layer, ~17% of the active MLP)
  then trained gives the best joint result.
- Cached pieces: one-layer pieces accumulate error (piece-local error up to 1.3 by layer 16-17) and
  end where local-loss front-to-back did. Four-layer pieces reached 0.1200, the best result so
  far, with only piece + 4 frozen layers in each step. Not budget-matched: ~115 min of training
  against 20 min for the joint runs (but each step needs a fraction of the memory).
- Per-step work in the cached pieces: 1-layer ~1,180 tokens/s, 4-layer ~500-680 tokens/s, with
  GPU sharing; the joint live runs run ~200-350 tokens/s.

### Update 2026-11-23: four-layer pieces at the 80-minute budget, with and without SwiGLU bridges

Four-layer pieces from cached streams (12-15 then 16-19, front to back), 4-ahead loss, lr 1e-5,
factored optimizer, --seconds 2400 per piece (the timing probe under-counted: ~2600 s each, so
~5200 s of training in all). Layers 12-19 carved, unhealed 0.1723.

| Arm | Training | KL after 12-15 | KL after 12-19 |
|---|---|---|---|
| joint output KL on all 8 layers, 3e-5 (reference) | 4831 s | | 0.1427 |
| pieces, plain | 2608 + 2598 s | 0.0517 | **0.1234** |
| pieces, SwiGLU-512 drift bridge fitted first | 777 + 1608 s fits, 2420 + 2604 s | 0.0492 | **0.1145** |
| (earlier) pieces, plain, 2M tokens each | 2941 + 3978 s | 0.0530 | 0.1200 |

- At roughly equal training time, four-layer pieces beat joint output KL on the whole block:
  0.1234 against 0.1427, a gap well beyond the +-0.015 seed noise of the 20-minute runs.
- Fitted bridges improve the pieces further (0.1145), at +6.3M parameters per layer (~17% of the
  active MLP) and ~40 min of closed-form fits. The bridge alone before training: 0.0572 on 12-15
  (unhealed 12-15 not measured here), 0.1350 on 12-19 with 12-15 healed.
- Steps ran ~11.5 s each (8,192 tokens, ~710 tokens/s) with only the piece plus 4 frozen layers;
  the joint output-KL run took ~39 s a step.

## 2026-11-25 update: overlap, parameter-matched control, whole model (in progress)

End-to-end KL, lower is better. 2400 s per piece (about 2550 s actual).

| Arm | After 12–15 | After 12–19 |
|---|---|---|
| plain pieces (pieces4-plain-2400s) | 0.0517 | 0.1234 |
| overlapping: plain 12–15, then 15–19 retraining layer 15 (pieces4-overlap-2400s) | 0.0517 | 0.1225 |
| SwiGLU-512 bridged pieces (pieces4-swiglu-2400s) | 0.0492 | 0.1145 |
| 28 experts a token instead of 24, same active size as the bridge (pieces4-top28-2400s) | **0.0469** | **0.1092** |

- Overlap gives nothing measurable (0.1225 vs 0.1234).
- The bridge's gain is a parameter effect: four more routed experts, the same active size, do better than the bridge (0.1092 vs 0.1145) and need no fitting.

Whole model (all 32 layers carved, MLP only): unhealed 1.1647 (heal_block's eval; heal_geometry's
MLP-only figure was 1.167, its 1.366 also included low-rank DeltaNet, so its healing curve is not a
like-for-like reference). Piece 0–3 alone: 0.0666 with the rest dense. The queue failed at piece
4–7 (cache-full lacked layer 11's keyword arguments after being written in segments); fixed in
dense_states and resumed by scripts/whole_resume.sh.

## 2026-11-26: whole model done; uninitialized always-on capacity

Whole model in eight four-layer pieces (plain, 24 experts, 2400 s each; the last piece on whole-model
KL got only ~65 steps): **0.5885** with all 32 layers carved, from 1.1647 unhealed. After each piece
(rest dense): 0.067, 0.167, 0.249, 0.304, 0.377, 0.464, 0.565, 0.589.

Uninitialized SwiGLU-512 beside each carved MLP (gate/up random, down zero, lr 3e-4; the first
attempt hit NaN from all-zero gradients in Factored, fixed):

| Arm | Active neurons | After 12–15 | After 12–19 |
|---|---|---|---|
| plain 24 experts | 3,072 | 0.0517 | 0.1234 |
| 24 experts + fresh 512 | 3,584 | 0.0517 | 0.1216 |
| 20 experts + fresh 512 | 3,072 | 0.0574 | 0.1360 |
| 28 experts (pretrained neurons) | 3,584 | 0.0469 | 0.1092 |
| 24 + fitted SwiGLU-512 bridge | 3,584 | 0.0492 | 0.1145 |

- Uninitialized capacity adds nothing measurable at this budget; trading 4 routed experts for it
  is worse. The capacity that helps is pretrained (dense neurons), as routed experts or a fitted bridge.
- The fresh modules did train (down-projection RMS ~3e-3, a quarter of the MLP's), so it is not a
  dead module; ~200 steps is little for weights learned from nothing.
- Caveats: one learning rate (3e-4, a guess); the machine was busy, so three of the four fresh
  pieces got 167–182 steps against ~208 for plain (the 16–19 piece of 24+fresh: 169).

## 2026-11-27: quality checks of the whole model healed in pieces

Model: all 32 MLPs carved (24 of 96 experts), healed in eight four-layer pieces (whole-pieces4-2400s),
the top piece (28-31) given 3600 s more on the whole model's KL: **end-to-end KL 0.5885 → 0.5779**.
Checks by heal_block_check.py (checks/); the rebuilt model reproduced KL 0.5779 both times.

Multiple-choice (section 19's items and scoring, full tokenizer), accuracy:

| set | this model | dense 9B | Qwen3.5-2B | LoRA-healed 25% carve |
|---|---|---|---|---|
| MMLU | 0.411 | 0.671 | 0.534 | 0.426 |
| ARC-Challenge | 0.320 | 0.543 | 0.395 | 0.327 |
| ARC-Easy | 0.560 | 0.762 | 0.605 | 0.542 |
| HellaSwag | 0.503 | 0.705 | 0.597 | 0.480 |

Share of the dense model's above-chance accuracy: **0.45** [0.40, 0.49]. Qwen3.5-2B: 0.68. The
LoRA-healed carve: 0.45 (item by item against it, share 1.00 [0.88, 1.18]: a tie).

GSM8K (section 17: 96 prompts, greedy, 2,048 new tokens):

| model | right | finished | loops |
|---|---|---|---|
| this model | 50 | 63 | 29 |
| dense 9B (cut at 2,048) | 47 | 46 | 1 |
| LoRA-healed 25% | 42 | 59 | 36 |
| distilled 25% | 54 | 65 | 17 |

Reading: KL 0.58 buys about what the LoRA-healed carve's 0.61 did. Knowledge (MMLU, ARC) is well short
of Qwen3.5-2B; GSM8K is at the dense model's level when cut at 2,048 tokens (the carve finishes more
often because it thinks shorter), but it loops on 29 of 96. Adding templated think turns to the
healing data cut loops 86→25 before, but heal/data.npz already has them (12% of rows hold a
<think>…</think> turn), so the loops need another fix. The earlier 25% models are a different carve (low-rank DeltaNet, 64K vocabulary): context only.

## 2026-11-27: a pretrained shared expert at the carve's active size

pieces4-shared640-k20-2400s (scripts/shared640.sh, `--shared 640 --top-k 20`): in each layer the 640
neurons whose output the 20-expert routing drops most (measured on 32 training rows) leave their
experts and run for every token; 20 routed experts. Mean active neurons a token ~3,155 (the router
favours the experts that kept more neurons), 3% above plain's 3,072. 4-ahead pieces, 2400 s each.

| arm | active neurons | after 12-15 | after 12-19 |
|---|---|---|---|
| top-28 | 3,584 | 0.0469 | 0.1092 |
| plain 24 | 3,072 | 0.0517 | 0.1234 |
| **shared 640 + 20 routed** | ~3,155 | 0.0535 | **0.1316** |
| fresh 512 + 20 routed | 3,072 | 0.0574 | 0.1360 |

At the same active size, always-on pretrained neurons lose to routing them (0.132 vs 0.123), though
they beat uninitialized ones. Top-28's gain is its extra size. Steps: 197 and 192 (plain 209, 208).
The user (2026-11-27): drop uninitialized capacity from future runs.

## 2026-11-27: whole-model rerun with longer pieces; a loop breaker written into the weights

- whole_long.sh (4800 s a piece) failed at its first piece: on a quiet GPU 4800 s is 473 steps, more
  sequences (1,892) than the cache's 1,500. Rerun as whole_long2.sh: `whole-pieces4-375steps`, every
  cached sequence once (375 steps, 3.07M tokens a piece; the 2400 s run had 197-212), top piece
  6000 s on the whole model's KL, then the benchmark and GSM8K checks (checks-375steps/).
- The loops (checks/gen_whole-pieces4_greedy.jsonl): 26 of the 29 are one pattern, a re-check cycle
  inside <think> ("Wait, let's check the question again", the same lines re-derived verbatim, period
  26-328 tokens). Sampled answers of the earlier carves never looped (0 of 96; 36 greedy).
- loop_breaker_rules.json (written before any run): two hand-written always-on SwiGLU neurons
  beside the last carved MLP, IF the residual says the answer repeats its own text THEN raise
  </think> and <|im_end|>; closed-form probe, no gradient descent; screened by teacher forcing
  before generation. Earlier direction edits failed against a random control (loop_edit2).
  Results: loop_breaker/.

### Loop breaker: fit and teacher-forced screen (no generation with the edit yet)

- Fit (160 GSM8K train prompts, greedy, 2,048): 83 right, 106 finished, 48 loops, 46 with a clean cycle.
- Read: the repeat probe on layer 31's MLP input has held-out AUROC 0.9988; the constant direction
  is 1.000 +- 0.005; "the current token ends a line" reads 0.76-1.04 at line ends, <= 0.25 elsewhere.
- First design (write </think> and <|im_end|> wherever the probe fires, dose 6): the gate failed
  (13/23 held-out loops) and, worse, the first changed token was <|im_end|> in mid-sentence: inside a
  repeat <|im_end|> is 4 logits from winning somewhere, </think> 9.5, and </think>'s closest place is
  a line end in 45 of 46 loops. It would have "fixed" the loop count by ending answers with no answer.
- Amended design (rules' amendment, before any generation): write </think> alone, and only at a line
  end (the up projection reads the line-end indicator: the SwiGLU product is the AND). Selected
  false-positive rate 0.0001, dose 16. Fitting: 23/23 loops broken, 53/53 finished answers
  unchanged. Held out: 20/23 loops broken (1 other token, 1 "before the loop" at a re-check line,
  1 late), 52/53 finished answers unchanged (the one changed was inside a repeat it later escaped).
  The edit is 24,576 numbers; it raises </think> by 16 logits (<|im_end|> by 2) when it fires.
- The screen's labels were revised twice after reading outcomes (rules' amendment): descriptive only.
  The test is generation on the 96 check prompts, unedited and with the neurons (pending).

### Sampled check of the unedited model (2026-11-27 20:15, torch 2.16 nightly)

The 96 check prompts at the model card's settings (temperature 1.0, top-p 0.95, top-k 20, presence
penalty 1.5), 2,048 new tokens (`checks/gsm8k_sampled.json`):

| model | right | finished | loops |
|---|---|---|---|
| whole-pieces4 (2,400 s pieces) | 41 | 59 | 0 |
| dense, cut at 2,048 | 63 | 55 | 0 |
| LoRA-healed 25% carve | 46 | 81 | 0 |
| distilled 25% carve | 47 | 61 | 0 |

- No loops when sampled, as on the earlier carves: the verbatim loop is a greedy-decoding failure.
- But 37 answers are still inside `<think>` at 2,048 tokens with no repetition (repeat share 0.00):
  the model wanders instead of repeating. Of the 29 prompts that loop greedy, 12 finish sampled
  and 5 are right. The defect under both decodings is that the thinking does not close; the
  verbatim loop is its greedy form.
- Sampled is worse than greedy on right answers (41 against 50; 30 right in both, 20 greedy only,
  11 sampled only).

### Generation test, first try (19:45): the unedited arm did not run

`loop_breaker_test.sh`'s unedited turn was granted at 19:45:40 and stopped at 19:45:55: the arbiter
wrapper's own request to its daemon timed out ("arbiter: timed out") and it stopped the command
with it. `loop_breaker_test2.sh` reruns it after the breaker arm, then compares
(`loop_breaker.py compare`), and runs the control only if the paired sign test is under 0.05.

Second try (21:57): the breaker turn died the same way, again seconds after a whole_long2 piece
ended (the daemon stalls for over 10 s there; the wrapper treats one slow heartbeat as fatal).
`loop_breaker_test2.sh` was stopped (it would have run into the same thing) and replaced by
`loop_breaker_arm.sh ARM` (one arm a turn, tried again when the log ends on "arbiter: timed out")
and `loop_breaker_finish.sh` (comparison, then the control if the criterion holds).

### Loop breaker: generation test on the 96 check prompts (2026-11-27 22:25-23:27, torch 2.16 nightly)

| arm | right | finished | loops | KL |
|---|---|---|---|---|
| unedited | 41 | 60 | 28 | 0.5778 |
| the two neurons | 42 | 75 | 12 | 0.5815 |

- Paired: 17 loops fixed, 1 new (one-sided sign test 7e-5); right +4 -3.
- Attribution: 59 of 96 answers are token-identical to the unedited model's (the neurons never
  fired); 36 of the 37 changed ones left the unedited text where the neurons had just fired, 35
  with `</think>` as the first changed token. Of the 60 answers the unedited model finished, 58 are
  identical; 2 had their thinking closed earlier (right unchanged).
- Forecast check: with the neurons in, the model left its own answer at the screen's forecast
  position in 5 of 6 held-out fitting answers.
- Same weights, torch 2.14 against 2.16: 50/63/29 against 41/60/28, no answer token-identical,
  first difference at token 3 in the median, right +9 -18. Only same-build comparisons mean anything.
- What is left (12 loops): in 15 of the 35 answers the neurons closed, the answer part repeats too,
  the neurons fire again 120-620 tokens after the close and write `</think>` a second time; 10 of
  those end as nothing but `</think>` lines (5 ran to the cap). One loop the probe never saw (a
  52-token cycle with no line end in it). The program lacks the branch "the thinking is already
  closed: write `<|im_end|>`"; `loop_breaker2.py` adds it (rules: `loop_breaker2_rules.json`).
- Control (same read, the write replaced by a random direction of the same norm orthogonal to the
  two stop rows; 01:11-01:39, same build): 41 right, 60 finished, 28 loops, KL 0.5778. All 96
  answers are token-identical to the unedited model's although the detector fired in the same 37
  answers. The effect is the `</think>` write, not a perturbation of the last layer.

### Loop breaker 2: a second pair for "the thinking is already closed" (2026-11-28)

Rules `loop_breaker2_rules.json` (design and predictions written 00:25, before its fit stage ran),
code `loop_breaker2.py`, outputs `loop_breaker2/`. Four neurons: the first pair unchanged; a second
pair with gate "repeating AND at a line end", up projection the closed read m.x ("a `</think>` is
among the tokens before this position", ridge fit) and write `dose * (<|im_end|> +1) - (first
pair's write)`. Where the first pair fires the four write about (1 - m.x) of the `</think>` write
and m.x * dose of the `<|im_end|>` write.

- Fit (01:40-02:03): the first pair on the 160 fitting prompts gives 84 right, 129 finished,
  20 loops (unedited: 46 loops, 106 finished); 26 answers write `</think>` more than once.
- Closed read where the first pair fires, held-out prompts: closed median 0.80 (10% quantile 0.53,
  minimum 0.39), open median 0.06 (99% quantile 0.31, maximum 0.50); AUROC 0.9999.
- Teacher-forced screen, fitting prompts: every dose 12-32 allowed; closed answers ended 1, 3, 4,
  6, 6, 6 of 9. Selected dose 28.
- Held out at dose 28: 15 of 18 closed answers ended with `<|im_end|>` at the first firing (3 get
  neither stop token there), 18 of 20 of the first pair's closes kept (2 close at another line
  end), 114 of 115 other finished answers unchanged, no `<|im_end|>` inside thinking. Gate holds.

Generation, greedy, 2,048 new tokens, torch 2.16 nightly (all arms the same build):

| prompts | arm | right | right and finished | finished | loops | 3+ `</think>` | KL |
|---|---|---|---|---|---|---|---|
| 96 check (not blind) | unedited | 41 | 36 | 60 | 28 | 1 | 0.5778 |
| | first pair, random write (control) | 41 | 36 | 60 | 28 | 1 | 0.5778 |
| | first pair | 42 | 41 | 75 | 12 | 11 | 0.5815 |
| | four neurons | 45 | 45 | 89 | 2 | 2 | 0.5835 |
| 96 fresh (blind) | unedited | 46 | 43 | 58 | 36 | 2 | 0.5778 |
| | first pair | 55 | 54 | 80 | 12 | 12 | 0.5815 |
| | four neurons | 56 | 56 | 93 | 1 | 3 | 0.5835 |

- Check prompts, four neurons against unedited: loops fixed 26, new 0 (sign test 1.5e-8), right
  +6 -2 (the 2 lost were unfinished answers whose last number happened to match). Against the first
  pair: loops fixed 10, new 0 (9.8e-4), right +4 -1.
- The second pair fired in 12 answers, each time at the answer's last step: 4 right, none without a
  number, none inside open thinking. 59 answers token-identical to the unedited model's; of the 60
  the unedited model finished, 58 identical. Mean answer length 1,043 -> 909 -> 778 tokens.
- Predictions on the check prompts: loops, finished, right and KL held; "no answer with three or
  more `</think>`" missed (2 answers; a later line end ended them).
- Left: 2 loops whose cycle has no line end (one inside thinking, one after the close), 5 answers
  cut at the cap (4 closed their thinking after token 1,699).
- Fresh prompts (GSM8K test rows 112-207, blind): four neurons against unedited: loops fixed 35,
  new 0 (sign test 2.9e-11), right +10 -0 (9.8e-4); against the first pair alone: loops fixed 11,
  new 0 (4.9e-4), right +1 -0. First pair alone against unedited: fixed 25, new 1 (4.0e-7), right
  +9 -0. Of the 58 answers the unedited model finished, 57 identical under the four neurons. The
  second pair fired in 13 answers, each at the last step; none without a number, none inside open
  thinking. Mean answer length 1,048 -> 811 -> 667 tokens.
- Predictions on the fresh prompts: loops (1, at most 9), finished (+35), right (+10) held; "no
  answer with three or more `</think>`" missed again (3). Both criteria of the rules hold.
- Left on the fresh prompts: 1 loop (four `</think>`, the closed read stayed low), 2 answers cut.
- Sampled check (four neurons at the model card's settings on the check prompts, 06:30-06:57,
  against `checks/gen_whole-pieces4_sampled.jsonl`): 41 right, 38 right and finished, 60 finished,
  0 loops, against 41, 38, 59, 0 unedited. 94 of 96 answers token-identical; the first pair fired
  in 2 answers, the second in none. No harm and no help: the 37 sampled answers cut inside
  `<think>` (36 with the neurons) do not repeat verbatim, so the repeat probe stays silent. Both
  sampled arms have 9 finished answers with no `</think>` at all (the unedited model's own defect).
  I had predicted the first pair would fire in 15-35 sampled answers; it fired in 2.

- Published 2026-11-28: `loop-breaker.md` (write-up), a README row and a landing-page entry, on GitHub main
  (commit 2fada1a). The user keeps the neurons in the model. Queued after that: the dense model on
  the check and fresh prompts on the same build, and a collateral test on 36 prompts whose right
  answers repeat lines (`loop_breaker_repeat_prompts.json`; the KL rise is all on code documents).

### Loop breaker: original model and repeat-by-right test (2026-11-28, torch 2.16 nightly)

- Qwen3.5-9B itself, same build and settings (`loop_breaker2/test_dense_*.json`): check 56 right, 47 right and
  finished, 51 finished, 0 loops; fresh 64, 60, 62, 0 loops. The carve with the four neurons is 2 and 4 behind on
  right and finished (45, 56); unedited it was 11 and 17 behind.
- 36 prompts that repeat by right (`loop_breaker_repeat_prompts.json`): unedited 22 finished, 14 loops; four neurons
  36 finished, 0 loops. Finished answers changed: repetitive 9 of 14, plain 3 of 8. The registered criterion (at most
  2 and 0) failed; the 6 repetitive changes read by hand are cut short (`</think>` then `<|im_end|>` written into the
  list). Open: 5 unedited answers counted finished end mid-word. Outcome in the rules' `repeat.outcome`.
- The user (10:30): fine-tuning is the more robust fix; deferred in favour of the main model work. The neurons stay in,
  for reasoning prompts only. Published as commit 69174ed on main.

### Taking turns with the GPU; whole_long2 stopped and resumed as whole_long3 (2026-11-28 11:50)

- The user: "you're holding up everything else while you train -- be friendly and yield every now and then so
  other work doesn't completely stall." whole_long2.sh was stopped at piece 20-23's first step (11:50); pieces
  0-19, the stream after them and the teacher's layers 19-31 are kept.
- heal_block.py run now saves `resume.pt` and exits 75 when it has held the GPU 15 minutes and arbiter says someone
  waits (`arbiter run --preemptible --requeue`), and resumes from it; it also saves at eval milestones. Tests: a run
  that yields after every step ends with weights identical to one that never stopped (tiny model, CPU).
- Adaptive length (the user's plan: train until the KL stops improving): `--eval-every N --patience K --min-gain g`
  holds the learning rate until K evaluations in a row gain under g on the best KL, then cools down over 20% of the
  steps done. Not used by whole_long3 (pieces 20-27 keep 375 steps to compare with 0-19 and the 2400 s run).
- whole_long3.sh runs pieces 20-23, 24-27 and 28-31 (whole-model KL) preemptible, from heal_block_wl3.py (heal_block.py
  frozen at launch), then the benchmark and GSM8K checks into checks-375steps/. It starts after a smoke test on the real
  model (smoke_resume.sh: 12 steps of piece 20-23, forced to yield every 1.5 min) passes.

### whole-pieces4-375steps: the whole-model rerun with longer pieces (finished 2026-11-28 21:37, torch 2.16 nightly)

375 steps (3.07M tokens) a piece for 0-27, the top piece on the whole model's KL for 6,484 s; against whole-pieces4-2400s
(~200 steps a piece). Checks in checks-375steps/; the 2400 s model's same-build GSM8K is loop_breaker/gen_unedited_greedy.jsonl.

| | 2400 s run | 375-step run | dense Qwen3.5-9B | Qwen3.5-2B |
|---|---:|---:|---:|---:|
| end-to-end KL | 0.578 | **0.519** | 0 | |
| MMLU | 0.411 | 0.389 | 0.671 | 0.534 |
| ARC-Challenge | 0.320 | 0.308 | 0.543 | 0.395 |
| ARC-Easy | 0.560 | 0.547 | 0.762 | 0.605 |
| HellaSwag | 0.503 | 0.493 | 0.705 | 0.597 |
| share of dense above chance | 0.446 | 0.411 | 1 | (2B: 0.68) |
| GSM8K greedy, 96 check prompts: right | 41 | **56** | 56 | |
| right and finished | 36 | **55** | 47 | |
| finished / loops | 60 / 28 | 74 / 21 | 51 / 0 | |

- KL fell 10%, in every domain (wiki 0.769 -> 0.701, chat 0.818 -> 0.732, math 0.284 -> 0.257).
- GSM8K, paired by prompt: right and finished +23 -4 (sign test p 0.0003); against the dense model 23 vs 15 (p 0.26).
- Multiple choice, paired by item: every set is lower (MMLU -2.2 points, CI [-4.8, +0.4]; ARC-C -1.2; ARC-E -1.3;
  HellaSwag -1.0); pooled over 2,735 items 222 lost and 179 gained (p 0.036). Lower KL did not bring back knowledge.
- Per piece, the second half of the training gained 1-9% on KL (0-3 7%, 4-7 9%, 8-11 2.5%, 12-15 1%, 16-19 4%,
  20-23 2.5%, 24-27 2%); the top piece went 0.549 -> 0.520.
- The loop-breaker neurons were fit to the 2400 s model and are not installed here; they need a refit for these weights.
- Taking turns: the run yielded the GPU 8 times (13:00-20:02) and resumed each time from resume.pt.

### Gap-weighted data mix (the user, 2026-11-29: weight each benchmark category's data by the mean of our gap to the 9B and to the 2B)

whole-pieces4-375steps, test items of checks-375steps (MMLU grouped by the MMLU paper's categories):

| category | n | ours | 2B | 9B | gap to 2B | gap to 9B | mean gap | share of the mix |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MMLU STEM | 356 | 0.360 | 0.494 | 0.615 | 0.135 | 0.256 | 0.195 | 14.9% |
| MMLU humanities | 260 | 0.408 | 0.531 | 0.692 | 0.123 | 0.285 | 0.204 | 15.5% |
| MMLU social sciences | 239 | 0.402 | 0.548 | 0.690 | 0.146 | 0.289 | 0.218 | 16.6% |
| MMLU other (business, health) | 280 | 0.400 | 0.575 | 0.707 | 0.175 | 0.307 | 0.241 | 18.4% |
| ARC-Challenge | 600 | 0.308 | 0.395 | 0.543 | 0.087 | 0.235 | 0.161 | 12.3% |
| ARC-Easy | 400 | 0.547 | 0.605 | 0.762 | 0.057 | 0.215 | 0.136 | 10.4% |
| HellaSwag | 600 | 0.493 | 0.597 | 0.705 | 0.103 | 0.212 | 0.157 | 12.0% |

Standard error of "ours" per MMLU group about 0.03, so the MMLU groups' order is mostly noise. The mix comes out
nearly flat (10-18%): the model is behind by a similar amount everywhere.
