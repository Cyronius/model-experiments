# Pedal track handoff (parked 2026-11-30)

The pedal track is parked by the owner's choice; nothing here is running. Pick it up from this file. Details and tables are in `findings.md` (pedal sections).

## Goal

Big Muff Pi-family fuzz circuits as a testbed for the adaptive op-loop (router picks one learned op per token per loop step, per-token halting). The owner also sees standalone value: a **schematic-conditioned real-time pedal emulator** (netlist in, audio out). Their standing rule for this project: the goal is a usable model, and controls are informative, not pass/fail gates.

## What works

| task | result | where |
|---|---|---|
| DC bias point (every node's resting voltage) | op library K=8 89.9% of nodes within 50 mV (collectors 84%), loop 86.7%, 8×-wide loop 87.9%. Steps follow dependency depth. 4-layer MoE 91.3% but 6% on 5–6 stages; op library keeps working there | `results/analog-dc`, `results/analog-dc-cdf`, findings "Pedal task, DC bias point" |
| one fixed Big Muff, real-time audio | per-sample GRU, h64 (13k params): ESR 0.135 median, ~3.3× real time on 1 CPU thread; h32: ESR 0.23 | `train_audio.py --mode muff`, `results/audio/au-muff-h64.pt` |

## What fails, and what we know about why

1. **Full waveform in one shot** (each node predicts 16 phases of the last input cycle; `gen_analog.py`). Every model (dense, 8× wide, loop, op library) stays at ~42–47% within 50 mV. That matches an oracle that knows the exact DC level and predicts a flat line (47%). They can't even memorise 1k circuits, so the task is ill-posed as stated, not short on capacity.
2. **One 48 kHz sample at a time** (`gen_analog_step.py`, `eval_rollout.py`). Each node gets its voltage now plus the input at the next sample and predicts its change; tested closed loop over 480 samples.
   - The fuzz output is nearly square, so a few samples carry huge jumps. About 5% of samples have a node move > 0.5 V (up to 8 V), and these carry ~90% of the squared change. A real Muff layout behaves the same.
   - Grid 1 (Huber on volts): nothing learned. Ties "predict no change", worse at 1 mV, closed loop 10–11% vs 48% for holding DC.
   - Grid 2 (`run_step2.sh`: asinh(dv/10 mV) target, 30% edge-row batches, halting prior 0.001): edges still predicted as ~0. 3–4% of edge nodes are within 50 mV, and the error is 99.8% of the jump. Closed loop improves to 24–28%, still below hold-DC. Halting is now adaptive (2–3.5 steps, correlation with depth 0.24).
   - **fp32 makes no difference** (same loss curve as bf16), so precision isn't the cause.
   - **Overfit test:** on 256 edge rows (`cache/analog-step/edge256.npz`), both models fit the edges: 97.5–97.7% within 50 mV, error 1.4–1.9% of the jump, 5–7 steps. **Conclusion: the models can represent edges but don't generalise them** from 80k edge rows. The switching moment is a sharp function of the state at this time step.
3. **Schematic-conditioned audio** (`train_audio.py --mode family`, GRU conditioned by an op-loop encoder that reads the circuit, initialised from the DC model). ESR ≈ 1.0, i.e. nothing learned. A no-conditioning control behaves the same. Concat conditioning (`au-family-h64`) and a lower encoder learning rate (`au-fam-enclr`, 1.5k steps) also give ~1.0. With hypernet conditioning on 16 fixed circuits: partial, ESR 0.79 median, 5% of clips below 0.05.

## Ideas not tried yet

- **Finer time steps** (the next thing I'd try): simulate at 8× 48 kHz so each edge spreads over several small steps, then run the model 8 times per audio sample. The data costs ~1 h CPU (`gen_analog_step.py`, change `FS`/`NSAMP`), plus ~1 h GPU for loop vs op library. If it also fails, the per-sample waveform is probably out of reach for this setup.
- **Per-stage op chain** for the conditioned emulator (proposed 2026-11-24, never answered): one learned op per circuit stage, chained in signal order, instead of one global conditioning vector.
- Predict the next state with a Newton-like structure (iterate the loop as the solver's inner iteration) rather than regress the jump directly.

## Files

- Solver and data: `analog.py` (MNA, Newton, backward Euler, `GMIN_D` across diodes), `gen_analog.py` (circuits and tokens; full waveform and DC), `gen_analog_step.py` (time-step data and trajectories), `gen_audio.py` (audio clips).
- Training and evaluation: `train_analog.py` (flags `--asinh`, `--edge-frac`, `--edge-thr`, `--kl`, `--mse`; environment variables `DATA_DIR`, `TRAIN_SET`, `TEST_SET`, `NOAMP`; reports `edge_w50` and `edge_rel`), `eval_rollout.py` (closed loop; `OUT_DIR`, `--asinh`), `train_audio.py`.
- Run scripts: `run_analog1.sh`, `run_analog_diag*.sh`, `run_dc1.sh`, `run_step1.sh`, `run_step2.sh`, `run_audio_diag.sh`.
- Model code: `model.py` (`HALT_RULE=cdf` is required for the prior-trained models).
- Caches: `cache/analog` 4.7 GB, `cache/analog-dc` 2.5 GB, `cache/analog-step` 2.5 GB, `cache/audio` 2.7 GB. They can be regenerated, so delete them if disk is needed.
- Results: `results/analog*`, `results/audio*`.

## Running

- Python: `../target/manifold-rocm/env/bin/python`.
- Wrap GPU jobs as `arbiter run gpu --label ... --eta ... -- ...` and keep them ≲60 GB (unified RAM is shared with the CPU).
- Example, time-step grid 2: `./run_step2.sh` (about 2 h: loop then op library, each followed by a rollout).
