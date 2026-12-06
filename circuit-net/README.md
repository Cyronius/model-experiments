# circuit-net

A circuit netlist compiled into a small recurrent network whose structure is the circuit.

- State: one value per capacitor (its voltage).
- Weights: the solved linear network (resistors, capacitors, sources), from one matrix inverse.
- Activation: the diodes and transistors, solved together by a short Newton loop each sample.

Per sample at rate `fs` (backward Euler), with `u` the input volts and `y` the output node volts:

```
p  = D vc + E u + d
solve  v + K i(v) = p      v: junction voltages, i(v): device currents
y  = L vc + M u + l0 - N i
vc = A vc + B u + c - C i
```

If the loop does not settle, the runtime returns to the last solution and walks the right-hand side
to its new value in 4, 16, 64, then 256 pieces.

## Files

| File | Purpose |
| --- | --- |
| `circuits/big_muff_pi_nyc.cir` | Big Muff Pi, NYC reissue (2000), as a SPICE netlist. Knobs are the `.param` lines. |
| `netlist.py` | Reads the SPICE subset: R, C, V, D, NPN Q, `.model`, `.param`. `VIN` is the input, node `out` the output. |
| `cnet.py`, `cnet.c` | Compiler and per-sample runtime. |
| `demo.py` | Renders each clip in `clips/` through the pedal into `out/`. Needs `ffmpeg`. |
| `spice_check.py` | Compares bias voltages and one second of a clip with ngspice. |
| `check.py`, `coupling.py` | Earlier checks against the solver in `../adaptive-loop`. |

## Limits

- Devices: resistor, capacitor, DC source, diode, NPN transistor. The transistor model uses only `Is`, `Bf`, `Br`; the diode only `Is`, `N`.
- The input is an ideal voltage source, so the pedal does not load the guitar pickup as a real one does.
- Solved at 8 times 48 kHz on one thread.
