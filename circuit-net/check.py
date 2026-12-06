# Checks the compiled network against the older solver in adaptive-loop, then sizes and times it. 2026-12-01
import os
import sys
import time

import numpy as np

import cnet

sys.path.insert(0, os.path.join(cnet.HERE, "..", "adaptive-loop"))
import analog  # noqa: E402  reference solver and the Big Muff-family generator
import gen_audio  # noqa: E402  guitar-like test signals

FS = 48000


def esr(p, t):
    return float(((p - t) ** 2).sum() / ((t ** 2).sum() + 1e-12))


def main():
    rng = np.random.default_rng(0)
    muff = gen_audio.fixed_muff()

    circs = [muff] + [analog.make_circuit(rng) for _ in range(31)]
    x = np.stack([gen_audio.signal(rng) for _ in circs])
    ref, ok = analog.Batch(circs).audio(x, FS, nodes=[c["out"] for c in circs])
    worst, worst_np, fails, n = 0.0, 0.0, 0, 0
    for k, c in enumerate(circs):
        if not ok[k]:
            continue
        net = cnet.compile_net(c, FS)
        vc, v, okd = cnet.dc(c)
        y, info = cnet.run(net, x[k], vc, v)
        fails += info["fails"] + (not okd)
        worst = max(worst, np.abs(y - ref[k]).max())
        if k < 4:
            worst_np = max(worst_np, np.abs(cnet.run_np(net, x[k][:600], vc, v)[0] - y[:600]).max())
        n += 1
    print(f"vs reference solver, {n} circuits at 48 kHz: max |dV| {worst:.2e} V, unconverged samples {fails}; "
          f"C vs numpy loop {worst_np:.1e} V")

    net = cnet.compile_net(muff, FS)
    print(f"Big Muff: {len(muff['comps'])} components -> {net.nc} states (capacitors), {net.m} junction "
          f"voltages ({len(net.bjt)} transistors, {len(net.dio)} diodes), {cnet.n_weights(net)} weights")
    t0 = time.perf_counter()
    for _ in range(200):
        cnet.compile_net(muff, FS * 8)
    print(f"recompile (a knob move): {(time.perf_counter() - t0) / 200 * 1e3:.2f} ms in numpy")

    xs = np.concatenate([gen_audio.signal(rng) for _ in range(40)])  # 4 s, clips back to back
    prev = None
    for os_ in (1, 2, 4, 8, 16):
        best = 1e9
        for _ in range(3):
            t0 = time.perf_counter()
            y, info = cnet.simulate(muff, xs, FS, os_)
            best = min(best, time.perf_counter() - t0)
        line = (f"  {os_:2d}x: {len(xs) / FS / best:6.1f}x real time, {best / len(xs) * 1e6:5.2f} us per output sample, "
                f"{info['iters']:.2f} loop steps per solve (max {info['max_iters']}), unconverged {info['fails']}")
        if prev is not None:
            line += f", ESR of the rate below against this one {esr(prev[2000:], y[2000:]):.5f}"
        print(line)
        prev = y

    rt, its, bad = [], [], 0
    for c in circs[1:]:
        t0 = time.perf_counter()
        y, info = cnet.simulate(c, xs[:FS], FS, 8)
        rt.append(1.0 / (time.perf_counter() - t0))
        its.append(info["iters"])
        bad += info["fails"]
    print(f"31 family circuits at 8x: real-time factor median {np.median(rt):.1f} (min {min(rt):.1f}), "
          f"loop steps median {np.median(its):.2f}, unconverged samples {bad}")


if __name__ == "__main__":
    main()
