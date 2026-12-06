# Measures how slowly per-device or per-stage solves would agree if they only exchanged results. 2026-12-01
import os
import sys

import numpy as np

import cnet

sys.path.insert(0, os.path.join(cnet.HERE, "..", "adaptive-loop"))
import gen_audio  # noqa: E402


def blocks(c):
    # stages are devices joined through a shared node that is not a supply rail
    dev, nodes, k = [], [], 0
    for kind, t, _ in c["comps"]:
        if kind == "D":
            dev.append([k]); nodes.append(set(t)); k += 1
        elif kind == "Q":
            dev.append([k, k + 1]); nodes.append(set(t)); k += 2
    parent = list(range(len(dev)))

    def find(a):
        while parent[a] != a:
            a = parent[a]
        return a

    for a in range(len(dev)):
        for b in range(a):
            if (nodes[a] & nodes[b]) - {0, 1}:
                parent[find(a)] = find(b)
    stage = {}
    for a in range(len(dev)):
        stage.setdefault(find(a), []).extend(dev[a])
    return dev, list(stage.values())


def rho(J, groups):
    m = len(J)
    lower = np.zeros((m, m), bool)  # block lower triangle including the diagonal blocks
    for a, ga in enumerate(groups):
        for gb in groups[:a + 1]:
            lower[np.ix_(ga, gb)] = True
    DL, U = np.where(lower, J, 0.0), np.where(lower, 0.0, J)
    return np.abs(np.linalg.eigvals(np.linalg.solve(DL, -U))).max()


def main():
    c = gen_audio.fixed_muff()
    dev, stage = blocks(c)
    print(f"blocks: {len(dev)} devices {[len(g) for g in dev]}, {len(stage)} stages {[len(g) for g in stage]}")
    rng = np.random.default_rng(3)
    for os_ in (1, 8):
        net = cnet.compile_net(c, 48000 * os_)
        out = {"device": [], "stage": []}
        cond = []
        for _ in range(6):
            x = gen_audio.signal(rng)[:1200]
            u = x if os_ == 1 else cnet.upsample(x, os_)
            vc, v, _ = cnet.dc(c)
            for s, us in enumerate(u):
                v, i, _, _ = cnet.newton(net, net.K, net.D @ vc + net.E * us + net.d, v)
                vc = net.A @ vc + net.B * us + net.c - net.C @ i
                if s % (4 * os_) == 0:
                    J = np.eye(net.m) + net.K @ cnet._devices(net, v)[1]
                    out["device"].append(rho(J, dev))
                    out["stage"].append(rho(J, stage))
        for name, r in out.items():
            r = np.array(r)
            sweeps = np.log(1e-6) / np.log(np.minimum(np.median(r), 0.999999))
            print(f"  {os_}x, one block per {name}: rho median {np.median(r):.3f}, 90th pct {np.percentile(r, 90):.3f}, "
                  f"max {r.max():.2f}; samples with rho >= 1: {(r >= 1).mean():.1%}; "
                  f"sweeps to 1e-6 at the median {sweeps:.0f}")


if __name__ == "__main__":
    main()
