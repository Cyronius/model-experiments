# Compiles a circuit into a small recurrent network: capacitor states, solved weights, joint junction solve. 2026-12-01
import ctypes
import os
import subprocess
from types import SimpleNamespace

import numpy as np

VT = 0.02585
GMIN = 1e-9    # siemens from every node to ground; a circuit can override with "gmin"
GMIN_D = 1e-6  # siemens across every diode; override with "gmin_d"
HERE = os.path.dirname(os.path.abspath(__file__))


def _lexp(x):
    big = x > 40.0
    e = np.exp(np.minimum(x, 40.0))
    return np.where(big, e * (1 + x - 40.0), e), e


def _parts(c, fs):
    # A x = b + e_in u + (capacitor history) - Q i, with ground dropped
    N = c["n_nodes"]
    comps = c["comps"]
    srcs = [x for x in comps if x[0] == "V"] + [x for x in comps if x[0] == "VS"]
    assert sum(x[0] == "VS" for x in comps) == 1, "exactly one input source"
    n = N + len(srcs)
    A = np.zeros((n, n))
    b, e_in = np.zeros(n), np.zeros(n)
    A[np.arange(1, N), np.arange(1, N)] += c.get("gmin", GMIN)
    gmin_d = c.get("gmin_d", GMIN_D)

    def unit(k):
        e = np.zeros(n)
        e[k] = 1.0
        return e

    def stamp(a, bb, g):
        A[a, a] += g
        A[bb, bb] += g
        A[a, bb] -= g
        A[bb, a] -= g

    Sc, Gc, P, Q, dio, bjt = [], [], [], [], [], []
    for kind, t, v in comps:
        if kind == "R":
            stamp(t[0], t[1], 1.0 / v[0])
        elif kind == "C":
            Sc.append(unit(t[0]) - unit(t[1]))
            Gc.append(v[0] * fs if fs else 0.0)
            if fs:
                stamp(t[0], t[1], v[0] * fs)
        elif kind == "D":
            stamp(t[0], t[1], gmin_d)
            P.append(unit(t[0]) - unit(t[1]))
            Q.append(unit(t[0]) - unit(t[1]))
            dio.append((len(P) - 1, v[0], v[1] * VT))
        elif kind == "Q":
            cc, bb, ee = t
            P.append(unit(bb) - unit(ee))  # vbe; its current slot holds ic
            Q.append(unit(cc) - unit(ee))
            P.append(unit(bb) - unit(cc))  # vbc; its current slot holds ib
            Q.append(unit(bb) - unit(ee))
            bjt.append((len(P) - 2, len(P) - 1, v[0], v[1], v[2]))
    for k, (kind, t, v) in enumerate(srcs):
        r = N + k
        A[t[0], r] += 1
        A[t[1], r] -= 1
        A[r, t[0]] += 1
        A[r, t[1]] -= 1
        if kind == "V":
            b[r] = v[0]
        else:
            e_in[r] = 1.0
    keep = np.arange(1, n)
    col = lambda rows: np.array(rows).reshape(len(rows), n)[:, keep]
    return SimpleNamespace(A=A[np.ix_(keep, keep)], b=b[keep], e_in=e_in[keep], Sc=col(Sc).T, Gc=np.array(Gc),
                           P=col(P), Q=col(Q).T, e_out=unit(c["out"])[keep], dio=dio, bjt=bjt)


def _devices(net, v):
    m = len(v)
    i, G = np.zeros(m), np.zeros((m, m))
    for j, Is, nvt in net.dio:
        e, de = _lexp(v[j] / nvt)
        i[j], G[j, j] = Is * (e - 1), Is * de / nvt
    for jb, jc, Is, bf, br in net.bjt:
        ebe, dbe = _lexp(v[jb] / VT)
        ebc, dbc = _lexp(v[jc] / VT)
        gbe, gbc = Is * dbe / VT, Is * dbc / VT
        i[jb] = Is * (ebe - ebc) - Is / br * (ebc - 1)
        i[jc] = Is / bf * (ebe - 1) + Is / br * (ebc - 1)
        G[jb, jb], G[jb, jc], G[jc, jb], G[jc, jc] = gbe, -gbc - gbc / br, gbe / bf, gbc / br
    return i, G


def _limits(net, m):
    vt, vcrit = np.full(m, VT), np.zeros(m)
    for j, Is, nvt in net.dio:
        vt[j], vcrit[j] = nvt, nvt * np.log(nvt / (np.sqrt(2) * Is))
    for jb, jc, Is, bf, br in net.bjt:
        vcrit[jb] = vcrit[jc] = VT * np.log(VT / (np.sqrt(2) * Is))
    return vt, vcrit


def newton(net, K, p, v, tol=1e-9, maxit=200):
    # solves v + K i(v) = p from the guess v; returns v, i, iterations, converged
    m = len(v)
    if m == 0:  # no diodes or transistors: a linear filter
        return v, np.zeros(0), 0, True
    vt, vcrit = _limits(net, m)
    for it in range(1, maxit + 1):
        i, G = _devices(net, v)
        dv = np.linalg.solve(np.eye(m) + K @ G, p - v - K @ i)
        vn = v + dv
        lim = (vn > vcrit) & (np.abs(dv) > 2 * vt)
        if lim.any():
            arg = 1 + dv / vt
            up = np.where(arg > 0, v + vt * np.log(np.maximum(arg, 1e-300)), vcrit)
            cold = vt * np.log(np.maximum(vn, 1e-300) / vt)
            vn = np.where(lim, np.where(v > 0, up, cold), vn)
        elif np.abs(dv).max() < tol:
            return vn, i + G @ dv, it, True
        v = vn
    return v, _devices(net, v)[0], maxit, False


def _dc(c, steps):
    s = _parts(c, None)
    W = np.linalg.inv(s.A)
    net = SimpleNamespace(dio=s.dio, bjt=s.bjt)
    K, d = s.P @ W @ s.Q, s.P @ W @ s.b
    v, i, ok = np.zeros(len(d)), np.zeros(len(d)), True
    for sc in np.linspace(1.0 / steps, 1.0, steps):  # ramp the supply up so Newton starts close
        v, i, _, ok = newton(net, K, sc * d, v)
    return s, W @ (s.b - s.Q @ i), v, ok


def dc(c, steps=6):
    # operating point with the input at 0 V: capacitor voltages, junction voltages, ok
    s, x, v, ok = _dc(c, steps)
    return s.Sc.T @ x, v, ok


def dc_nodes(c, steps=6):
    # operating point as one voltage per node (index 0 is ground)
    s, x, v, ok = _dc(c, steps)
    assert ok
    return np.r_[0.0, x[:c["n_nodes"] - 1]]


def compile_net(c, fs):
    s = _parts(c, fs)
    W = np.linalg.inv(s.A)
    WS = (W @ s.Sc) * s.Gc  # effect of each capacitor's previous voltage on the unknowns
    f = np.ascontiguousarray
    return SimpleNamespace(
        nc=s.Sc.shape[1], m=s.P.shape[0], fs=fs, dio=s.dio, bjt=s.bjt,
        A=f(s.Sc.T @ WS), B=f(s.Sc.T @ W @ s.e_in), c=f(s.Sc.T @ W @ s.b), C=f(s.Sc.T @ W @ s.Q),
        D=f(s.P @ WS), E=f(s.P @ W @ s.e_in), d=f(s.P @ W @ s.b), K=f(s.P @ W @ s.Q),
        L=f(s.e_out @ WS), M=float(s.e_out @ W @ s.e_in), l0=float(s.e_out @ W @ s.b), N=f(s.e_out @ W @ s.Q))


def n_weights(net):
    return sum(np.size(getattr(net, k)) for k in "ABcCDEdKLN") + 2


def run_np(net, u, vc, v):
    # slow reference loop; returns y and mean Newton iterations
    vc, v = vc.copy(), v.copy()
    y, its = np.zeros(len(u)), 0
    for s, us in enumerate(u):
        v, i, it, _ = newton(net, net.K, net.D @ vc + net.E * us + net.d, v)
        its += it
        y[s] = net.L @ vc + net.M * us + net.l0 - net.N @ i
        vc = net.A @ vc + net.B * us + net.c - net.C @ i
    return y, its / len(u)


_lib = None


def _load():
    global _lib
    if _lib is None:
        so, src = os.path.join(HERE, "libcnet.so"), os.path.join(HERE, "cnet.c")
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            subprocess.check_call(["gcc", "-O3", "-march=native", "-fno-math-errno", "-shared", "-fPIC", "-o", so, src, "-lm"])
        _lib = ctypes.CDLL(so)
        _lib.cnet_run.restype = ctypes.c_long
    return _lib


def run(net, u, vc, v, tol=1e-6, maxit=25, predict=True):
    # maxit is the plain-loop budget per sample before the piecewise walk starts
    lib = _load()
    dp = lambda a: np.ascontiguousarray(a, np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    ip = lambda a: np.ascontiguousarray(a, np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    dio, bjt = net.dio, net.bjt
    keep = [np.ascontiguousarray(a, np.float64) for a in (vc.copy(), v.copy(), u, np.zeros(len(u)))]
    vc_, v_, u_, y = keep
    stats = (ctypes.c_long * 3)()
    its = np.zeros(len(u), np.uint8)
    darr = [np.array([x[k] for x in dio], t) for k, t in ((0, np.int32), (1, np.float64), (2, np.float64))]
    qarr = [np.array([x[k] for x in bjt], t) for k, t in ((0, np.int32), (1, np.int32), (2, np.float64), (3, np.float64), (4, np.float64))]
    total = lib.cnet_run(
        ctypes.c_int(net.nc), ctypes.c_int(net.m), dp(net.A), dp(net.B), dp(net.c), dp(net.C), dp(net.D), dp(net.E),
        dp(net.d), dp(net.K), dp(net.L), ctypes.c_double(net.M), ctypes.c_double(net.l0), dp(net.N),
        ctypes.c_int(len(dio)), ip(darr[0]), dp(darr[1]), dp(darr[2]),
        ctypes.c_int(len(bjt)), ip(qarr[0]), ip(qarr[1]), dp(qarr[2]), dp(qarr[3]), dp(qarr[4]),
        vc_.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), v_.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        u_.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_long(len(u)), ctypes.c_double(tol), ctypes.c_int(maxit), ctypes.c_int(int(predict)), stats,
        its.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)))
    assert total >= 0, "circuit too large for the C runtime"
    return y, {"iters": total / len(u), "fails": stats[0], "max_iters": stats[1], "walks": stats[2], "its": its, "vc": vc_, "v": v_}


def _fir(os_, half=16, beta=8.0):
    n = np.arange(-half * os_, half * os_ + 1)
    h = np.sinc(n / os_ * 0.92) * np.kaiser(len(n), beta)
    return h / h.sum()


def upsample(x, os_):
    z = np.zeros(len(x) * os_)
    z[::os_] = x
    return np.convolve(z, _fir(os_) * os_, mode="same")


def downsample(y, os_):
    return np.convolve(y, _fir(os_), mode="same")[::os_]


def simulate(c, x, fs=48000, os_=8, **kw):
    net = compile_net(c, fs * os_)
    vc, v, ok = dc(c)
    if os_ == 1:
        return run(net, x, vc, v, **kw)
    y, info = run(net, upsample(x, os_), vc, v, **kw)
    return downsample(y, os_), info
