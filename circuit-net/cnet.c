// Per-sample runtime for a compiled circuit network; built by cnet.py. 2026-12-01
#include <math.h>
#include <string.h>

#define MAXM 64
#define VT 0.02585

typedef struct {
    int m, nd, nq;
    const double *K;
    const int *dport; const double *dIs, *dnvt;
    const int *qbe, *qbc; const double *qIs, *qbf, *qbr;
    double pvt[MAXM], pvc[MAXM];  // per junction: thermal voltage and the voltage above which steps are limited
} Dev;

static inline void lexp(double x, double *e, double *de) {
    // linear above 40 so a wild Newton step cannot overflow
    if (x > 40.0) { double b = exp(40.0); *e = b * (1.0 + x - 40.0); *de = b; }
    else { double b = exp(x); *e = b; *de = b; }
}

// SPICE junction limiting: stops one Newton step from running far up the exponential
static inline double pnjlim(double vnew, double vold, double vt, double vcrit, int *lim) {
    if (vnew > vcrit && fabs(vnew - vold) > 2.0 * vt) {
        if (vold > 0.0) {
            double arg = 1.0 + (vnew - vold) / vt;
            vnew = arg > 0.0 ? vold + vt * log(arg) : vcrit;
        } else {
            vnew = vt * log(vnew / vt);
        }
        *lim = 1;
    }
    return vnew;
}

static void solve(int m, double *J, double *r) {
    for (int k = 0; k < m; k++) {
        int piv = k;
        double best = fabs(J[k * m + k]);
        for (int q = k + 1; q < m; q++)
            if (fabs(J[q * m + k]) > best) { best = fabs(J[q * m + k]); piv = q; }
        if (piv != k) {
            for (int j = k; j < m; j++) { double t = J[k * m + j]; J[k * m + j] = J[piv * m + j]; J[piv * m + j] = t; }
            double t = r[k]; r[k] = r[piv]; r[piv] = t;
        }
        double inv = 1.0 / J[k * m + k];
        for (int q = k + 1; q < m; q++) {
            double f = J[q * m + k] * inv;
            if (f == 0.0) continue;
            for (int j = k + 1; j < m; j++) J[q * m + j] -= f * J[k * m + j];
            r[q] -= f * r[k];
        }
    }
    for (int k = m - 1; k >= 0; k--) {
        double s = r[k];
        for (int j = k + 1; j < m; j++) s -= J[k * m + j] * r[j];
        r[k] = s / J[k * m + k];
    }
}

static void currents(const Dev *D, const double *v, double *i, double *gd, double *g11, double *g12, double *g21, double *g22) {
    for (int j = 0; j < D->nd; j++) {
        double e, de; int q = D->dport[j];
        lexp(v[q] / D->dnvt[j], &e, &de);
        i[q] = D->dIs[j] * (e - 1.0);
        gd[j] = D->dIs[j] * de / D->dnvt[j];
    }
    for (int j = 0; j < D->nq; j++) {
        double ebe, dbe, ebc, dbc; int qb = D->qbe[j], qc = D->qbc[j];
        lexp(v[qb] / VT, &ebe, &dbe);
        lexp(v[qc] / VT, &ebc, &dbc);
        double Is = D->qIs[j], gbe = Is * dbe / VT, gbc = Is * dbc / VT;
        i[qb] = Is * (ebe - ebc) - Is / D->qbr[j] * (ebc - 1.0);               // collector current
        i[qc] = Is / D->qbf[j] * (ebe - 1.0) + Is / D->qbr[j] * (ebc - 1.0);   // base current
        g11[j] = gbe; g12[j] = -gbc - gbc / D->qbr[j];
        g21[j] = gbe / D->qbf[j]; g22[j] = gbc / D->qbr[j];
    }
}

// Newton loop for v + K i(v) = p; returns 1 with v and i solved, or 0 with v wherever it ended
static int settle(const Dev *D, const double *p, double *v, double *i, double tol, int maxit, int *used) {
    int m = D->m;
    double g[MAXM], J[MAXM * MAXM], gd[MAXM], g11[MAXM], g12[MAXM], g21[MAXM], g22[MAXM];
    const double *K = D->K;
    for (int it = 1; it <= maxit; it++) {
        currents(D, v, i, gd, g11, g12, g21, g22);
        for (int r = 0; r < m; r++) {
            double a = v[r] - p[r];
            const double *Kr = K + r * m;
            for (int k = 0; k < m; k++) a += Kr[k] * i[k];
            g[r] = -a;
            double *Jr = J + r * m;
            memset(Jr, 0, m * sizeof(double));
            Jr[r] = 1.0;
            for (int j = 0; j < D->nd; j++) Jr[D->dport[j]] += Kr[D->dport[j]] * gd[j];
            for (int j = 0; j < D->nq; j++) {
                int qb = D->qbe[j], qc = D->qbc[j];
                Jr[qb] += Kr[qb] * g11[j] + Kr[qc] * g21[j];
                Jr[qc] += Kr[qb] * g12[j] + Kr[qc] * g22[j];
            }
        }
        solve(m, J, g);  // g now holds the step dv
        double maxdv = 0.0; int lim = 0;
        for (int r = 0; r < m; r++) {
            if (fabs(g[r]) > maxdv) maxdv = fabs(g[r]);
            double vn = pnjlim(v[r] + g[r], v[r], D->pvt[r], D->pvc[r], &lim);
            g[r] = vn - v[r];
        }
        if (!(maxdv < 1e30)) { *used = it; return 0; }  // blew up (also catches NaN)
        if (!lim && maxdv < tol) {  // accept; update currents to first order (error ~ dv^2)
            for (int j = 0; j < D->nd; j++) i[D->dport[j]] += gd[j] * g[D->dport[j]];
            for (int j = 0; j < D->nq; j++) {
                int qb = D->qbe[j], qc = D->qbc[j];
                double a = g11[j] * g[qb] + g12[j] * g[qc], b = g21[j] * g[qb] + g22[j] * g[qc];
                i[qb] += a; i[qc] += b;
            }
            for (int r = 0; r < m; r++) v[r] += g[r];
            *used = it;
            return 1;
        }
        for (int r = 0; r < m; r++) v[r] += g[r];
    }
    *used = maxit;
    return 0;
}

// stats: [0] samples that never settled (voltages held), [1] most steps in one sample, [2] samples that needed the walk
long cnet_run(int nc, int m,
              const double *A, const double *B, const double *c, const double *C,
              const double *D, const double *E, const double *d, const double *K,
              const double *L, double M, double l0, const double *N,
              int nd, const int *dport, const double *dIs, const double *dnvt,
              int nq, const int *qbe, const int *qbc, const double *qIs, const double *qbf, const double *qbr,
              double *vc, double *v, const double *u, double *y, long S,
              double tol, int maxit, int predict, long *stats, unsigned char *its_out) {
    double p[MAXM], i[MAXM], vs[MAXM], vprev[MAXM], p0[MAXM], pk[MAXM], vcn[4 * MAXM];
    double gd[MAXM], g11[MAXM], g12[MAXM], g21[MAXM], g22[MAXM];
    long total = 0;
    stats[0] = stats[1] = stats[2] = 0;
    if (m > MAXM || nc > 4 * MAXM) return -1;
    Dev dev = {m, nd, nq, K, dport, dIs, dnvt, qbe, qbc, qIs, qbf, qbr};
    for (int j = 0; j < nd; j++) { dev.pvt[dport[j]] = dnvt[j]; dev.pvc[dport[j]] = dnvt[j] * log(dnvt[j] / (M_SQRT2 * dIs[j])); }
    for (int j = 0; j < nq; j++) {
        double vcrit = VT * log(VT / (M_SQRT2 * qIs[j]));
        dev.pvt[qbe[j]] = VT; dev.pvc[qbe[j]] = vcrit; dev.pvt[qbc[j]] = VT; dev.pvc[qbc[j]] = vcrit;
    }
    memcpy(vprev, v, m * sizeof(double));
    for (long s = 0; s < S; s++) {
        double us = u[s];
        for (int r = 0; r < m; r++) {
            double a = E[r] * us + d[r];
            for (int k = 0; k < nc; k++) a += D[r * nc + k] * vc[k];
            p[r] = a;
        }
        memcpy(vs, v, m * sizeof(double));  // the last solution
        if (predict) {  // start from a straight-line guess through the last two solutions
            for (int r = 0; r < m; r++) {
                int lim = 0;
                v[r] = pnjlim(2.0 * vs[r] - vprev[r], vs[r], dev.pvt[r], dev.pvc[r], &lim);
            }
        }
        memcpy(vprev, vs, m * sizeof(double));
        int used = 0, it = 0;
        int ok = settle(&dev, p, v, i, tol, maxit, &used);
        it += used;
        if (!ok) {  // go back to the last solution and walk the right-hand side over in 4, 16, 64, 256 pieces
            stats[2]++;
            currents(&dev, vs, i, gd, g11, g12, g21, g22);
            for (int r = 0; r < m; r++) {  // the right-hand side that the last solution solves exactly
                double a = vs[r];
                for (int k = 0; k < m; k++) a += K[r * m + k] * i[k];
                p0[r] = a;
            }
            for (int pieces = 4; pieces <= 256 && !ok; pieces *= 4) {
                memcpy(v, vs, m * sizeof(double));
                ok = 1;
                for (int q = 1; q <= pieces && ok; q++) {
                    double lam = (double)q / pieces;
                    for (int r = 0; r < m; r++) pk[r] = p0[r] + lam * (p[r] - p0[r]);
                    ok = settle(&dev, pk, v, i, tol, maxit, &used);
                    it += used;
                }
            }
            if (!ok) {
                stats[0]++;
                memcpy(v, vs, m * sizeof(double));
                currents(&dev, v, i, gd, g11, g12, g21, g22);
            }
        }
        total += it;
        if (it > stats[1]) stats[1] = it;
        if (its_out) its_out[s] = it > 255 ? 255 : (unsigned char)it;
        double out = M * us + l0;
        for (int k = 0; k < nc; k++) out += L[k] * vc[k];
        for (int k = 0; k < m; k++) out -= N[k] * i[k];
        y[s] = out;
        for (int r = 0; r < nc; r++) {
            double a = B[r] * us + c[r];
            const double *Ar = A + r * nc, *Cr = C + r * m;
            for (int k = 0; k < nc; k++) a += Ar[k] * vc[k];
            for (int k = 0; k < m; k++) a -= Cr[k] * i[k];
            vcn[r] = a;
        }
        memcpy(vc, vcn, nc * sizeof(double));
    }
    return total;
}
