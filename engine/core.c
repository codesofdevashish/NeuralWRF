/* NeuralWRF browser engine: a C port of neuralwrf/dynamics.py, closures/mixing.py, closures/neural.py and
 * physics/kessler.py for uniform levels and periodic sides. physics.c adds, for set-ups of kind 2 only, rotation, open edges,
 * ground and sea, sunlight, ice, charge and chemistry; kinds 0 and 1 are untouched by it.
 *
 * One source, two builds: `real` is float in WebAssembly and double in the native test library, which
 * tests/test_web_engine.py compares with PyTorch. Names follow the Python code; see docs/DESIGN.md for the equations.
 *
 * Arrays are [k][j][i] with 3 halo cells in x, and in y when ny > 1. ROW(f,k,j)[i] is valid for i = -3 .. nx+2.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef real
#define real float
#endif
#ifdef __wasm__
#define API __attribute__((visibility("default")))
#else
#define API
#endif

#define G 9.81
#define RD 287.0
#define CP 1004.5
#define GAMMA (CP / (CP - RD))
#define KAPPA (RD / CP)
#define P0 1.0e5
#define RV_RD (461.6 / RD)
#define LV 2.5e6
#define TREF 300.0

#define MAXQ 16                                                        /* 3 or 6 kinds of water, then 5 charges, then 5 chemicals */
enum { RP, FLU, FLV, FLW, TP, Q0, Q1, Q2, NSTATE = Q0 + MAXQ };                      /* prognostic: rho', rho u, rho v, rho w, (rho th)', rho q */
enum { S = 0, OLD = NSTATE, RHO = 2 * NSTATE, PU, PV, PW, TH, PQ,         /* state, step start, primitives */
       PQ0 = PQ + MAXQ, RHO0 = PQ0 + MAXQ, FU, FV, FW, FT, RU, RV, RW, RR, RT, CQ, PP,
       UP, VP, WP, R2, T2, PA, PO, C2, TA, TI, TC, SU, SV, SW, AX, AY, AZ, LOW, LIM, NFIELD,
       KM = VP, KH = R2, CM = T2, CH = PA, X0 = PO };                     /* the closure borrows acoustic work arrays */

static int nx, ny, nz, HY, SY, SZ, water, neural, interval, nac = 6, nq, nload, general, iE, iC;
static long N, step_no;
static real dx, dy, dz, dt, Kmom, Kscal, zrat = 1, fcor, *frow;                /* frow: rotation by row, when the area is given by latitude */
static double Ps = P0;
static real *mem[NFIELD], *F[NFIELD], *rain, *buf;
static double pb[513], rb[513], thb[513], qvb[513], ub[513], vb[513], in_[8][512];
static real Pb[513], Rb[513], Tb[513], THb[513], Qb[513], Ub[513], Vb[513];
static real net[4096];
static double out_[16];

#define ROW(f, k, j) ((f) + (long)(k) * SZ + ((j) + HY) * SY + 3)
#define FORI for (int i = 0; i < nx; i++)
#define FORJ for (int j = 0; j < ny; j++)
#define IVDEP _Pragma("clang loop vectorize(assume_safety)")
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))

static void fill(real *f, int levels)
{
    for (int k = 0; k < levels; k++) {
        FORJ {
            real *r = ROW(f, k, j);
            for (int h = 1; h <= 3; h++) { r[-h] = r[nx - h]; r[nx - 1 + h] = r[h - 1]; }
        }
        for (int h = 1; h <= HY; h++) {
            memcpy(ROW(f, k, -h) - 3, ROW(f, k, ny - h) - 3, SY * sizeof(real));
            memcpy(ROW(f, k, ny - 1 + h) - 3, ROW(f, k, h - 1) - 3, SY * sizeof(real));
        }
    }
}

/* (1+x)^p - 1 by its binomial series: no cancellation, vectorises, exact to round-off for |x| < 0.15 */
#define NC 16
static real cg[NC], ck[NC];
static inline real powm1(const real *c, real x)
{
    real s = c[NC - 1];
    for (int m = NC - 2; m >= 0; m--) s = s * x + c[m];
    return s * x;
}

/* ------------------------------------------------------------------ hydrostatic base state, in double */
static double qsat(double p, double T) { return 380.0 / p * exp(17.27 * (T - 273.0) / (T - 36.0)); }

static void column(double pk, double th, double rh, double qmax, double *r, double *q)
{
    *q = 0;
    if (rh >= 10) *q = rh - 10;                                             /* 10 + mixing ratio: given, not relative */
    else if (rh >= 0) { double T = th * pow(pk / P0, KAPPA); *q = fmin(rh * qsat(pk, T), qmax); }
    *r = P0 / (RD * th * (1 + RV_RD * *q)) * pow(pk / P0, 1 / GAMMA);
}

static void base_state(const double *th, const double *rh, double qmax)
{
    double d = dz;
    for (int k = 0; k < nz; k++) {
        double pk = k ? pb[k - 1] : Ps, r, q, new;
        for (int it = 0; it < 200; it++) {
            column(pk, th[k], rh[k], qmax, &r, &q);
            new = k ? pb[k - 1] - G * 0.5 * (r * (1 + q) + rb[k - 1] * (1 + qvb[k - 1])) * d : Ps - G * r * (1 + q) * 0.5 * d;
            int done = fabs(new - pk) < 1e-8;
            pk = new;
            if (done) break;
        }
        pb[k] = pk;
        column(pk, th[k], rh[k], qmax, &r, &q);
        rb[k] = r; qvb[k] = q; thb[k] = th[k] * (1 + RV_RD * q);
    }
    for (int k = 0; k < nz; k++) {
        Pb[k] = pb[k]; Rb[k] = rb[k]; Tb[k] = thb[k]; THb[k] = rb[k] * thb[k]; Qb[k] = qvb[k]; Ub[k] = ub[k]; Vb[k] = vb[k];
    }
}

static void general_sizes(void);
static int general_init(double, double, double);
static void physics(void);

static double wrap(double x, double L) { return x - L * floor((x + 0.5 * L) / L); }

/* kind 0: cold outflow (a = amplitude K, b = stability 1/s); kind 1: supercell (a = bubble K, b = shear m/s, c = qv max kg/kg).
 * Returns 0, or 1 if there is not enough memory. */
API int nw_init(int kind, int nx_, int ny_, int nz_, double lx, double ly, double lz, double dt_, double a, double b, double c,
                double K, double Ks, int neural_, int interval_)
{
    nx = nx_; ny = ny_; nz = nz_; dx = lx / nx; dy = ly / ny; dz = lz / nz; dt = dt_;
    general = kind == 2; if (general) general_sizes(); else { zrat = 1; fcor = 0; free(frow); frow = 0; Ps = P0; nload = kind == 1 ? 3 : 0; nq = nload; iE = iC = 0; }
    water = kind >= 1; neural = neural_; interval = interval_; Kmom = K; Kscal = Ks; step_no = 0;
    HY = ny > 1 ? 3 : 0; SY = nx + 6; SZ = SY * (ny + 2 * HY); N = (long)SZ * (nz + 1);
    if (nz > 500) return 1;
    for (int f = 0; f < NFIELD; f++) { free(mem[f]); mem[f] = F[f] = 0; }
    free(rain); free(buf);
    int full = 0;
    for (int f = 0; f < NFIELD; f++) {                                  /* only the scalars in use take memory */
        if ((f >= Q0 && f < NSTATE && f - Q0 >= nq) || (f >= OLD + Q0 && f < RHO && f - OLD - Q0 >= nq) || (f >= PQ && f < PQ0 && f - PQ >= nq) || (f >= PQ0 && f < RHO0 && f - PQ0 >= nq)) continue;
        if (!(F[f] = mem[f] = calloc((size_t)N, sizeof(real)))) full = 1;
    }
    rain = calloc((size_t)nx * ny, sizeof(real));
    buf = calloc((size_t)(nx + 8) * (6 * (nz + 2) + 2 * ny + 16), sizeof(real));
    if (full || !rain || !buf) return 1;
    double g1 = GAMMA, k1 = KAPPA * GAMMA;
    for (int m = 0; m < NC; m++) { cg[m] = g1; ck[m] = k1; g1 *= (GAMMA - 1 - m) / (m + 2); k1 *= (KAPPA * GAMMA - 1 - m) / (m + 2); }

    double th[512], rh[512];
    for (int k = 0; k < nz; k++) {
        double z = (k + 0.5) * lz / nz;
        ub[k] = vb[k] = 0; rh[k] = -1;
        if (general) { th[k] = in_[0][k]; rh[k] = 10 + in_[1][k]; ub[k] = in_[2][k]; vb[k] = in_[3][k]; }
        else if (kind == 0) th[k] = 300.0 * exp(b * b * z / G);
        else {
            double s = pow(z / 12e3, 1.25), us = b;
            th[k] = z <= 12e3 ? 300.0 + 43.0 * s : 343.0 * exp(G * (z - 12e3) / (CP * 213.0));
            rh[k] = z <= 12e3 ? 1 - 0.75 * s : 0.25;
            ub[k] = z < 4e3 ? us * z / 5e3 - 15.0 : z > 6e3 ? us - 15.0 : (-0.8 + 3 * z / 5e3 - 1.25 * (z / 5e3) * (z / 5e3)) * us - 15.0;
        }
    }
    base_state(th, rh, c);
    if (general) return general_init(lx, ly, lz);
    for (int k = 0; k < nz; k++) FORJ {
        double z = (k + 0.5) * lz / nz, y = ny > 1 ? wrap((j + 0.5) * ly / ny - 0.5 * ly, ly) : 0;
        real *r = ROW(F[RP], k, j);
        FORI {
            double x = wrap((i + 0.5) * lx / nx - 0.5 * lx, lx), t;
            if (kind == 0) {
                double d = sqrt(x * x / 16e6 + (z - 3000) * (z - 3000) / 4e6);
                t = d <= 1 ? a * 0.5 * (cos(M_PI * d) + 1) / pow(pb[k] / P0, KAPPA) : 0;
            } else {
                double d = fmin(sqrt((x * x + y * y) / 1e8 + (z - 1500) * (z - 1500) / 2.25e6), 1), h = cos(0.5 * M_PI * d);
                t = a * h * h * (1 + RV_RD * qvb[k]);
            }
            r[i] = -rb[k] * t / (thb[k] + t);
        }
    }
    fill(F[RP], nz);
    for (int k = 0; k < nz; k++) FORJ {
        real *r = ROW(F[RP], k, j), *U = ROW(F[FLU], k, j), *q = ROW(F[Q0], k, j);
        FORI { U[i] = Ub[k] * (real)0.5 * (Rb[k] + r[i] + (Rb[k] + r[i - 1])); if (water) q[i] = Qb[k] * (Rb[k] + r[i]); }
    }
    for (int f = 0; f < Q0 + nq; f++) fill(F[f], nz + (f == FLW));
    return 0;
}

/* ------------------------------------------------------------------ diagnostics of one stage */
static void primitives(void)
{
    for (int k = 0; k < nz; k++) for (int j = -HY; j < ny + HY; j++) {
        real *restrict rho = ROW(F[RHO], k, j), *restrict pp = ROW(F[PP], k, j), *restrict cq = ROW(F[CQ], k, j), *restrict th = ROW(F[TH], k, j);
        const real *rp = ROW(F[RP], k, j), *tp = ROW(F[TP], k, j), iT = 1 / THb[k];
        IVDEP for (int i = -3; i < nx + 3; i++) {
            rho[i] = Rb[k] + rp[i];
            th[i] = (tp[i] - Tb[k] * rp[i]) / rho[i];
            pp[i] = Pb[k] * powm1(cg, tp[i] * iT);
            cq[i] = 1;
        }
        if (water) {
            const real *a = ROW(F[Q0], k, j), *b = ROW(F[Q1], k, j), *c = ROW(F[Q2], k, j);
            real *restrict x = ROW(F[PQ], k, j), *restrict y = ROW(F[PQ + 1], k, j), *restrict z = ROW(F[PQ + 2], k, j);
            IVDEP for (int i = -3; i < nx + 3; i++) {
                real ir = 1 / rho[i];
                x[i] = a[i] * ir; y[i] = b[i] * ir; z[i] = c[i] * ir;
                cq[i] = 1 / (1 + x[i] + y[i] + z[i]);
            }
            for (int n = 3; n < nq; n++) {
                const real *e = ROW(F[Q0 + n], k, j); real *restrict g = ROW(F[PQ + n], k, j);
                if (n < nload) { IVDEP for (int i = -3; i < nx + 3; i++) { g[i] = e[i] / rho[i]; cq[i] = cq[i] / (1 + g[i] * cq[i]); } }
                else IVDEP for (int i = -3; i < nx + 3; i++) g[i] = e[i] / rho[i];
            }
        }
    }
    for (int k = 0; k < nz; k++) FORJ {
        const real *r = ROW(F[RHO], k, j), *U = ROW(F[FLU], k, j), *W = ROW(F[FLW], k, j);
        real *restrict u = ROW(F[PU], k, j), *restrict w = ROW(F[PW], k, j);
        IVDEP FORI u[i] = U[i] / ((real)0.5 * (r[i] + r[i - 1]));
        if (ny > 1) {
            const real *V = ROW(F[FLV], k, j), *rs = ROW(F[RHO], k, j - 1);
            real *restrict v = ROW(F[PV], k, j);
            IVDEP FORI v[i] = V[i] / ((real)0.5 * (r[i] + rs[i]));
        }
        if (k) { const real *d = ROW(F[RHO], k - 1, j); IVDEP FORI w[i] = W[i] / ((real)0.5 * (r[i] + d[i])); }
    }
    fill(F[PU], nz); fill(F[PW], nz + 1);
    if (ny > 1) fill(F[PV], nz);
}

/* ------------------------------------------------------------------ advection */
static inline void flux5(real *restrict f, const real *q, const real *m, long s, int n)
{
    IVDEP for (int i = 0; i < n; i++) {
        real a = q[i], b = q[i - s], c = q[i + s], d = q[i - 2 * s], e = q[i + 2 * s], g = q[i - 3 * s];
        real sym = 37 * (a + b) - 8 * (c + d) + (e + g), dis = 10 * (a - b) - 5 * (c - d) + (e - g);
        f[i] = (m[i] * sym - (real)fabs(m[i]) * dis) * (real)(1.0 / 60);
    }
}
/* flux between vertical neighbours n-1 and n of a stack of `len` values */
static inline void fluxz(real *restrict f, const real *q, const real *m, int n, int len)
{
    const real *a = q, *b = q - SZ;
    if (n == 1 || n == len - 1) { IVDEP FORI f[i] = m[i] * (real)0.5 * (a[i] + b[i]); return; }
    const real *c = q + SZ, *d = q - 2 * SZ;
    IVDEP FORI f[i] = (m[i] * (7 * (a[i] + b[i]) - (c[i] + d[i])) + (real)fabs(m[i]) * ((c[i] - d[i]) - 3 * (a[i] - b[i]))) * (real)(1.0 / 12);
}

enum { AT_C, AT_U, AT_V, AT_W };
static inline void mean2(real *restrict m, const real *a, const real *b, int n) { IVDEP for (int i = 0; i < n; i++) m[i] = (real)0.5 * (a[i] + b[i]); }

/* out = -div(m q), with mass fluxes averaged to the stagger of q. `off` is subtracted via a level constant added to q. */
static void advect(const real *q, int at, real *out)
{
    const real *U = F[FLU], *V = F[FLV], *W = F[FLW];
    const int len = nz + (at == AT_W), k0 = at == AT_W, k1 = nz, w = nx + 8;
    real *fx = buf, *m = buf + w, *fy[2] = { buf + 2 * w, buf + 3 * w }, *Gz[2] = { buf + 4 * w, buf + (4 + ny) * w };
    const real rx = 1 / dx, ry = 1 / dy, rz = 1 / dz;
#define ZFLUX(n, dst) do { if ((n) <= 0 || (n) >= len) memset(dst, 0, nx * sizeof(real)); else { \
        const real *wn = ROW(W, n, j); \
        if (at == AT_C) fluxz(dst, ROW(q, n, j), wn, n, len); \
        else { mean2(m, wn, at == AT_U ? wn - 1 : at == AT_V ? wn - SY : wn - SZ, nx); fluxz(dst, ROW(q, n, j), m, n, len); } } } while (0)
    FORJ ZFLUX(k0, Gz[k0 & 1] + j * w);
    for (int k = k0; k < k1; k++) {
        real *lo = Gz[k & 1], *hi = Gz[(k + 1) & 1];
        for (int j = 0; j < ny; j++) {
            const real *qr = ROW(q, k, j), *u = ROW(U, k, j);
            real *restrict o = ROW(out, k, j);
            ZFLUX(k + 1, hi + j * w);
            if (at == AT_C) flux5(fx, qr, u, 1, nx + 1);
            else { mean2(m, u, at == AT_U ? u - 1 : at == AT_V ? u - SY : u - SZ, nx + 1); flux5(fx, qr, m, 1, nx + 1); }
            const real *l = lo + j * w, *h = hi + j * w;
            IVDEP FORI o[i] = -(fx[i + 1] - fx[i]) * rx - (h[i] - l[i]) * rz;
            if (ny > 1) {
                for (int s = j ? 1 : 0; s < 2; s++) {
                    const real *v = ROW(V, k, j + s), *qy = ROW(q, k, j + s);
                    real *f = fy[(j + s) & 1];
                    if (at == AT_C) flux5(f, qy, v, SY, nx);
                    else { mean2(m, v, at == AT_U ? v - 1 : at == AT_V ? v - SY : v - SZ, nx); flux5(f, qy, m, SY, nx); }
                }
                const real *a = fy[j & 1], *b = fy[(j + 1) & 1];
                IVDEP FORI o[i] -= (b[i] - a[i]) * ry;
            }
        }
    }
}

static void slow_tendencies(void)
{
    advect(F[PU], AT_U, F[RU]);
    if (ny > 1) advect(F[PV], AT_V, F[RV]);
    advect(F[PW], AT_W, F[RW]);
    /* theta_m is advected as a departure from 300 K */
    for (int k = 0; k < nz; k++) for (int j = -HY; j < ny + HY; j++) {
        real *t = ROW(F[LOW], k, j), c = Tb[k] - (real)TREF; const real *th = ROW(F[TH], k, j);
        IVDEP for (int i = -3; i < nx + 3; i++) t[i] = th[i] + c;
    }
    advect(F[LOW], AT_C, F[RT]);
    const real rx = 1 / dx, ry = 1 / dy, rz = 1 / dz, h = 0.5;
    for (int k = 0; k < nz; k++) FORJ {
        const real *pp = ROW(F[PP], k, j), *cq = ROW(F[CQ], k, j), *U = ROW(F[FLU], k, j), *V = ROW(F[FLV], k, j), *W = ROW(F[FLW], k, j);
        real *restrict ru = ROW(F[RU], k, j), *restrict rr = ROW(F[RR], k, j), *restrict rt = ROW(F[RT], k, j);
        const real *fu = ROW(F[FU], k, j), *ft = ROW(F[FT], k, j);
        IVDEP FORI {
            ru[i] += fu[i] - h * (cq[i] + cq[i - 1]) * (pp[i] - pp[i - 1]) * rx;
            rr[i] = -((U[i + 1] - U[i]) * rx + (W[i + SZ] - W[i]) * rz);
        }
        if (ny > 1) {
            real *restrict rv = ROW(F[RV], k, j); const real *fv = ROW(F[FV], k, j);
            IVDEP FORI { rv[i] += fv[i] - h * (cq[i] + cq[i - SY]) * (pp[i] - pp[i - SY]) * ry; rr[i] -= (V[i + SY] - V[i]) * ry; }
        }
        const real fc = frow ? frow[j] : fcor, fv_ = frow ? (real)0.5 * (frow[j] + frow[j ? j - 1 : 0]) : fcor;
        if ((fcor != 0 || frow) && ny > 1) {                                      /* the base wind is taken to be in geostrophic balance */
            const real *r = ROW(F[RHO], k, j); real *restrict rv = ROW(F[RV], k, j); const real q4 = 0.25;
            IVDEP FORI {
                ru[i] += fc * (q4 * (V[i] + V[i - 1] + V[i + SY] + V[i - 1 + SY]) - Vb[k] * h * (r[i] + r[i - 1]));
                rv[i] -= fv_ * (q4 * (U[i] + U[i + 1] + U[i - SY] + U[i + 1 - SY]) - Ub[k] * h * (r[i] + r[i - SY]));
            }
        }
        IVDEP FORI rt[i] += ft[i] + (real)TREF * rr[i];
        if (k) {
            real *restrict rw = ROW(F[RW], k, j);
            const real *fw = ROW(F[FW], k, j), *rp = ROW(F[RP], k, j);
            const real qb1 = water ? Qb[k] : 0, qb0 = water ? Qb[k - 1] : 0;
            IVDEP FORI {
                /* qt from cq = 1/(1+qt) would lose digits; rebuild it from the species */
                real q1 = 0, q0 = 0;
                if (water) {
                    const long o = pp + i - F[PP];
                    q1 = F[PQ][o] + F[PQ + 1][o] + F[PQ + 2][o]; q0 = F[PQ][o - SZ] + F[PQ + 1][o - SZ] + F[PQ + 2][o - SZ];
                    if (nload == 6) { q1 += F[PQ + 3][o] + F[PQ + 4][o] + F[PQ + 5][o]; q0 += F[PQ + 3][o - SZ] + F[PQ + 4][o - SZ] + F[PQ + 5][o - SZ]; }
                }
                real m1 = rp[i] * (1 + q1) + Rb[k] * (q1 - qb1), m0 = rp[i - SZ] * (1 + q0) + Rb[k - 1] * (q0 - qb0);
                rw[i] += fw[i] - h * (cq[i] + cq[i - SZ]) * ((pp[i] - pp[i - SZ]) * rz + (real)G * h * (m1 + m0));
            }
        }
    }
}

/* ------------------------------------------------------------------ acoustic sub-steps; leaves mean mass fluxes in SU,SV,SW */
static void acoustic(real dts, int n)
{
    const real up = 0.55, dn = 0.45, h = 0.5, rx = 1 / dx, ry = 1 / dy, rz = 1 / dz, k2 = (dts * up) * (dts * up), gd = 0.1;
    const int w = nx + 8;
    for (int k = 0; k <= nz; k++) FORJ {
        const long o = ROW((real *)0, k, j) - (real *)0;
#define P(f) (F[f] + o)
        real *restrict Up = P(UP), *restrict Vp = P(VP), *restrict Wp = P(WP), *restrict r2 = P(R2), *restrict t2 = P(T2), *restrict c2 = P(C2),
             *restrict pa = P(PA), *restrict po = P(PO), *restrict su = P(SU), *restrict sv = P(SV), *restrict sw = P(SW);
        const real *U = P(FLU), *V = P(FLV), *W = P(FLW), *rp = P(RP), *tp = P(TP), *U0 = P(OLD + FLU), *V0 = P(OLD + FLV), *W0 = P(OLD + FLW),
                   *r0 = P(OLD + RP), *t0 = P(OLD + TP), *pp = P(PP);
        IVDEP FORI { Wp[i] = W0[i] - W[i]; sw[i] = 0; }
        if (k < nz) IVDEP FORI {
            Up[i] = U0[i] - U[i]; Vp[i] = V0[i] - V[i]; r2[i] = r0[i] - rp[i]; t2[i] = t0[i] - tp[i]; su[i] = 0; sv[i] = 0;
            c2[i] = (real)GAMMA * (Pb[k] + pp[i]) / (THb[k] + tp[i]);
            pa[i] = c2[i] * t2[i]; po[i] = pa[i];
        }
    }
    fill(F[PA], nz); fill(F[PO], nz);
#define THZ(k, i) (h * (Tb[k] + th[(i) + (long)(k) * SZ] + Tb[(k) - 1] + th[(i) + ((long)(k) - 1) * SZ]))
    FORJ {                                                              /* factorise once */
        const real *th = ROW(F[TH], 0, j), *cq = ROW(F[CQ], 0, j), *c2 = ROW(F[C2], 0, j);
        real *ta = ROW(F[TA], 0, j), *ti = ROW(F[TI], 0, j), *tc = ROW(F[TC], 0, j);
        for (int k = 1; k < nz; k++) {
            const long o = (long)k * SZ;
            IVDEP FORI {
                real cqz = h * (cq[i + o] + cq[i + o - SZ]), cl = c2[i + o - SZ], cu = c2[i + o];
                real tl = k > 1 ? THZ(k - 1, i) : 0, tu = k < nz - 1 ? THZ(k + 1, i) : 0;
                real a = -k2 * (cqz * cl * tl * rz * rz - (real)G * h * rz), c = -k2 * (cqz * cu * tu * rz * rz + (real)G * h * rz);
                real d = 1 + k2 * cqz * THZ(k, i) * rz * rz * (cu + cl);
                real inv = 1 / (k > 1 ? d - a * tc[i + o - SZ] : d);
                ta[i + o] = a; ti[i + o] = inv; tc[i + o] = c * inv;
            }
        }
    }
    for (int s = 0; s < n; s++) {
        for (int k = 0; k < nz; k++) {
            FORJ {
                const long o = ROW((real *)0, k, j) - (real *)0;
                const real *pa = P(PA), *po = P(PO), *cq = P(CQ), *ru = P(RU);
                real *restrict Up = P(UP), *restrict su = P(SU);
#define PD(i) (pa[i] + gd * (pa[i] - po[i]))
                IVDEP FORI { Up[i] += dts * (ru[i] - h * (cq[i] + cq[i - 1]) * (PD(i) - PD(i - 1)) * rx); su[i] += Up[i]; }
                Up[nx] = Up[0];
                if (ny > 1) {
                    real *restrict Vp = P(VP), *restrict sv = P(SV); const real *rv = P(RV);
                    IVDEP FORI { Vp[i] += dts * (rv[i] - h * (cq[i] + cq[i - SY]) * (PD(i) - PD(i - SY)) * ry); sv[i] += Vp[i]; }
                }
            }
            if (ny > 1) memcpy(ROW(F[VP], k, ny), ROW(F[VP], k, 0), nx * sizeof(real));
        }
        FORJ {
            const long o = ROW((real *)0, 0, j) - (real *)0;
            const real *th = P(TH), *cq = P(CQ), *c2 = P(C2), *Up = P(UP), *Vp = P(VP), *rr = P(RR), *rt = P(RT), *rw = P(RW), *ta = P(TA), *ti = P(TI), *tc = P(TC);
            real *restrict Wp = P(WP), *restrict r2 = P(R2), *restrict t2 = P(T2), *restrict pa = P(PA), *restrict po = P(PO), *restrict sw = P(SW);
            real *rh = buf, *tt = buf + (nz + 1) * w, *y = buf + 2 * (nz + 1) * w;    /* rho-hat, theta-hat, new W */
            for (int k = 0; k < nz; k++) {
                const long z = (long)k * SZ;
                real *restrict a = rh + k * w, *restrict b = tt + k * w;
                const int first = k == 0, last = k == nz - 1;
                IVDEP FORI {
                    const long c = z + i;
                    real tm = Tb[k] + th[c];
                    real txl = h * (tm + Tb[k] + th[c - 1]), txr = h * (tm + Tb[k] + th[c + 1]);
                    real D = (Up[c + 1] - Up[c]) * rx, E = (Up[c + 1] * txr - Up[c] * txl) * rx;
                    real hi = last ? 0 : Wp[c + SZ], lo = first ? 0 : Wp[c];
                    real thi = last ? 0 : THZ(k + 1, i), tlo = first ? 0 : THZ(k, i);
                    a[i] = r2[c] + dts * (rr[c] - D - dn * (hi - lo) * rz);
                    b[i] = t2[c] + dts * (rt[c] - E - dn * (hi * thi - lo * tlo) * rz);
                }
                if (ny > 1) IVDEP FORI {
                    const long c = z + i;
                    real tm = Tb[k] + th[c], tyl = h * (tm + Tb[k] + th[c - SY]), tyr = h * (tm + Tb[k] + th[c + SY]);
                    a[i] -= dts * (Vp[c + SY] - Vp[c]) * ry;
                    b[i] -= dts * (Vp[c + SY] * tyr - Vp[c] * tyl) * ry;
                }
            }
            memset(y, 0, nx * sizeof(real)); memset(y + nz * w, 0, nx * sizeof(real));
            for (int k = 1; k < nz; k++) {
                const long z = (long)k * SZ;
                const real *a1 = rh + k * w, *a0 = a1 - w, *b1 = tt + k * w, *b0 = b1 - w, *yp = y + (k - 1) * w;
                real *restrict yk = y + k * w;
                IVDEP FORI {
                    const long c = z + i;
                    real pm1 = c2[c] * (up * b1[i] + dn * t2[c]), pm0 = c2[c - SZ] * (up * b0[i] + dn * t2[c - SZ]);
                    real rm = h * (up * a1[i] + dn * r2[c] + up * a0[i] + dn * r2[c - SZ]);
                    real rhs = Wp[c] + dts * (rw[c] - h * (cq[c] + cq[c - SZ]) * (pm1 - pm0) * rz - (real)G * rm);
                    yk[i] = (rhs - (k > 1 ? ta[c] * yp[i] : 0)) * ti[c];
                }
            }
            for (int k = nz - 2; k >= 1; k--) {
                const real *yn = y + (k + 1) * w, *t = tc + (long)k * SZ; real *restrict yk = y + k * w;
                IVDEP FORI yk[i] -= t[i] * yn[i];
            }
            for (int k = 0; k < nz; k++) {
                const long z = (long)k * SZ;
                const real *a = rh + k * w, *b = tt + k * w, *lo = y + k * w, *hi = lo + w;
                const int first = k == 0, last = k == nz - 1;
                IVDEP FORI {
                    const long c = z + i;
                    real thi = last ? 0 : THZ(k + 1, i), tlo = first ? 0 : THZ(k, i);
                    r2[c] = a[i] - dts * up * (hi[i] - lo[i]) * rz;
                    t2[c] = b[i] - dts * up * (hi[i] * thi - lo[i] * tlo) * rz;
                    sw[c] += up * lo[i] + dn * Wp[c];
                    po[c] = pa[c]; pa[c] = c2[c] * t2[c];
                }
            }
            for (int k = 1; k < nz; k++) memcpy(Wp + (long)k * SZ, y + k * w, nx * sizeof(real));
        }
        if (s < n - 1) { fill(F[PA], nz); fill(F[PO], nz); }
    }
    const real in = (real)1 / n;
    for (int k = 0; k < nz; k++) FORJ {
        const long o = ROW((real *)0, k, j) - (real *)0;
        real *restrict U = P(FLU), *restrict V = P(FLV), *restrict W = P(FLW), *restrict su = P(SU), *restrict sv = P(SV), *restrict sw = P(SW),
             *restrict rp = P(RP), *restrict tp = P(TP);
        const real *Up = P(UP), *Vp = P(VP), *Wp = P(WP), *r2 = P(R2), *t2 = P(T2);
        IVDEP FORI {
            su[i] = U[i] + su[i] * in; sv[i] = V[i] + sv[i] * in; sw[i] = W[i] + sw[i] * in;
            U[i] += Up[i]; V[i] += Vp[i]; W[i] += Wp[i]; rp[i] += r2[i]; tp[i] += t2[i];
        }
    }
}

/* ------------------------------------------------------------------ water: transport, mixing and limiter for one species */
static void scalar(int n, real h, int limit)
{
    real *q = F[PQ + n], *q0 = F[PQ0 + n], *Q = F[Q0 + n], *Qo = F[OLD + Q0 + n], *MX = F[SU], *MY = F[SV], *MZ = F[SW];
    const real rx = 1 / dx, ry = 1 / dy, rz = 1 / dz, hf = 0.5, K = Kscal;
    for (int k = 0; k < nz; k++) FORJ {
        const long o = ROW((real *)0, k, j) - (real *)0;
        real *restrict ax = P(AX), *restrict ay = P(AY), *restrict az = P(AZ);
        const real *r0 = P(RHO0), *a = q0 + o, *mx = MX + o, *my = MY + o, *mz = MZ + o;
        flux5(ax, q + o, mx, 1, nx);
        IVDEP FORI ax[i] -= hf * K * (r0[i] + r0[i - 1]) * (a[i] - a[i - 1]) * rx;
        if (ny > 1) { flux5(ay, q + o, my, SY, nx); IVDEP FORI ay[i] -= hf * K * (r0[i] + r0[i - SY]) * (a[i] - a[i - SY]) * ry; }
        if (k) {
            const real db = n == 0 ? Qb[k] - Qb[k - 1] : 0;
            fluxz(az, q + o, mz, k, nz);
            IVDEP FORI az[i] -= hf * K * (r0[i] + r0[i - SZ]) * (a[i] - a[i - SZ] - db) * rz * zrat;
        } else memset(az, 0, nx * sizeof(real));
        if (limit) {                                                    /* keep only what goes beyond the upwind flux */
            IVDEP FORI ax[i] -= MAX(mx[i], 0) * a[i - 1] + MIN(mx[i], 0) * a[i];
            if (ny > 1) IVDEP FORI ay[i] -= MAX(my[i], 0) * a[i - SY] + MIN(my[i], 0) * a[i];
            if (k) IVDEP FORI az[i] -= MAX(mz[i], 0) * a[i - SZ] + MIN(mz[i], 0) * a[i];
        }
    }
    fill(F[AX], nz); fill(F[AY], nz);
    memset(ROW(F[AZ], nz, -HY) - 3, 0, SZ * sizeof(real));
    if (!limit) {
        for (int k = 0; k < nz; k++) FORJ {
            const long o = ROW((real *)0, k, j) - (real *)0;
            const real *ax = P(AX), *ay = P(AY), *az = P(AZ), *b = Qo + o; real *restrict c = Q + o;
            IVDEP FORI c[i] = b[i] - h * ((ax[i + 1] - ax[i]) * rx + (az[i + SZ] - az[i]) * rz);
            if (ny > 1) IVDEP FORI c[i] -= h * (ay[i + SY] - ay[i]) * ry;
        }
        fill(Q, nz);
        return;
    }
    fill(MX, nz); fill(MY, nz);
    for (int k = 0; k < nz; k++) FORJ {
        const long o = ROW((real *)0, k, j) - (real *)0;
        const real *ax = P(AX), *ay = P(AY), *az = P(AZ), *a = q0 + o, *mx = MX + o, *my = MY + o, *mz = MZ + o, *b = Qo + o;
        real *restrict low = P(LOW), *restrict r = P(LIM);
        const int first = k == 0, last = k == nz - 1;
#define UPW(m, l, r) (MAX(m, 0) * (l) + MIN(m, 0) * (r))
        IVDEP FORI {
            real d = (UPW(mx[i + 1], a[i], a[i + 1]) - UPW(mx[i], a[i - 1], a[i])) * rx;
            real e = (MAX(ax[i + 1], 0) - MIN(ax[i], 0)) * rx + (MAX(az[i + SZ], 0) - MIN(az[i], 0)) * rz;
            d += ((last ? 0 : UPW(mz[i + SZ], a[i], a[i + SZ])) - (first ? 0 : UPW(mz[i], a[i - SZ], a[i]))) * rz;
            low[i] = d; r[i] = e;
        }
        if (ny > 1) IVDEP FORI {
            low[i] += (UPW(my[i + SY], a[i], a[i + SY]) - UPW(my[i], a[i - SY], a[i])) * ry;
            r[i] += (MAX(ay[i + SY], 0) - MIN(ay[i], 0)) * ry;
        }
        IVDEP FORI { low[i] = b[i] - h * low[i]; real x = MAX(low[i], 0) / (h * r[i] + (real)1e-30); r[i] = MIN(x, 1); }
    }
    fill(F[LIM], nz);
    for (int k = 0; k < nz; k++) FORJ {
        const long o = ROW((real *)0, k, j) - (real *)0;
        const real *ax = P(AX), *ay = P(AY), *az = P(AZ), *r = P(LIM), *low = P(LOW); real *restrict c = Q + o;
#define LIMIT(f, l, r) ((f) * ((f) > 0 ? (l) : (r)))
        const int first = k == 0, last = k == nz - 1;
        IVDEP FORI {
            real d = (LIMIT(ax[i + 1], r[i], r[i + 1]) - LIMIT(ax[i], r[i - 1], r[i])) * rx;
            d += ((last ? 0 : LIMIT(az[i + SZ], r[i], r[i + SZ])) - (first ? 0 : LIMIT(az[i], r[i - SZ], r[i]))) * rz;
            c[i] = low[i] - h * d;
        }
        if (ny > 1) IVDEP FORI c[i] -= h * (LIMIT(ay[i + SY], r[i], r[i + SY]) - LIMIT(ay[i], r[i - SY], r[i])) * ry;
    }
    fill(Q, nz);
}

/* ------------------------------------------------------------------ mixing with constant K, tau_ij = rho K d_j u_i, about the base wind */
static void mix_constant(void)
{
    const real rx = 1 / dx, ry = 1 / dy, rz = 1 / dz, zz = zrat * rz * rz, K = Kmom, Ks = Kscal, h = 0.5, qr = 0.25;
    const int y3 = ny > 1;
    for (int k = 0; k <= nz - 1; k++) FORJ {
        const long o = ROW((real *)0, k, j) - (real *)0;
        const real *r = P(RHO), *u = P(PU), *v = P(PV), *w = P(PW), *th = P(TH);
        real *restrict fu = P(FU), *restrict fv = P(FV), *restrict fw = P(FW), *restrict ft = P(FT);
        const int lo = k > 0, hi = k < nz - 1;
        const real du1 = hi ? Ub[k + 1] - Ub[k] : 0, du0 = lo ? Ub[k] - Ub[k - 1] : 0, dv1 = hi ? Vb[k + 1] - Vb[k] : 0, dv0 = lo ? Vb[k] - Vb[k - 1] : 0;
        IVDEP FORI {
            /* x */
            real a = r[i] * (u[i + 1] - u[i]) - r[i - 1] * (u[i] - u[i - 1]);
            real t = h * ((r[i + 1] + r[i]) * (th[i + 1] - th[i]) - (r[i] + r[i - 1]) * (th[i] - th[i - 1])) * rx * rx;
            /* z: u at the xz edges, theta at z faces */
            real z1 = hi ? qr * (r[i] + r[i - 1] + r[i + SZ] + r[i - 1 + SZ]) * (u[i + SZ] - u[i] - du1) : 0;
            real z0 = lo ? qr * (r[i] + r[i - 1] + r[i - SZ] + r[i - 1 - SZ]) * (u[i] - u[i - SZ] - du0) : 0;
            real h1 = hi ? h * (r[i] + r[i + SZ]) * (th[i + SZ] - th[i]) : 0, h0 = lo ? h * (r[i] + r[i - SZ]) * (th[i] - th[i - SZ]) : 0;
            fu[i] = K * (a * rx * rx + (z1 - z0) * zz);
            ft[i] = Ks * (t + (h1 - h0) * zz);
        }
        if (y3) IVDEP FORI {
            real a = qr * ((r[i] + r[i - 1] + r[i + SY] + r[i - 1 + SY]) * (u[i + SY] - u[i]) - (r[i] + r[i - 1] + r[i - SY] + r[i - 1 - SY]) * (u[i] - u[i - SY]));
            real t = h * ((r[i + SY] + r[i]) * (th[i + SY] - th[i]) - (r[i] + r[i - SY]) * (th[i] - th[i - SY]));
            fu[i] += K * a * ry * ry; ft[i] += Ks * t * ry * ry;
            real b = qr * ((r[i] + r[i - SY] + r[i + 1] + r[i + 1 - SY]) * (v[i + 1] - v[i]) - (r[i] + r[i - SY] + r[i - 1] + r[i - 1 - SY]) * (v[i] - v[i - 1]));
            real c = r[i] * (v[i + SY] - v[i]) - r[i - SY] * (v[i] - v[i - SY]);
            real z1 = hi ? qr * (r[i] + r[i - SY] + r[i + SZ] + r[i - SY + SZ]) * (v[i + SZ] - v[i] - dv1) : 0;
            real z0 = lo ? qr * (r[i] + r[i - SY] + r[i - SZ] + r[i - SY - SZ]) * (v[i] - v[i - SZ] - dv0) : 0;
            fv[i] = K * (b * rx * rx + c * ry * ry + (z1 - z0) * zz);
        }
        if (lo) {
            IVDEP FORI {
                real a = qr * ((r[i] + r[i + 1] + r[i - SZ] + r[i + 1 - SZ]) * (w[i + 1] - w[i]) - (r[i] + r[i - 1] + r[i - SZ] + r[i - 1 - SZ]) * (w[i] - w[i - 1]));
                real c = r[i] * (w[i + SZ] - w[i]) - r[i - SZ] * (w[i] - w[i - SZ]);
                fw[i] = K * (a * rx * rx + c * zz);
            }
            if (y3) IVDEP FORI fw[i] += K * qr * ((r[i] + r[i + SY] + r[i - SZ] + r[i + SY - SZ]) * (w[i + SY] - w[i])
                                                  - (r[i] + r[i - SY] + r[i - SZ] + r[i - SY - SZ]) * (w[i] - w[i - SY])) * ry * ry;
        }
    }
}

/* ------------------------------------------------------------------ learned closure, x-z slices only */
API real *nw_weights(void) { return net; }     /* 10x32+32, 32x32+32, 32x4+4 as [weight rows, bias] per layer */

static real silu(real x) { return x / (1 + (real)exp(-x)); }
static real sigm(real x) { return 1 / (1 + (real)exp(-x)); }

static void mix_neural(void)
{
    const real rx = 1 / dx, rz = 1 / dz, h = 0.5, b = (real)(G / TREF), D2 = dx * dz, D = (real)sqrt(dx * dz), top = nz * dz;
    real *S2 = ROW(F[X0], 0, 0), *W2 = ROW(F[UP], 0, 0), *N2 = ROW(F[WP], 0, 0), *M2 = ROW(F[SU], 0, 0), *T = ROW(F[SV], 0, 0);
    const real *u = ROW(F[PU], 0, 0), *w = ROW(F[PW], 0, 0), *th = ROW(F[TH], 0, 0), *r = ROW(F[RHO], 0, 0);
#define UC(c) (h * (u[c] + u[(c) + 1]))
#define WC(c) (h * (w[c] + w[(c) + SZ]))
#define DZC(f, c, k) (((k) == 0 ? f((c) + SZ) - f(c) : (k) == nz - 1 ? f(c) - f((c) - SZ) : h * (f((c) + SZ) - f((c) - SZ))) * rz)
#define THP(c) (th[c])
    for (int k = 0; k < nz; k++) FORI {
        const long c = (long)k * SZ + i;
        real g00 = (u[c + 1] - u[c]) * rx, g22 = (w[c + SZ] - w[c]) * rz, g02 = DZC(UC, c, k), g20 = (WC(c + 1) - WC(c - 1)) * h * rx;
        real tz = DZC(THP, c, k), bz = k == 0 ? Tb[1] - Tb[0] : k == nz - 1 ? Tb[k] - Tb[k - 1] : h * (Tb[k + 1] - Tb[k - 1]), tx = (th[c + 1] - th[c - 1]) * h * rx;
        S2[c] = 2 * (g00 * g00 + g22 * g22) + (g02 + g20) * (g02 + g20); W2[c] = (g02 - g20) * (g02 - g20);
        N2[c] = b * (tz + bz * rz); M2[c] = b * (real)sqrt(tx * tx + (real)1e-20);
        T[c] = S2[c] + W2[c] + (real)fabs(N2[c]) + M2[c] + (real)1e-8;
    }
    real *const all[3] = { F[X0], F[UP], F[SV] };
    for (int f = 0; f < 3; f++) fill(all[f], nz);
    for (int k = 0; k < nz; k++) FORI {
        const long c = (long)k * SZ + i, dnk = k ? -SZ : 0, upk = k < nz - 1 ? SZ : 0;
#define XM(f, c) ((real)0.25 * (f[(c) - 1] + 2 * f[c] + f[(c) + 1]))
#define BOX(f) ((real)0.25 * (XM(f, c + dnk) + 2 * XM(f, c) + XM(f, c + upk)))
        real sb = BOX(S2), wb = BOX(W2), tb = BOX(T), e = (real)1e-8, z = (k + h) * dz;
        real x[10] = { S2[c] / T[c], W2[c] / T[c], N2[c] / T[c], M2[c] / T[c], (real)0.25 * (real)log(T[c] / (real)1e-4), (S2[c] - sb) / (S2[c] + sb + e),
                       (W2[c] - wb) / (W2[c] + wb + e), (T[c] - tb) / (T[c] + tb), (real)exp(-z / D), (real)exp(-(top - z) / D) };
        real y1[32], y2[32], y3[4]; const real *p = net;
        for (int m = 0; m < 32; m++) { real s = p[320 + m]; for (int l = 0; l < 10; l++) s += p[m * 10 + l] * x[l]; y1[m] = silu(s); } p += 352;
        for (int m = 0; m < 32; m++) { real s = p[1024 + m]; for (int l = 0; l < 32; l++) s += p[m * 32 + l] * y1[l]; y2[m] = silu(s); } p += 1056;
        for (int m = 0; m < 4; m++) { real s = p[128 + m]; for (int l = 0; l < 32; l++) s += p[m * 32 + l] * y2[l]; y3[m] = sigm(s); }
        real rate = (real)sqrt(S2[c] + (real)1e-12);
        ROW(F[KM], k, 0)[i] = r[c] * ((real)0.1 * y3[0] * D2 * rate + Kmom);
        ROW(F[KH], k, 0)[i] = r[c] * ((real)0.3 * y3[1] * D2 * rate + Kmom);
        ROW(F[CM], k, 0)[i] = r[c] * ((real)-0.25 + (real)0.75 * y3[2]);
        ROW(F[CH], k, 0)[i] = r[c] * ((real)-0.25 + (real)0.75 * y3[3]);
    }
    fill(F[KM], nz); fill(F[KH], nz);
    const real *km = ROW(F[KM], 0, 0), *kh = ROW(F[KH], 0, 0), *cm = ROW(F[CM], 0, 0), *ch = ROW(F[CH], 0, 0);
    real *t11 = ROW(F[SU], 0, 0), *t33 = ROW(F[SV], 0, 0), *t13 = ROW(F[SW], 0, 0), *hx = ROW(F[AX], 0, 0), *hz = ROW(F[AZ], 0, 0);
    const real x2 = dx * dx, z2 = dz * dz;
    for (int k = 0; k < nz; k++) FORI {                                 /* centred stresses and tensor heat fluxes */
        const long c = (long)k * SZ + i;
        real g00 = (u[c + 1] - u[c]) * rx, g22 = (w[c + SZ] - w[c]) * rz, g02 = DZC(UC, c, k), g20 = (WC(c + 1) - WC(c - 1)) * h * rx;
        real tz = DZC(THP, c, k), tx = (th[c + 1] - th[c - 1]) * h * rx, div = (real)(2.0 / 3) * (g00 + g22);
        t11[c] = km[c] * (2 * g00 - div) - cm[c] * (x2 * g00 * g00 + z2 * g02 * g02);
        t33[c] = km[c] * (2 * g22 - div) - cm[c] * (x2 * g20 * g20 + z2 * g22 * g22);
        t13[c] = -cm[c] * (x2 * g00 * g20 + z2 * g02 * g22);
        hx[c] = -ch[c] * (x2 * g00 * tx + z2 * g02 * tz);
        hz[c] = -ch[c] * (x2 * g20 * tx + z2 * g22 * tz);
    }
    real *const some[4] = { F[SU], F[SW], F[AX], F[AZ] };
    for (int f = 0; f < 4; f++) fill(some[f], nz);
#define EDGE(k, i) ((k) <= 0 || (k) >= nz ? 0 : edge((long)(k) * SZ + (i)))
#define edge(c) (h * h * (km[c] + km[(c) - 1] + km[(c) - SZ] + km[(c) - 1 - SZ]) * ((u[c] - u[(c) - SZ]) * rz + (w[c] - w[(c) - 1]) * rx) \
                 + h * h * (t13[c] + t13[(c) - 1] + t13[(c) - SZ] + t13[(c) - 1 - SZ]))
#define HXF(c) (h * (kh[c] + kh[(c) - 1]) * (th[c] - th[(c) - 1]) * rx + h * (hx[c] + hx[(c) - 1]))
#define HZF(k, i) ((k) <= 0 || (k) >= nz ? 0 : hzf((long)(k) * SZ + (i)))
#define hzf(c) (h * (kh[c] + kh[(c) - SZ]) * (th[c] - th[(c) - SZ]) * rz + h * (hz[c] + hz[(c) - SZ]))
    for (int k = 0; k < nz; k++) FORI {
        const long c = (long)k * SZ + i;
        ROW(F[FU], k, 0)[i] = (t11[c] - t11[c - 1]) * rx + (EDGE(k + 1, i) - EDGE(k, i)) * rz;
        ROW(F[FT], k, 0)[i] = (HXF(c + 1) - HXF(c)) * rx + (HZF(k + 1, i) - HZF(k, i)) * rz;
        if (k) ROW(F[FW], k, 0)[i] = (EDGE(k, i + 1) - EDGE(k, i)) * rx + (t33[c] - t33[c - SZ]) * rz;
    }
}

/* ------------------------------------------------------------------ Kessler warm rain */
static inline real fall(real rq, real rho, real sfc) { return (real)36.34 * (real)pow((real)1e-3 * rq + (real)1e-20, (real)0.1346) * (real)sqrt(sfc / rho); }

static void kessler(void)
{
    const real rz = 1 / dz;
    real vmax = 0;
    for (int k = 0; k < nz; k++) FORJ {
        const real *q = ROW(F[Q2], k, j), *rp = ROW(F[RP], k, j), *r0 = ROW(F[RP], 0, j);
        FORI if (q[i] > (real)1e-12) { real v = fall(q[i], Rb[k] + rp[i], Rb[0] + r0[i]); if (v > vmax) vmax = v; }
    }
    int n = (int)(vmax * dt * rz / (real)0.8) + 1;
    const real hs = dt / n, c4 = (real)(4093.0 * LV / CP), lc = (real)(LV / CP);
    FORJ FORI {
        const long o = ROW((real *)0, 0, j) + i - (real *)0;
        real *Q = F[Q2] + o; const real *rp = F[RP] + o; const real sfc = Rb[0] + rp[0];
        int wet = 0;
        for (int k = 0; k < nz; k++) { if (Q[(long)k * SZ] < 0) Q[(long)k * SZ] = 0; if (Q[(long)k * SZ] > (real)1e-12) wet = k + 1; }
        for (int s = 0; s < n && wet; s++) {
            real below = 0;
            for (int k = 0; k <= wet - 1; k++) {                       /* flux leaves through each cell's floor */
                const long z = (long)k * SZ;
                real f = k ? below : Q[0] * fall(Q[0], sfc, sfc);
                real fu = k + 1 < nz ? Q[z + SZ] * fall(Q[z + SZ], Rb[k + 1] + rp[z + SZ], sfc) : 0;
                if (!k) rain[j * nx + i] += hs * f;
                Q[z] += hs * (fu - f) * rz;
                below = fu;
            }
        }
    }
    for (int k = 0; k < nz; k++) {
        const real pib = (real)pow(pb[k] / P0, KAPPA);
        FORJ {
            const real *rp = ROW(F[RP], k, j);
            real *tp = ROW(F[TP], k, j), *a = ROW(F[Q0], k, j), *b = ROW(F[Q1], k, j), *c = ROW(F[Q2], k, j);
            FORI {
                real rho = Rb[k] + rp[i], ir = 1 / rho, x = tp[i] / THb[k], p = Pb[k] * (1 + powm1(cg, x)), pi = pib * (1 + powm1(ck, x));
                real qv = a[i] * ir, qc = b[i] * ir, qr = c[i] * ir, th = (THb[k] + tp[i]) * ir / (1 + (real)RV_RD * qv);
                real c0 = MAX(qc, 0), rn = MAX(qr, 0), moved = 0;
                if (c0 > 0) {
                    real up = MAX((real)1e-3 * (c0 - (real)1e-3), 0);
                    moved = c0 - (c0 - dt * up) / (1 + dt * (real)2.2 * (rn > 0 ? (real)pow(rn, (real)0.875) : 0));
                    moved = MIN(MAX(moved, 0), c0);
                }
                qc -= moved; qr += moved;
                real T = th * pi, qvs = 380 / p * (real)exp((real)17.27 * (T - 273) / (T - 36));
                real adj = (qv - qvs) / (1 + qvs * c4 / ((T - 36) * (T - 36))), cl = MAX(qc, 0), cond = MAX(adj, -cl), evap = 0;
                rn = MAX(qr, 0);
                if (rn > 0 && qvs > qv) {
                    real m = (real)1e-3 * rho, rq = m * rn;
                    real rate = ((real)1.6 + (real)124.9 * (real)pow(rq, (real)0.2046)) * (real)pow(rq, (real)0.525) / ((real)2.55e6 / ((real)1e-2 * p * qvs) + (real)5.4e5) * (qvs - qv) / (m * qvs);
                    evap = MIN(MIN(dt * rate, MAX(-adj - cl, 0)), rn);
                }
                th += lc / pi * (cond - evap);
                qv += evap - cond; qc += cond; qr -= evap;
                tp[i] = rho * th * (1 + (real)RV_RD * qv) - THb[k];
                a[i] = qv * rho; b[i] = qc * rho; c[i] = qr * rho;
            }
        }
    }
    fill(F[TP], nz); fill(F[Q0], nz); fill(F[Q1], nz); fill(F[Q2], nz);
}

#include "physics.c"

/* ------------------------------------------------------------------ public interface */
API void nw_step(int count)
{
    for (; count > 0; count--, step_no++) {
        for (int f = 0; f < Q0 + nq; f++) memcpy(F[OLD + f], F[f], (size_t)N * sizeof(real));
        const real hs[3] = { dt / 3, dt / 2, dt }; const int ms[3] = { 1, nac / 2, nac };
        for (int s = 0; s < 3; s++) {
            primitives();
            if (s == 0) {
                if (water) { for (int n = 0; n < nq; n++) memcpy(F[PQ0 + n], F[PQ + n], (size_t)N * sizeof(real)); memcpy(F[RHO0], F[RHO], (size_t)N * sizeof(real)); }
                if (step_no % interval == 0) { if (neural) mix_neural(); else mix_constant(); }
            }
            slow_tendencies();
            acoustic(hs[s] / ms[s], ms[s]);
            if (water) for (int n = 0; n < nq; n++) scalar(n, hs[s], s == 2 && !(iE && n >= iE && n < iE + 5));   /* charge has a sign: no limiter */
            for (int f = 0; f <= TP; f++) fill(F[f], nz + (f == FLW));
        }
        if (general) physics(); else if (water) kessler();
    }
}

API real *nw_field(int f) { return F[f]; }
API real *nw_rain(void) { return rain; }
API int nw_layout(int what) { return what == 0 ? SY : what == 1 ? SZ : what == 2 ? HY : NSTATE; }
API double nw_base(int what, int k) { return what == 0 ? pb[k] : what == 1 ? rb[k] : what == 2 ? thb[k] : what == 3 ? qvb[k] : what == 4 ? ub[k] : vb[k]; }

/* w max, w min, Courant number, dry mass departure, water + rain, smallest q, max |x| in the series, finite flag, max rain, min theta' */
API double *nw_diagnose(void)
{
    double wmax = 0, wmin = 0, cr = 0, m = 0, q = 0, qmin = 0, xm = 0, rmax = 0, thm = 0; int ok = 1;
    const double vol = (double)dx * dy * dz;
    primitives();
    for (int k = 0; k < nz; k++) FORJ FORI {
        const long c = ROW((real *)0, k, j) + i - (real *)0;
        double w0 = F[PW][c], w1 = F[PW][c + SZ], C = fabs(F[PU][c]) / dx + fabs(w1) / dz + (ny > 1 ? fabs(F[PV][c]) / dy : 0);
        if (!(w0 - w0 == 0) || !(F[TP][c] - F[TP][c] == 0) || !(F[RP][c] - F[RP][c] == 0) || !(C - C == 0)) ok = 0;
        wmax = fmax(wmax, w0); wmin = fmin(wmin, w0); cr = fmax(cr, C); m += F[RP][c]; xm = fmax(xm, fabs(F[TP][c] / THb[k])); thm = fmin(thm, F[TH][c]);
        if (water) for (int n = 0; n < nload; n++) { q += F[Q0 + n][c]; qmin = fmin(qmin, F[PQ + n][c]); }
    }
    double rs = 0, base = 0;
    for (long c = 0; c < (long)nx * ny; c++) { rs += rain[c]; rmax = fmax(rmax, rain[c]); }
    for (int k = 0; k < nz; k++) base += rb[k] * nx * ny;
    double o[10] = { wmax, wmin, cr * dt, m / base, q * vol + rs * dx * dy, qmin, xm, ok, rmax, thm };
    memcpy(out_, o, sizeof o);
    return out_;
}
API void *nw_alloc(int bytes) { return malloc(bytes); }
