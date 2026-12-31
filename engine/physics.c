/* Physics for set-ups of kind 2: a place on Earth with its own sounding, or a hurricane. Included by core.c.
 *
 * Every transfer between two kinds of water goes through move(), which carries mass, latent heat and electric charge together, so
 * water, cp T + Lv qv - Lf q_ice and charge are conserved to round-off whatever the rates are. tests/test_web_physics.py checks it.
 *
 * Sources: surface, boundary layer, vortex  Reed & Jablonowski (2011, 2012) as in DCMIP2016 (Willson et al. 2024)
 *          cooling                          Rotunno & Emanuel (1987)
 *          ocean mixed layer                Pollard et al. (1973), Price (1981), without upwelling
 *          ice                              Lin et al. (1983), Rutledge & Hobbs (1984), Tao et al. (1989) saturation adjustment
 *          charging                         Gardiner et al. (1985), Ziegler et al. (1991)
 *          discharge                        cylinder scheme in the manner of Fierro et al. (2013)
 *          chemistry                        NO-NO2-O3 photochemistry with an OH sink; lightning NO as in Schumann & Huntrieser (2007) */
#define LF 3.34e5
#define LS (LV + LF)
#define T0C 273.16
#define KARMAN 0.4
#define SB 5.67e-8

enum { P_PS, P_F, P_ZRAT, P_GU, P_GV, P_RIM, P_ICE, P_ELEC, P_CHEM, P_SFC, P_TS, P_OCEAN, P_OML, P_OLAPSE, P_Z0, P_WET, P_SUN, P_LAT, P_DAY, P_HOUR,
       P_COOL, P_PBLH, P_BUB, P_BUBR, P_DP, P_RP, P_ZP, P_SMOKE, P_NOX, P_SRC, P_O3, P_BREAK, P_LOG10, P_ALB, P_NOISE, P_SPARE, NPAR = 48 };
enum { M_RAIN, M_TS, M_FLASH, M_PS, M_SUN, M_OML, M_QGND, M_PBLH, M_DEP, M_ICEFALL, M_HU, M_HV, M_WST, M_OQ, NMAP };
enum { H_COND, H_EVAP, H_FREEZE, H_MELT, H_DEPOS, H_SUBL, H_SENS, H_LAT, H_RAD, H_FLASH, H_LNOX, NHEAT };
static double par[NPAR];
static real *map_[NMAP];
static double heat[NHEAT];                                             /* J since the start, except H_FLASH (count) and H_LNOX (mol) */
static real *phi, *four;                                               /* potential, and work space for its Fourier transform */
static double emax, ebreak_ratio;
static double flash_list[256][5]; static int nflash;
static real gs, gg, gsv, ggv, gs3, gg3;
/* a start and moving edges from data: 3-D targets at two times, [time][rho', rho u, rho v, (rho th)', rho qv], and 2-D land, sea and ground */
static real *tgt[2][5], *load_[6], *landmap; static double t_a, t_b; static int has_b;
enum { L_TH, L_QV, L_U, L_V, L_PS, L_TS };                              /* nw_load: 3-D theta (K), vapour (kg/kg), winds at cell centres; 2-D pressure at z = 0, surface temperature */
API real *nw_load(int what)                                             /* room for one array, k-j-i or j-i, to be filled by the caller before nw_target or nw_init */
{
    if (what < 0 || what > 5 || !load_[what]) return 0;
    return load_[what];
}
API int nw_room(int nx_, int ny_, int nz_)
{
    for (int m = 0; m < 6; m++) { free(load_[m]); load_[m] = nz_ ? calloc((size_t)nx_ * ny_ * (m < 4 ? nz_ : 1), sizeof(real)) : 0; if (nz_ && !load_[m]) return 1; }
    for (int a = 0; a < 2; a++) for (int m = 0; m < 5; m++) { free(tgt[a][m]); tgt[a][m] = 0; }
    free(landmap); landmap = nz_ ? calloc((size_t)nx_ * ny_, sizeof(real)) : 0; free(frow); frow = nz_ ? calloc(ny_, sizeof(real)) : 0; has_b = 0;
    return nz_ && (!landmap || !frow);
}
API real *nw_land(void) { return landmap; }
API real *nw_frow(void) { return frow; }
API void nw_param(int i, double v) { if (i >= 0 && i < NPAR) par[i] = v; }
API void nw_input(int what, int k, double v) { if (what >= 0 && what < 8 && k >= 0 && k < 512) in_[what][k] = v; }
API double nw_heat(int i) { return heat[i]; }
API double nw_emax(void) { return emax; }
API double nw_flash(int n, int what) { return flash_list[n & 255][what]; }

static int on(int p) { return par[p] != 0; }

static void general_sizes(void)
{
    zrat = par[P_ZRAT] > 0 ? par[P_ZRAT] : 1; fcor = par[P_F]; Ps = par[P_PS];
    nload = on(P_ICE) ? 6 : 3; nq = nload; iE = iC = 0;
    if (on(P_ELEC) && on(P_ICE)) { iE = nq; nq += 5; }
    if (on(P_CHEM)) { iC = nq; nq += 5; }
}

static double noise(int i, int j) { double s = sin(i * 12.9898 + j * 78.233) * 43758.5453; return 2 * (s - floor(s)) - 1; }

/* turn loaded air into the model's variables at one time: each column is brought into the model's own hydrostatic balance, so the start makes no sound waves */
API int nw_target(int which, double time)
{
    const long A = (long)nx * ny; which = which != 0;
    for (int m = 0; m < 5; m++) if (!tgt[which][m] && !(tgt[which][m] = calloc((size_t)A * nz, sizeof(real)))) return 1;
    for (long a = 0; a < A; a++) {
        double below = load_[L_PS][a], mb = 0;
        for (int k = 0; k < nz; k++) {
            const long c = A * k + a; const double qv = load_[L_QV][c], th = load_[L_TH][c], tm = th * (1 + RV_RD * qv); double p = below, rho = 0, d = k ? dz : 0.5 * dz;
            for (int it = 0; it < 30; it++) { rho = P0 / (RD * tm) * pow(p / P0, 1 / GAMMA); const double m = rho * (1 + qv), q = below - G * d * (k ? 0.5 * (m + mb) : m); if (fabs(q - p) < 1e-7) { p = q; break; } p = q; }
            rho = P0 / (RD * tm) * pow(p / P0, 1 / GAMMA); mb = rho * (1 + qv); below = p;
            tgt[which][0][c] = (real)(rho - rb[k]); tgt[which][3][c] = (real)(rho * tm - rb[k] * thb[k]); tgt[which][4][c] = (real)(rho * qv);
        }
    }
    for (int k = 0; k < nz; k++) FORJ FORI {
        const long c = A * k + (long)j * nx + i, w = i ? c - 1 : c, s = j ? c - nx : c;
        tgt[which][1][c] = (real)(0.5 * (load_[L_U][c] + load_[L_U][w]) * (rb[k] + 0.5 * (tgt[which][0][c] + tgt[which][0][w])));
        tgt[which][2][c] = (real)(0.5 * (load_[L_V][c] + load_[L_V][s]) * (rb[k] + 0.5 * (tgt[which][0][c] + tgt[which][0][s])));
    }
    if (which) { t_b = time; has_b = 1; } else t_a = time;
    return 0;
}
API void nw_advance(void) { for (int m = 0; m < 5; m++) { real *x = tgt[0][m]; tgt[0][m] = tgt[1][m]; tgt[1][m] = x; } t_a = t_b; has_b = 0; }   /* the later time becomes the earlier one */
API real *nw_tgt(int a, int m) { return tgt[a != 0][m]; }
static double blend(void) { const double t = step_no * (double)dt; return has_b && t_b > t_a ? fmin(fmax((t - t_a) / (t_b - t_a), 0), 1) : 0; }
API double nw_blend(void) { return blend(); }

static void surface_pressure(void) { primitives(); FORJ FORI map_[M_PS][(long)j * nx + i] = pb[0] + ROW(F[PP], 0, j)[i] + 0.5 * dz * G * ROW(F[RHO], 0, j)[i] * (1 + ROW(F[PQ], 0, j)[i]); }

static int start_from_data(void)
{
    if (nw_target(0, 0)) return 1;
    static const int to[5] = { RP, FLU, FLV, TP, Q0 };
    const long A = (long)nx * ny;
    for (int m = 0; m < 5; m++) for (int k = 0; k < nz; k++) FORJ memcpy(ROW(F[to[m]], k, j), tgt[0][m] + A * k + (long)j * nx, nx * sizeof(real));
    for (long a = 0; a < A; a++) { map_[M_TS][a] = load_[L_TS][a]; map_[M_OML][a] = par[P_OML]; }
    if (par[P_BUB] > 0) for (int k = 0; k < nz; k++) FORJ {               /* a warm bubble in the middle, at unchanged pressure */
        const double R = MAX(par[P_BUBR], 1.0), z = (k + 0.5) * dz, y = (j + 0.5 - 0.5 * ny) * dy; real *r = ROW(F[RP], k, j), *t = ROW(F[TP], k, j);
        FORI {
            const double x = (i + 0.5 - 0.5 * nx) * dx, d = sqrt((x * x + y * y) / (R * R) + (z - 1500) * (z - 1500) / 2.25e6); if (d >= 1) continue;
            const double h = cos(0.5 * M_PI * d), rho = rb[k] + r[i], full = rb[k] * thb[k] + t[i], q = ROW(F[Q0], k, j)[i] / rho, new = full / (full / rho + par[P_BUB] * h * h * (1 + RV_RD * q)), f = new / rho;
            r[i] = (real)(new - rb[k]); ROW(F[FLU], k, j)[i] *= f; ROW(F[FLV], k, j)[i] *= f; ROW(F[Q0], k, j)[i] *= f;
        }
    }
    if (iC) for (int k = 0; k < nz; k++) FORJ { const real *r = ROW(F[RP], k, j); real *o = ROW(F[Q0 + iC + 3], k, j); FORI o[i] = (real)(par[P_O3] * 1e-9 * (rb[k] + r[i]) / 0.02897); }
    for (int f = 0; f < Q0 + nq; f++) fill(F[f], nz + (f == FLW));
    surface_pressure();
    return 0;
}

static int general_init(double lx, double ly, double lz)
{
    for (int m = 0; m < NMAP; m++) { free(map_[m]); if (!(map_[m] = calloc((size_t)nx * ny, sizeof(real)))) return 1; }
    memset(heat, 0, sizeof heat); nflash = 0; emax = 0;
    free(phi); free(four); phi = four = 0;
    if (iE) {
        phi = calloc((size_t)nx * ny * nz, sizeof(real)); four = calloc((size_t)2 * nx * ny * nz, sizeof(real));
        if (!phi || !four) return 1;
    }
    gs = tgamma(4.41); gg = tgamma(4.8); gs3 = tgamma(3.41); gg3 = tgamma(3.8); gsv = tgamma(2.705); ggv = tgamma(2.9);
    if (load_[0]) return start_from_data();
    const double dp = par[P_DP], rp = par[P_RP], zp = par[P_ZP], gam = 0.007, tv0 = 302.15 * (1 + 0.608 * 0.021), zt = 15e3, ex = G / (RD * gam);
    for (int k = 0; k < nz; k++) FORJ {
        double z = (k + 0.5) * lz / nz, y = wrap((j + 0.5) * ly / ny - 0.5 * ly, ly);
        real *r = ROW(F[RP], k, j), *t = ROW(F[TP], k, j);
        FORI {
            double x = wrap((i + 0.5) * lx / nx - 0.5 * lx, lx);
            double R = par[P_BUBR] > 0 ? par[P_BUBR] : 10e3, d = fmin(sqrt((x * x + y * y) / (R * R) + (z - 1500) * (z - 1500) / 2.25e6), 1), h = cos(0.5 * M_PI * d);
            double dt_ = par[P_BUB] * h * h + (z < 1500 ? par[P_NOISE] * noise(i + 7 * k, j) : 0);
            double th = thb[k] + dt_ * (1 + RV_RD * qvb[k]), full = rb[k] * thb[k];
            if (dp > 0 && z < zt) {                                     /* Reed-Jablonowski vortex: pressure, then virtual temperature */
                double tz = tv0 - gam * z, c = pow(sqrt(x * x + y * y) / rp, 1.5) + z * z / (zp * zp);
                double pp = -dp * exp(-c) * pow(tz / tv0, ex);
                double tv = 1 / (1 + 2 * RD * tz * z / (G * zp * zp * (1 - Ps / dp * exp(c))));
                full = P0 / RD * pow((pb[k] + pp) / P0, 1 / GAMMA);
                th *= tv * pow((pb[k] + pp) / pb[k], -KAPPA);
            }
            r[i] = full / th - rb[k]; t[i] = full - rb[k] * thb[k];
        }
    }
    fill(F[RP], nz); fill(F[TP], nz);
    for (int k = 0; k < nz; k++) FORJ {
        double z = (k + 0.5) * lz / nz;
        const real *r = ROW(F[RP], k, j), *rs = ROW(F[RP], k, j - 1);
        real *U = ROW(F[FLU], k, j), *V = ROW(F[FLV], k, j), *q = ROW(F[Q0], k, j);
        FORI {
            double uv[2];
            for (int c = 0; c < 2; c++) {                               /* gradient wind at the u point, then at the v point */
                double x = wrap((i + (c ? 0.5 : 0.0)) * dx - 0.5 * lx, lx), y = wrap((j + (c ? 0.0 : 0.5)) * dy - 0.5 * ly, ly), rr = sqrt(x * x + y * y), vt = 0;
                if (dp > 0 && z < zt && rr > 1) {
                    double tz = tv0 - gam * z, cc = pow(rr / rp, 1.5) + z * z / (zp * zp), f = fcor, a = 0.5 * f * rr;
                    double den = 1 + 2 * RD * tz * z / (G * zp * zp) - Ps / dp * exp(cc);
                    vt = -a + sqrt(fmax(a * a - 1.5 * pow(rr / rp, 1.5) * tz * RD / den, 0));
                }
                uv[c] = c ? vt * x / fmax(rr, 1) : -vt * y / fmax(rr, 1);
            }
            U[i] = (real)((ub[k] + uv[0]) * (rb[k] + 0.5 * (r[i] + r[i - 1])));
            V[i] = (real)((vb[k] + uv[1]) * (rb[k] + 0.5 * (r[i] + rs[i])));
            q[i] = Qb[k] * (Rb[k] + r[i]);
            if (iC) {
                ROW(F[Q0 + iC + 3], k, j)[i] = (real)(par[P_O3] * 1e-9 * (rb[k] + r[i]) / 0.02897);   /* mol per m3 */
            }
        }
    }
    for (long c = 0; c < (long)nx * ny; c++) { map_[M_TS][c] = par[P_TS]; map_[M_OML][c] = par[P_OML]; }
    for (int f = 0; f < Q0 + nq; f++) fill(F[f], nz + (f == FLW));
    surface_pressure();
    return 0;
}

/* ------------------------------------------------------------------ sun, ground, sea and boundary layer */
API double nw_cosz(double lat, double day, double hour)
{
    double g = 2 * M_PI * (day - 1 + (hour - 12) / 24) / 365;
    double decl = 0.006918 - 0.399912 * cos(g) + 0.070257 * sin(g) - 0.006758 * cos(2 * g) + 0.000907 * sin(2 * g) - 0.002697 * cos(3 * g) + 0.00148 * sin(3 * g);
    double p = lat * M_PI / 180;
    return fmax(sin(p) * sin(decl) + cos(p) * cos(decl) * cos((hour - 12) * M_PI / 12), 0);
}
static double sun_now(void) { return nw_cosz(par[P_LAT], par[P_DAY], fmod(par[P_HOUR] + step_no * (double)dt / 3600, 24)); }

/* mixed layer that deepens until its bulk Richardson number reaches 0.65; water below starts at rest and cools with depth */
static double ocean_depth(double M2, double h)
{
    const double h0 = par[P_OML], a = 9.81 * 2.9e-4 * par[P_OLAPSE];    /* g x thermal expansion near 29 C */
    for (int it = 0; it < 40; it++) {
        double e = h - h0, drop = e - e * e / (2 * h);
        if (a * drop * h * h * h >= 0.65 * M2 || h > 400) break;
        h += 0.5;
    }
    return h;
}

/* solve the implicit diffusion of one column; a, b, c are built from rho K at the floors of cells 1 .. n-1 */
static void diffuse(double *q, const double *rho, const double *rk, int n)
{
    double c[72], d[72];
    const double s = (double)dt / ((double)dz * dz);
    for (int k = 0; k < n; k++) {
        double lo = k ? s * rk[k] / rho[k] : 0, hi = k + 1 < n ? s * rk[k + 1] / rho[k] : 0, m = 1 / (1 + lo + hi + (k ? lo * c[k - 1] : 0));   /* off-diagonals are -lo and -hi */
        c[k] = -hi * m; d[k] = (q[k] + (k ? lo * d[k - 1] : 0)) * m;
    }
    for (int k = n - 1; k >= 0; k--) q[k] = d[k] - (k + 1 < n ? c[k] * q[k + 1] : 0);
}

static real *cdv, *khz; static long planned;

static void surface(void)
{
    const int every = par[P_SFC] == 2, any = par[P_SFC] > 0, top = MIN(nz, MIN(48, (int)(4000 / dz) + 2));
    const double za = 0.5 * dz, cz = on(P_SUN) ? sun_now() : 0, day = cz > 1e-3 ? 1098 * cz * exp(-0.057 / cz) : 0, vol = (double)dx * dy * dz;
    if (planned != (long)nx * ny * (top + 2)) { planned = (long)nx * ny * (top + 2); free(cdv); cdv = calloc(planned, sizeof(real)); }
    khz = cdv + (long)nx * ny;                                          /* K of momentum at floors 0 .. top, for the staggered winds */
    if (!cdv) return;
    const double z0_[2] = { 2e-4, par[P_Z0] };
    double corr_[2], cland_[2]; for (int m = 0; m < 2; m++) { corr_[m] = on(P_LOG10) ? log(10 / z0_[m]) / log(za / z0_[m]) : 1; cland_[m] = pow(KARMAN / log(10 / z0_[m]), 2); }
    primitives();
    FORJ FORI {
        const long o = ROW((real *)0, 0, j) + i - (real *)0, c2 = (long)j * nx + i; const int land = landmap ? landmap[c2] > 0.5 : every; const double corr = corr_[land], cland = cland_[land], f0 = frow ? frow[j] : fcor;
        double rho[64], th[64], qv[64], rk[65], u = 0.5 * (F[PU][o] + F[PU][o + 1]) + par[P_GU], v = 0.5 * (F[PV][o] + F[PV][o + SY]) + par[P_GV];
        double lwp = 0;
        for (int k = 0; k < nz; k++) {
            const long c = o + (long)k * SZ;
            for (int n = 1; n < nload; n++) if (n != 2) lwp += F[Q0 + n][c] * (n < 3 ? 1 : 0.3) * dz;
            if (k < top) { rho[k] = F[RHO][c]; qv[k] = F[PQ][c]; th[k] = (Tb[k] + F[TH][c]) / (1 + RV_RD * qv[k]); }
        }
        const double sw = day / (1 + 0.1125 * MAX(lwp, 0) * 150), ps = pb[0] + F[PP][o] + 0.5 * dz * G * rho[0] * (1 + qv[0]), pis = pow(ps / P0, KAPPA);
        map_[M_SUN][c2] = sw; map_[M_PS][c2] = ps;
        if (any) {
            const double V = sqrt(u * u + v * v), Vh = sqrt(V * V + pow(1.2 * map_[M_WST][c2], 2) + 0.01), V10 = V * corr;
            const double cd = (land ? cland : V10 < 20 ? 7e-4 + 6.5e-5 * V10 : 2e-3) * corr * corr, ce = land ? 0.7 * cland * corr : 1.1e-3 * corr * corr;   /* log law for all over sea; over land heat and vapour are well mixed */
            if (load_[0] && !(land ? on(P_SUN) : on(P_OCEAN))) map_[M_TS][c2] = load_[L_TS][c2];   /* follow the files */
            double Ts = map_[M_TS][c2];
            const double qs = qsat(ps, Ts) * 1.0, a = ce * Vh * dt / dz, wet = land ? par[P_WET] : 1;
            const double t1 = (th[0] + a * Ts / pis) / (1 + a), q1 = qv[0] + wet * a / (1 + a) * (qs - qv[0]);
            const double hs = rho[0] * CP * pis * (t1 - th[0]) * dz / dt, le = rho[0] * LV * (q1 - qv[0]) * dz / dt;
            heat[H_SENS] += hs * vol / dz * dt; heat[H_LAT] += le * vol / dz * dt;
            th[0] = t1; qv[0] = q1;
            if (land && on(P_SUN)) {                                    /* slab of soil, 10 cm */
                const double e = MAX(qv[0], 1e-6) * ps / (0.622 + qv[0]) / 100, Ta = th[0] * pis, ea = MIN(1.24 * pow(e / Ta, 1.0 / 7) * (1 + 0.22 * (1 - 1 / (1 + 20 * MAX(lwp, 0)))), 1);
                map_[M_TS][c2] += dt / 2e5 * ((1 - par[P_ALB]) * sw + 0.97 * SB * (ea * pow(Ta, 4) - pow(Ts, 4)) - hs - le);
            } else if (!land && on(P_OCEAN)) {
                const double tau = rho[0] * cd * V / 1025, f = f0, h = map_[M_OML][c2];
                double hu = map_[M_HU][c2], hv = map_[M_HV][c2];
                const double nu = hu + dt * tau * u, nv = hv + dt * tau * v, cf = cos(f * dt), sf = sin(f * dt);
                hu = nu * cf + nv * sf; hv = nv * cf - nu * sf;
                const double hn = ocean_depth(hu * hu + hv * hv, h), e = hn - par[P_OML];
                map_[M_HU][c2] = hu; map_[M_HV][c2] = hv; map_[M_OML][c2] = hn; map_[M_OQ][c2] += dt * (hs + le) / (1025 * 3990.0);
                map_[M_TS][c2] = (load_[0] ? load_[L_TS][c2] : par[P_TS]) - par[P_OLAPSE] * e * e / (2 * hn) - map_[M_OQ][c2] / hn;
            }
            /* boundary layer: K = k w z (1 - z/h)^2 */
            const double wb = MAX(G / th[0] * (hs / (rho[0] * CP) + 0.61 * th[0] * le / (rho[0] * LV)), 0), us = sqrt(cd) * V, tv = th[0] * (1 + 0.61 * qv[0]);
            double h = par[P_PBLH];
            if (h <= 0) {                                               /* where a parcel from the ground, slightly warmed, stops rising */
                h = 0;
                for (int k = 1; k < top - 1; k++) { double x = th[k] * (1 + 0.61 * qv[k]); if (x > tv + 0.5) { double w = th[k - 1] * (1 + 0.61 * qv[k - 1]); h = (k - 0.5 + MIN(MAX((tv + 0.5 - w) / MAX(x - w, 1e-3), 0), 1)) * dz; break; } }
                h = MAX(h, wb > 0 ? MIN(0.3 * us / MAX(fabs(f0), 2e-5), 1500) : MIN(700 * us, 1500));   /* neutral depth; shallow over cold ground */ h = MIN(MAX(h, 200), 3500);
            }
            const double wst = cbrt(wb * h), ws = cbrt(us * us * us + 0.6 * wst * wst * wst), es = land ? ws : cbrt(pow(sqrt(ce) * V, 3) + 0.6 * wst * wst * wst);
            map_[M_WST][c2] = wst; map_[M_PBLH][c2] = h; cdv[c2] = cd * Vh;
            int n = 1; rk[0] = 0;
            for (int k = 1; k < top; k++) {
                const double z = k * dz, s = z < h ? KARMAN * z * (1 - z / h) * (1 - z / h) : 0;
                khz[(long)k * nx * ny + c2] = ws * s; rk[k] = 0.5 * (rho[k] + rho[k - 1]) * es * s;
                if (s > 0) n = k + 1;
            }
            if (n > 1) {
                diffuse(th, rho, rk, n); diffuse(qv, rho, rk, n);
                for (int m = 1; m < nq; m++) {                          /* cloud and chemicals are mixed too; falling water and charge are not */
                    if (m == 2 || (m >= 4 && m < 6 && nload == 6) || (iE && m >= iE && m < iE + 5)) continue;
                    double x[64]; int some = 0;
                    for (int k = 0; k < n; k++) { x[k] = F[Q0 + m][o + (long)k * SZ] / rho[k]; some |= x[k] != 0; }
                    if (some) { diffuse(x, rho, rk, n); for (int k = 0; k < n; k++) F[Q0 + m][o + (long)k * SZ] = (real)(x[k] * rho[k]); }
                }
            }
        }
        for (int k = 0; k < top; k++) {
            const long c = o + (long)k * SZ;
            F[Q0][c] = (real)(rho[k] * qv[k]); F[TP][c] = (real)(rho[k] * th[k] * (1 + RV_RD * qv[k]) - rb[k] * thb[k]);
        }
    }
    if (any) for (int s = 0; s < 2; s++) FORJ FORI {                    /* drag and mixing of the two winds, at their own points */
        const long c2 = (long)j * nx + i, m2 = s ? (long)((j + ny - 1) % ny) * nx + i : (long)j * nx + (i + nx - 1) % nx, step = s ? SY : 1;
        const long o = ROW((real *)0, 0, j) + i - (real *)0;
        real *W = F[s ? FLV : FLU]; const double g = par[s ? P_GV : P_GU];
        double x[64], rho[64], rk[65]; int n = 1;
        for (int k = 0; k < top; k++) {
            const long c = o + (long)k * SZ;
            rho[k] = 0.5 * (F[RHO][c] + F[RHO][c - step]); x[k] = W[c] / rho[k] + g;
            rk[k] = k ? 0.5 * (rho[k] + rho[k - 1]) * 0.5 * (khz[(long)k * nx * ny + c2] + khz[(long)k * nx * ny + m2]) : 0;
            if (rk[k] > 0) n = k + 1;
        }
        x[0] /= 1 + 0.5 * (cdv[c2] + cdv[m2]) * dt / dz;
        if (n > 1) diffuse(x, rho, rk, n);
        for (int k = 0; k < MAX(n, 1); k++) W[o + (long)k * SZ] = (real)((x[k] - g) * rho[k]);
    }
    if (any && !every && !landmap && on(P_OCEAN) && (par[P_GU] != 0 || par[P_GV] != 0)) {   /* the grid follows the storm, so the sea slides past it */
        const int maps[4] = { M_OML, M_HU, M_HV, M_OQ }; const real cx = par[P_GU] * dt / dx, cy = par[P_GV] * dt / dy, fresh[4] = { par[P_OML], 0, 0, 0 };
        for (int m = 0; m < 4; m++) {
            real *q = map_[maps[m]], *t = khz;
            FORJ FORI {
                const int iu = cx > 0 ? i + 1 : i - 1, ju = cy > 0 ? j + 1 : j - 1;
                const real a = iu < 0 || iu >= nx ? fresh[m] : q[j * nx + iu], b = ju < 0 || ju >= ny ? fresh[m] : q[ju * nx + i], c = q[j * nx + i];
                t[j * nx + i] = c + (real)fabs(cx) * (a - c) + (real)fabs(cy) * (b - c);
            }
            memcpy(q, t, (size_t)nx * ny * sizeof(real));
        }
    }
}

/* heat lost to space: relaxation to the environment over 12 h, at most 2 K a day; 1.5 K a day below 200 hPa when the start comes from data */
static void cooling(void)
{
    const double cap = 2.0 / 86400 * dt, vol = (double)dx * dy * dz; double sum = 0;
    for (int k = 0; k < nz; k++) {
        const real t0 = thb[k] / (1 + RV_RD * qvb[k]), pi = pow(pb[k] / P0, KAPPA), r = dt / 43200;
        FORJ {
            const real *rp = ROW(F[RP], k, j), *q = ROW(F[Q0], k, j); real *t = ROW(F[TP], k, j);
            FORI {
                const real rho = Rb[k] + rp[i], m = 1 + (real)RV_RD * q[i] / rho, d = (THb[k] + t[i]) / (rho * m) - t0;
                real x = tgt[0][0] ? (real)(-0.75 * cap * MIN(MAX((pb[k] - 1e4) / 1e4, 0), 1)) : -d * r; x = MIN(MAX(x, (real)-cap), (real)cap);
                t[i] += x * rho * m; sum += (double)x * rho * pi;
            }
        }
    }
    heat[H_RAD] += sum * CP * vol;
}

/* ------------------------------------------------------------------ water, ice and charge */
#define A_S 11.72f
#define A_G 330.0f
#define N0R 8e6f
#define N0S 2e7f
#define N0G 4e6f
#define RHOS 100.0f
#define RHOG 500.0f
static inline float lam(float dens, float n0, float rq) { return sqrtf(sqrtf(3.14159265f * dens * n0 / rq)); }
static inline float fall_of(int s, float rq, float root)                /* mass-weighted fall speed; root = sqrt(rho0/rho) */
{
    if (rq < 1e-9f) return 0;
    if (s == 2) return 36.34f * powf(1e-3f * rq, 0.1346f) * root;
    if (s == 3) return MIN(3.29f * powf(rq, 0.16f), 2.0f);
    if (s == 4) return A_S * (float)gs / 6 * powf(lam(RHOS, N0S, rq), -0.41f) * root;
    return A_G * (float)gg / 6 * powf(lam(RHOG, N0G, rq), -0.8f) * root;
}

typedef struct { double q[6], e[5], T, pi, rho, vol; } Cell;
/* move mass d (kg/kg) from one kind of water to another: 0 vapour, 1 cloud, 2 rain, 3 ice, 4 snow, 5 graupel */
static inline double move(Cell *c, int a, int b, double d)
{
    if (!(d > 0)) return 0;
    if (d > c->q[a]) d = MAX(c->q[a], 0);
    if (d <= 0) return 0;
    const int pa = a == 0 ? 0 : a < 3 ? 1 : 2, pb_ = b == 0 ? 0 : b < 3 ? 1 : 2;
    static const double L[3] = { 0, LV, LS };
    const double l = L[pb_] - L[pa];
    if (iE && a) { const int to = b ? b - 1 : 0; const double x = c->e[a - 1] * (d / c->q[a]); c->e[a - 1] -= x; c->e[to] += x; }
    c->q[a] -= d; c->q[b] += d; c->T += l * d / CP;
    if (l != 0) {
        const int h = pa == 0 ? (pb_ == 1 ? H_COND : H_DEPOS) : pb_ == 0 ? (pa == 1 ? H_EVAP : H_SUBL) : pb_ == 2 ? H_FREEZE : H_MELT;
        heat[h] += l * d * c->rho * c->vol;
    }
    return d;
}
static inline double part(double rate) { return 1 - exp(-rate * dt); }
static inline double qsat_ice(double p, double T) { return 380.0 / p * exp(21.875 * (T - 273.16) / (T - 7.66)); }

static void charge_up(Cell *c, float gv, float gl, float ggd)           /* graupel against ice and snow, before masses change */
{
    const double tc = c->T - T0C;
    if (tc >= 0 || tc <= -43 || c->q[5] < 1e-6 || c->rho * c->q[1] < 1e-6) return;
    const double beta = tc >= -30 ? 1 : 1 - pow((tc + 30) / 13, 2), tau = 21.0 / 15.0 * tc;   /* scaled so that the sign turns at -15 C */
    const double f = ((-1.7e-5 * tau - 0.003) * tau - 0.05) * tau + 0.13, lw = 1e3 * c->rho * c->q[1];
    const double sweep = 0.785398 * N0G * A_G * gg3 * pow(gl, -3.8) * ggd;                     /* volume swept by graupel, 1/s */
    for (int s = 3; s <= 4; s++) {
        const double rq = c->rho * c->q[s];
        if (rq < 1e-8) continue;
        double n, d, v, cap;
        if (s == 3) { n = MIN(5.38e7 * pow(rq, 0.75), 1e6); d = MIN(11.9 * sqrt(rq / n), 5e-4); v = fall_of(3, rq, ggd); cap = 20e-15; }
        else { const double l = lam(RHOS, N0S, rq); n = N0S / l; d = 1 / l; v = fall_of(4, rq, ggd); cap = 50e-15; }
        double q = 7.3 * pow(d, 4) * pow(fabs(gv - v), 3) * lw * f;
        q = MIN(MAX(q, -cap), cap) * beta * 0.9;                        /* nine in ten rebound */
        const double x = q * sweep * n * MIN(fabs(gv - v) / MAX(gv, 0.1f), 1) * dt;
        c->e[4] += x; c->e[s - 1] -= x;
    }
}

static void microphysics(void)
{
    const int ice = nload == 6; const double vol = (double)dx * dy * dz;
    primitives();
    /* falling water, and the charge it carries */
    static const int falls[4] = { 2, 5, 4, 3 };
    FORJ FORI {
        const long o = ROW((real *)0, 0, j) + i - (real *)0, c2 = (long)j * nx + i;
        for (int s = 0; s < (ice ? 4 : 1); s++) {
            const int sp = falls[s]; real *Q = F[Q0 + sp] + o, *E = iE ? F[Q0 + iE + sp - 1] + o : 0;
            int wet = 0; float vm = 0, root[512];
            for (int k = 0; k < nz; k++) if (Q[(long)k * SZ] > 1e-10f) { wet = k + 1; root[k] = sqrtf(rb[0] / rb[k]); vm = MAX(vm, fall_of(sp, Q[(long)k * SZ], root[k])); } else root[k] = sqrtf(rb[0] / rb[k]);
            if (!wet) continue;
            const int n = (int)(vm * dt / dz / 0.8) + 1; const double hs = (double)dt / n;
            for (int m = 0; m < n; m++) {
                double below = Q[0] * (double)fall_of(sp, Q[0], root[0]), eb = E ? E[0] * (double)fall_of(sp, Q[0], root[0]) : 0;
                rain[c2] += hs * below; if (sp > 2) map_[M_ICEFALL][c2] += hs * below; if (E) map_[M_QGND][c2] += hs * eb;
                for (int k = 0; k < wet; k++) {
                    const long z = (long)k * SZ; double v = k + 1 < nz ? fall_of(sp, Q[z + SZ], root[k + 1]) : 0, up = k + 1 < nz ? Q[z + SZ] * v : 0, eu = E && k + 1 < nz ? E[z + SZ] * v : 0;
                    Q[z] += hs * (up - below) / dz; if (E) E[z] += hs * (eu - eb) / dz;
                    below = up; eb = eu;
                }
            }
        }
    }
    for (int k = 0; k < nz; k++) FORJ FORI {
        const long c = ROW((real *)0, k, j) + i - (real *)0;
        Cell x; x.rho = F[RHO][c]; x.vol = vol;
        double load = 0;
        for (int n = 0; n < 6; n++) { x.q[n] = n < nload ? F[Q0 + n][c] / x.rho : 0; if (n) load += x.q[n]; }
        const double s = F[TP][c] / THb[k], p = pb[k] * (1 + powm1(cg, s)); x.pi = pow(p / P0, KAPPA);
        x.T = (THb[k] + F[TP][c]) / x.rho / (1 + RV_RD * x.q[0]) * x.pi;
        if (load < 1e-9 && x.q[0] < 0.98 * (x.T < T0C && ice ? qsat_ice(p, x.T) : qsat(p, x.T))) continue;
        if (iE) for (int n = 0; n < 5; n++) x.e[n] = F[Q0 + iE + n][c];
        const double rho = x.rho; const float root = sqrtf(rb[0] / rho);
        double *q = x.q;
        /* collection by falling particles, one after the other; each uses what the last one left */
        const double tc = x.T - T0C;
        if (q[1] > 0) {
            double d = (q[1] - (q[1] - dt * 1e-3 * MAX(q[1] - 1e-3, 0)) / (1 + dt * 2.2 * (q[2] > 0 ? pow(q[2], 0.875) : 0)));
            move(&x, 1, 2, d);
        }
        if (ice && (q[3] > 1e-12 || q[4] > 1e-12 || q[5] > 1e-12 || (tc < 0 && q[2] > 1e-9))) {
            const float rs = MAX(rho * q[4], 1e-9), rg = MAX(rho * q[5], 1e-9), rr = MAX(rho * q[2], 1e-9);
            const float ls = lam(RHOS, N0S, rs), lg = lam(RHOG, N0G, rg), lr = lam(1000, N0R, rr);
            const float vs = fall_of(4, rs, root), vg = fall_of(5, rg, root), vr = fall_of(2, rr, root);
            if (iE) charge_up(&x, vg, lg, root);
            const double ss = 0.785398 * N0S * A_S * gs3 * powf(ls, -3.41f) * root, sg = 0.785398 * N0G * A_G * gg3 * powf(lg, -3.8f) * root;
            if (q[4] > 1e-9) {                                          /* snow collects cloud and ice */
                const int to = tc >= 0 ? 2 : q[1] > 5e-4 && q[4] > 1e-4 ? 5 : 4;
                move(&x, 1, to, q[1] * part(ss)); if (tc < 0) move(&x, 3, 4, q[3] * part(ss * exp(0.025 * tc)));
            }
            if (q[5] > 1e-9) {                                          /* graupel collects cloud, ice, snow and rain */
                move(&x, 1, tc < 0 ? 5 : 2, q[1] * part(sg));
                if (tc < 0) {
                    move(&x, 3, 5, q[3] * part(0.1 * sg));
                    if (q[4] > 1e-9) move(&x, 4, 5, dt * 9.8696 * 0.5 * exp(0.09 * tc) * N0S * N0G * fabsf(vg - vs) * RHOS / rho * (5 / (pow(ls, 6) * lg) + 2 / (pow(ls, 5) * lg * lg) + 0.5 / (pow(ls, 4) * pow(lg, 3))) * 0.2);
                    if (q[2] > 1e-9) move(&x, 2, 5, dt * 9.8696 * N0R * N0G * fabsf(vg - vr) * 1000 / rho * (5 / (pow(lr, 6) * lg) + 2 / (pow(lr, 5) * lg * lg) + 0.5 / (pow(lr, 4) * pow(lg, 3))));
                }
            }
            if (tc < 0) {
                if (q[2] > 1e-9) {                                      /* rain freezes: on contact with ice, and by itself */
                    if (q[3] > 1e-9) { const double w = q[3] * part(0.785398 * N0R * 842 * 17.84 / 4.8 * pow(lr, -3.8) * root); const double y = MIN(q[2], 4 * w); move(&x, 3, 5, w); move(&x, 2, 5, y); }
                    move(&x, 2, 5, dt * 20 * 9.8696 * 100 * N0R * 1000 / rho * (exp(MIN(0.66 * -tc, 30)) - 1) * pow(lr, -7));
                }
                if (q[3] > 0) move(&x, 3, 4, dt * 1e-3 * exp(0.025 * tc) * MAX(q[3] - 5e-4, 0));
                if (tc < -40) { move(&x, 1, 3, q[1]); move(&x, 2, 5, q[2]); }
            }
            /* melting, and growth or loss by vapour, both with ventilation */
            const double mu = 1.718e-5 * pow(x.T / 273.0, 1.5) * 393 / (x.T + 120), Ka = 1414 * mu, Dv = 2.26e-5 * pow(x.T / 273.0, 1.81) * 1e5 / p, sc = cbrt(mu / (rho * Dv));
            const double ven[2] = { N0S * (0.65 / (ls * (double)ls) + 0.44 * sc * sqrt(A_S * rho * root / mu) * gsv * pow(ls, -2.705)), N0G * (0.78 / (lg * (double)lg) + 0.31 * sc * sqrt(A_G * rho * root / mu) * ggv * pow(lg, -2.9)) };
            if (x.T > T0C) {
                move(&x, 3, 1, q[3]);
                for (int m = 0; m < 2; m++) if (q[4 + m] > 1e-12) { const double lim = MAX(x.T - T0C, 0) * CP / LF; move(&x, 4 + m, 2, MIN(dt * 6.28319 * Ka * (x.T - T0C) / (rho * LF) * ven[m], lim)); }
            } else {
                const double qi = qsat_ice(p, x.T), ab = LS * LS / (Ka * 461.6 * x.T * x.T) + 1 / (rho * qi * Dv);
                for (int m = 0; m < 2; m++) if (q[4 + m] > 1e-9) {
                    const double room = (q[0] - qi) / (1 + qi * LS * LS / (CP * 461.6 * x.T * x.T)), d = dt * 6.28319 * (q[0] / qi - 1) / (rho * ab) * ven[m];
                    if (d > 0) move(&x, 0, 4 + m, MIN(d, MAX(room, 0))); else move(&x, 4 + m, 0, MIN(-d, MAX(-room, 0)));
                }
            }
        }
        /* cloud appears or vanishes so that the air is just saturated: over water above 0 C, over ice below -40 C, mixed between */
        for (int it = 0; it < 2; it++) {
            const double a = !ice || x.T >= T0C ? 1 : x.T <= T0C - 40 ? 0 : 1 - (T0C - x.T) / 40, w = qsat(p, x.T), n = a < 1 ? qsat_ice(p, x.T) : 0, qs = a * w + (1 - a) * n, l = a * LV + (1 - a) * LS;
            const double g = a * w * 4093 / ((x.T - 36) * (x.T - 36)) + (1 - a) * n * 5807.8 / ((x.T - 7.66) * (x.T - 7.66)), d = (q[0] - qs) / (1 + l / CP * g);
            if (d > 0) { move(&x, 0, 1, a * d); if (a < 1) move(&x, 0, 3, (1 - a) * d); }
            else if (d < 0) { const double from = MIN(-d, MAX(q[1], 0)); move(&x, 1, 0, from); move(&x, 3, 0, MIN(-d - from, MAX(q[3], 0))); }
            else break;
        }
        if (q[2] > 1e-10) {                                             /* rain evaporates below cloud */
            const double qs = qsat(p, x.T), m = 1e-3 * rho, r = m * q[2];
            if (q[0] < qs) {
                const double rate = (1.6 + 124.9 * pow(r, 0.2046)) * pow(r, 0.525) / (2.55e6 / (1e-2 * p * qs) + 5.4e5) * (qs - q[0]) / (m * qs);
                move(&x, 2, 0, MIN(dt * rate, (qs - q[0]) / (1 + LV / CP * qs * 4093 / ((x.T - 36) * (x.T - 36)))));
            }
        }
        for (int n = 0; n < nload; n++) F[Q0 + n][c] = (real)(q[n] * rho);
        if (iE) for (int n = 0; n < 5; n++) F[Q0 + iE + n][c] = (real)x.e[n];
        F[TP][c] = (real)(rho * x.T / x.pi * (1 + RV_RD * q[0]) - rb[k] * thb[k]);
    }
}

/* ------------------------------------------------------------------ electric field and lightning */
static void fft(real *a, int n, long stride, int sign)                  /* in place, complex; fast for powers of two, plain sums otherwise */
{
    if (n & (n - 1)) {
        static double t[2048]; static real out[2048]; if (n > 1024) return;
        for (int i = 0; i < n; i++) { t[2 * i] = cos(2 * M_PI * i / n); t[2 * i + 1] = sign * sin(2 * M_PI * i / n); }
        for (int m = 0; m < n; m++) { double x = 0, y = 0; for (int i = 0, q = 0; i < n; i++, q = (q + m) % n) { const real *p = a + 2 * i * stride; x += p[0] * t[2 * q] - p[1] * t[2 * q + 1]; y += p[0] * t[2 * q + 1] + p[1] * t[2 * q]; } out[2 * m] = (real)x; out[2 * m + 1] = (real)y; }
        for (int m = 0; m < n; m++) { a[2 * m * stride] = out[2 * m]; a[2 * m * stride + 1] = out[2 * m + 1]; }
        return;
    }
    for (int i = 1, j = 0; i < n; i++) {
        int b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b;
        if (i < j) for (int c = 0; c < 2; c++) { real t = a[2 * i * stride + c]; a[2 * i * stride + c] = a[2 * j * stride + c]; a[2 * j * stride + c] = t; }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const double w = sign * 2 * M_PI / len;
        for (int m = 0; m < len / 2; m++) {
            const real cr = cos(w * m), ci = sin(w * m);
            for (int i = m; i < n; i += len) {
                real *p = a + 2 * i * stride, *q = p + len * stride, xr = q[0] * cr - q[1] * ci, xi = q[0] * ci + q[1] * cr;
                q[0] = p[0] - xr; q[1] = p[1] - xi; p[0] += xr; p[1] += xi;
            }
        }
    }
}
static double net_charge(long c) { double s = 0; for (int n = 0; n < 5; n++) s += F[Q0 + iE + n][c]; return s; }

API void nw_poisson(void)                                              /* lap(phi) = -charge / eps0, zero at the ground and at the lid */
{
    const long A = (long)nx * ny;
    for (int k = 0; k < nz; k++) {
        real *p = four + 2 * A * k;
        FORJ FORI { p[2 * ((long)j * nx + i)] = (real)net_charge(ROW((real *)0, k, j) + i - (real *)0); p[2 * ((long)j * nx + i) + 1] = 0; }
        FORJ fft(p + 2L * j * nx, nx, 1, -1);
        FORI fft(p + 2 * i, ny, nx, -1);
    }
    double c[512];
    for (int j = 0; j < ny; j++) for (int i = 0; i < nx; i++) {
        const double k2 = pow(2 * sin(M_PI * i / nx) / dx, 2) + pow(2 * sin(M_PI * j / ny) / dy, 2), s = 1 / ((double)dz * dz);
        for (int part_ = 0; part_ < 2; part_++) {
            real *q = four + 2 * ((long)j * nx + i) + part_; double prev = 0;
            for (int k = 0; k < nz; k++) {
                const double b = -(2 * s + k2) - (k == 0 ? s : 0) - (k == nz - 1 ? s : 0), m = 1 / (b - (k ? s * c[k - 1] : 0));
                c[k] = s * m; prev = (-q[2 * A * k] / 8.854e-12 - (k ? s * prev : 0)) * m; q[2 * A * k] = (real)prev;
            }
            for (int k = nz - 2; k >= 0; k--) q[2 * A * k] -= (real)(c[k] * q[2 * A * (k + 1)]);
        }
    }
    for (int k = 0; k < nz; k++) {
        real *p = four + 2 * A * k;
        FORI fft(p + 2 * i, ny, nx, 1);
        FORJ fft(p + 2L * j * nx, nx, 1, 1);
        for (long a = 0; a < A; a++) phi[A * k + a] = p[2 * a] / A;
    }
}
API real *nw_phi(void) { return phi; }

static void lightning(void)
{
    const long A = (long)nx * ny; const double fac = par[P_BREAK] > 0 ? par[P_BREAK] : 1, cell = (double)dx * dy * dz;
    for (int round = 0; round < 6; round++) {
        nw_poisson();
        double best = 0; int bi = 0, bj = 0, bk = 0; emax = 0;
        for (int k = 0; k < nz; k++) {
            const double eb = 201.7e3 * fac * exp(-(k + 0.5) * dz / 8400);
            FORJ FORI {
                const real *p = phi + A * k; const long a = (long)j * nx + i;
                const double ex = (p[(long)j * nx + (i + 1) % nx] - p[(long)j * nx + (i + nx - 1) % nx]) / (2 * dx), ey = (p[(long)((j + 1) % ny) * nx + i] - p[(long)((j + ny - 1) % ny) * nx + i]) / (2 * dy);
                const double lo = k ? p[a - A] : -p[a], hi = k + 1 < nz ? p[a + A] : -p[a], ez = (hi - lo) / (2 * dz), e = sqrt(ex * ex + ey * ey + ez * ez);
                if (e > emax) emax = e;
                if (e / eb > best) { best = e / eb; bi = i; bj = j; bk = k; }
            }
        }
        ebreak_ratio = best;
        if (best < 1) return;
        /* neutralise equal amounts of both signs, 30% of the lesser, in a cylinder of 12 km radius around the strongest field */
        double pos = 0, neg = 0; const int ri = (int)(12e3 / dx) + 1, rj = (int)(12e3 / dy) + 1;
        for (int k = 0; k < nz; k++) for (int b = -rj; b <= rj; b++) for (int a = -ri; a <= ri; a++) {
            if (a * a * (double)dx * dx + b * b * (double)dy * dy > 144e6) continue;
            const double r = net_charge(ROW((real *)0, k, (bj + b + ny) % ny) + (bi + a + nx) % nx - (real *)0);
            if (fabs(r) >= 0.1e-9) { if (r > 0) pos += r; else neg -= r; }
        }
        const double cut = 0.3 * MIN(pos, neg);
        if (cut <= 0) return;
        for (int k = 0; k < nz; k++) for (int b = -rj; b <= rj; b++) for (int a = -ri; a <= ri; a++) {
            if (a * a * (double)dx * dx + b * b * (double)dy * dy > 144e6) continue;
            const long c = ROW((real *)0, k, (bj + b + ny) % ny) + (bi + a + nx) % nx - (real *)0; const double r = net_charge(c);
            if (fabs(r) < 0.1e-9) continue;
            const real f = 1 - (real)(cut / (r > 0 ? pos : neg)); for (int n = 0; n < 5; n++) F[Q0 + iE + n][c] *= f;
        }
        if (iC) {                                                       /* 250 mol of NO per flash, put where the flash starts */
            F[Q0 + iC + 1][ROW((real *)0, bk, bj) + bi - (real *)0] += (real)(250.0 / cell); heat[H_LNOX] += 250;
        }
        double *f = flash_list[nflash & 255]; f[0] = step_no * (double)dt; f[1] = (bi + 0.5) * dx; f[2] = (bj + 0.5) * dy; f[3] = (bk + 0.5) * dz; f[4] = cut * cell;
        nflash++; heat[H_FLASH]++; map_[M_FLASH][(long)bj * nx + bi]++;
    }
}

/* ------------------------------------------------------------------ smoke, nitrogen oxides, ozone, nitric acid (kg or mol per m3) */
static void chemistry(void)
{
    const double cz = on(P_SUN) ? sun_now() : 0, lx = nx * (double)dx, ly = ny * (double)dy, R = MAX(par[P_SRC], 1.0 * dx);
    double norm = 0; const int sun = cz > 0.02;
    for (int pass = 0; pass < 2; pass++) FORJ FORI {                    /* a source upwind of the middle, on the lowest level */
        const double x = (i + 0.5) * dx - 0.5 * lx, y = (j + 0.5) * dy - 0.5 * ly, g = exp(-(x * x + y * y) / (R * R));
        if (!pass) { norm += g; continue; }
        const long c = ROW((real *)0, 0, j) + i - (real *)0; const double w = g / norm * dt / ((double)dx * dy * dz);
        F[Q0 + iC][c] += (real)(par[P_SMOKE] * w); F[Q0 + iC + 1][c] += (real)(0.9 * par[P_NOX] * w); F[Q0 + iC + 2][c] += (real)(0.1 * par[P_NOX] * w);
    }
    for (int k = 0; k < nz; k++) FORJ FORI {
        const long c = ROW((real *)0, k, j) + i - (real *)0;
        const double rho = Rb[k] + F[RP][c], rq = F[Q2][c];
        if (k == 0) { const double v = 0.004 * dt / dz; F[Q0 + iC + 3][c] *= (real)(1 - v); F[Q0 + iC + 2][c] *= (real)(1 - 0.5 * v); }
        if (rq > 1e-7) {                                                /* rain washes out smoke and nitric acid */
            const double mm = 3600 * rq * fall_of(2, rq, sqrtf(rb[0] / rho)), out = 1 - exp(-8.4e-5 * pow(mm, 0.79) * dt);
            map_[M_DEP][(long)j * nx + i] += (real)(F[Q0 + iC][c] * out * dz); F[Q0 + iC][c] *= (real)(1 - out); F[Q0 + iC + 4][c] *= (real)(1 - out);
        }
        double a = MAX(F[Q0 + iC + 1][c], 0), b = MAX(F[Q0 + iC + 3][c], 0), n = MAX(F[Q0 + iC + 2][c], 0);
        if (a + n < 1e-14) continue;
        const double T = pb[k] / (RD * rb[k] * (1 + RV_RD * qvb[k])), kr = 3.0e-12 * exp(-1500 / T) * 6.022e17;   /* m3 / mol / s */
        const double J = sun ? 1.67e-2 * exp(-0.575 / cz) : 0;
        /* implicit step for x, the NO turned into NO2: x = dt (kr (a-x)(b-x) - J (n+x)) */
        const double A2 = dt * kr, B2 = -(1 + dt * J + dt * kr * (a + b)), C2_ = dt * (kr * a * b - J * n), disc = sqrt(MAX(B2 * B2 - 4 * A2 * C2_, 0)), x = 2 * C2_ / (-B2 + disc);
        a -= x; b -= x; n += x;
        if (sun) { const double o = n * (1 - exp(-1.1e-11 * 5e6 * cz * dt)); n -= o; F[Q0 + iC + 4][c] += (real)o; }
        F[Q0 + iC + 1][c] = (real)a; F[Q0 + iC + 3][c] = (real)b; F[Q0 + iC + 2][c] = (real)n;
    }
}

/* ------------------------------------------------------------------ open edges and a soft lid */
static void edges(void)
{
    const real al = blend(); const long A = (long)nx * ny; const int data = tgt[0][0] != 0, two = data && has_b;
    const int m = (int)par[P_RIM], z0 = (int)((nz * dz - 4000) / dz);
    if (m > 0) for (int k = 0; k < nz; k++) FORJ FORI {
        const int d = MIN(MIN(i, nx - 1 - i), MIN(j, ny - 1 - j));
        if (d >= m) continue;
        const long c = ROW((real *)0, k, j) + i - (real *)0; const real w = (real)0.1 * (1 - (real)d / m) * (1 - (real)d / m), g = 1 - w;
        F[FLW][c] *= g;
        if (data) {
            static const int to[5] = { RP, FLU, FLV, TP, Q0 }; const long a = A * k + (long)j * nx + i;
            for (int n = 0; n < 5; n++) { const real x = two ? tgt[0][n][a] + al * (tgt[1][n][a] - tgt[0][n][a]) : tgt[0][n][a]; F[to[n]][c] += w * (x - F[to[n]][c]); }
            for (int n = 1; n < nq; n++) F[Q0 + n][c] += w * ((iC && n == iC + 3 ? (real)(par[P_O3] * 1e-9 / 0.02897) * Rb[k] : 0) - F[Q0 + n][c]);
            continue;
        }
        F[TP][c] *= g; F[RP][c] *= g;
        F[FLU][c] += w * (Ub[k] * Rb[k] - F[FLU][c]); F[FLV][c] += w * (Vb[k] * Rb[k] - F[FLV][c]);
        for (int n = 0; n < nq; n++) F[Q0 + n][c] += w * ((n == 0 ? Qb[k] * Rb[k] : iC && n == iC + 3 ? (real)(par[P_O3] * 1e-9 / 0.02897) * Rb[k] : 0) - F[Q0 + n][c]);
    }
    for (int k = z0; k < nz; k++) { const double s = sin(0.5 * M_PI * (k * dz - (nz * dz - 4000)) / 4000); const real g = 1 / (1 + (real)(s > 0 ? s * s * dt / 60 : 0)); FORJ { real *W = ROW(F[FLW], k, j); FORI W[i] *= g; } }
}

static void physics(void)
{
    edges();
    for (int f = 0; f < Q0 + nq; f++) fill(F[f], nz + (f == FLW));
    surface();
    if (on(P_COOL)) cooling();
    microphysics();
    if (iE) { const int every = MAX((int)(15 / dt), 1); if (step_no % every == 0) lightning(); }
    if (iC) chemistry();
    for (int f = 0; f < Q0 + nq; f++) fill(F[f], nz + (f == FLW));
}
API real *nw_map(int i) { return i == 0 ? rain : map_[i]; }
#ifndef __wasm__
API void nw_only(int what) { if (what == 0) microphysics(); else if (what == 1) surface(); else if (what == 2) chemistry(); else if (what == 3) lightning(); else cooling(); step_no++; }   /* for the tests */
#endif
/* continue an earlier run: the caller has put the fields back with nw_field and nw_map */
API void nw_resume(double steps) { step_no = (long)steps; for (int f = 0; f < Q0 + nq; f++) fill(F[f], nz + (f == FLW)); }
