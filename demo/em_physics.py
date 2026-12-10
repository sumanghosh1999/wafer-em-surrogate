"""EM physics of the project, used by the demo: verbatim copies of the notebook cells of Sections 0.2, 2.1, 2.2,
3.2, 3.3, 4.1 and 4.2 (only init_library wraps the library arrays of Section 4.2 in a function). Keep in sync with the notebook."""
import numpy as np
from scipy import ndimage
from scipy.special import ndtr

# ---- Section 0.2 · configuration
CFG = dict(seed=0,
           n_per_defect=None,         # keep every usable labelled defect wafer (balanced by the same number of clean wafers)
           dies_per_wafer=12,         # passing dies sampled per wafer
           rho_full=0.5,              # neighbourhood failing-die density that counts as a full excursion (severity s = 1)
           sev_levels=17,             # simulated severity levels per signature: 0, 1/16, ..., 1
           grid_nm=0.5, rays=1000,    # ViennaPS grid spacing [nm] and Monte-Carlo rays per surface point
           map_px=64, seq_len=64,     # wafer-map tensor size and points per interface sequence
           val_frac=0.15, test_frac=0.15,
           batch=512, width=128)      # surrogate training batch size and embedding width
CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full"]

# ---- Section 2.1 · lookup matrix
PARAMS = ["barrier_thk", "barrier_stick", "via_cd_shrink", "fill_stick", "dishing", "dEa_cap"]
NOMINAL = dict(barrier_thk=3.0,     # PVD TaN/Ta barrier, field thickness [nm]
               barrier_stick=0.55,  # barrier sticking probability (higher = less conformal)
               via_cd_shrink=0.0,   # via bottom-CD loss from litho / etch drift [nm]
               fill_stick=0.01,     # Cu fill sticking probability (higher = pinch-off -> seam voids)
               dishing=0.0,         # CMP over-polish of the line [nm]
               dEa_cap=0.0)         # shift of Cu/cap interface diffusion activation energy [eV]
# rows = wafer-level failure signature, columns = full-severity process excursion added to NOMINAL
LOOKUP = np.array([
    # d_thk   d_stick  CD     d_fill  dish   dEa
    [-0.20,   0.03,    0.5,   0.010,  0.5,   0.000],   # none      : natural process spread only
    [-1.00,   0.10,    0.0,   0.100,  0.0,   0.000],   # Center    : centre-low PVD / plating non-uniformity
    [-0.40,   0.05,    2.0,   0.180,  0.0,   0.000],   # Donut     : annular plating / anneal non-uniformity
    [-0.80,   0.20,    4.0,   0.050,  2.0,   0.000],   # Edge-Loc  : local edge etch drift, PVD shadowing
    [-1.40,   0.35,    5.0,   0.080,  3.0,  -0.020],   # Edge-Ring : edge etch-rate drift + PVD edge shadowing
    [-0.30,   0.00,    1.0,   0.220,  0.0,  -0.010],   # Loc       : local particles -> fill defects
    [-0.30,   0.05,    1.0,   0.060,  1.0,  -0.010],   # Random    : random particles
    [ 0.00,   0.00,    0.0,   0.020,  9.0,  -0.070],   # Scratch   : CMP scratch -> dishing, damaged cap interface
    [-1.60,   0.40,    6.0,   0.250,  8.0,  -0.060],   # Near-full : gross tool excursion
])

def process_params(ci, s):
    """Deterministic map (signature class, local severity in [0,1]) -> physical process parameters."""
    return {k: NOMINAL[k] + s * LOOKUP[ci, j] for j, k in enumerate(PARAMS)}

# ---- Section 2.2 · local severity
def local_fail_density(wm):
    """Neighbourhood failing-die fraction (Gaussian window ~5 % of the wafer diameter)."""
    sg = max(1.0, 0.05 * max(wm.shape))
    num = ndimage.gaussian_filter((wm == 2).astype(float), sg, mode="constant")
    den = ndimage.gaussian_filter((wm > 0).astype(float), sg, mode="constant")
    return num / np.maximum(den, 1e-6)

def severity_map(wm):
    return np.clip(local_fail_density(wm) / CFG["rho_full"], 0.0, 1.0)

def resize_map(wm, P):
    ii = ((np.arange(P) + 0.5) * wm.shape[0] / P).astype(int)
    jj = ((np.arange(P) + 0.5) * wm.shape[1] / P).astype(int)
    return wm[np.ix_(ii, jj)]

def sample_dies(wm, k, rng):
    """Passing dies only (they are the ones that ship): half drawn preferentially from bad
    neighbourhoods, half uniformly, so both ends of the GDBN spectrum are represented."""
    sev = severity_map(wm)
    pas = np.argwhere(wm == 1)
    w = sev[pas[:, 0], pas[:, 1]] ** 2 + 1e-6
    k = min(k, len(pas))
    a = rng.choice(len(pas), k // 2, replace=False, p=w / w.sum())
    rest = np.setdiff1d(np.arange(len(pas)), a)
    b = rng.choice(rest, k - k // 2, replace=False)
    sel = pas[np.concatenate([a, b])]
    return sel, sev[sel[:, 0], sel[:, 1]]

# ---- Section 3.2 · physical constants of the field solver
PHYS = dict(T_sub=378.15,       # substrate / use temperature [K] (105 C)
            j_op=2.0e10,        # use-condition current density in the nominal line [A/m2] (2 MA/cm2)
            rho_cu0=5.0e-8,     # Cu resistivity at T_sub incl. size effect at ~20 nm CD [Ohm m]
            tcr_cu=2.5e-3,      # thin-film Cu TCR [1/K]
            rho_bar=2.5e-6,     # TaN/Ta barrier resistivity [Ohm m]
            lorenz=2.44e-8,     # Wiedemann-Franz: k_Cu = L T / rho
            k_bar=4.0, k_ild=0.30, k_cap=0.9, k_void=0.026,     # thermal conductivities [W/m/K]
            h_sub=2.0e5,        # effective heat-transfer coefficient through the stack to the substrate [W/m2/K]
            t_line_nom=33.0e-9) # nominal Cu thickness of the M2 line [m]

# ---- Section 3.3 · severity levels of the simulation library
SEV_GRID = np.linspace(0.0, 1.0, CFG["sev_levels"])          # simulated severity levels 0, 1/16, ..., 1

# ---- Section 4.1 · Korhonen solver, critical stress and risk score
KB, QE, YEAR = 1.380649e-23, 1.602176634e-19, 365.25 * 86400.0
EM = dict(L=100e-6,           # via-to-via line length [m]
          Ea=0.90,            # Cu / dielectric-cap interface diffusion activation energy [eV]
          D0=5.2e-7,          # interface diffusivity prefactor [m2/s] (calibrated: flaw-free line nucleates at ~28 yr)
          delta=0.5e-9,       # interface width [m]
          Zstar=1.0,          # effective charge number
          B=28e9,             # effective bulk modulus of Cu confined in low-k [Pa]
          Omega=1.182e-29,    # atomic volume [m3]
          sigma_crit0=400e6,  # critical stress for void nucleation at a sound interface [Pa]
          gamma=1.0,          # effective interface energy for flaw-limited nucleation [J/m2]
          t_life=10 * YEAR,   # 10-year operational horizon
          s_ln=0.5,           # lognormal shape parameter of EM failure times
          t_min=1e3, t_max=1e10, n_t=240, t_probe=30 * 86400.0)
SIG_REF = EM["sigma_crit0"]

def make_grid(xs_seg, L, n_far=70, n_an=36):
    """FEM-resolved cathode segment (4 nm) + geometrically stretched far field + refined anode end."""
    step = max(1, int(round(4e-9 / (xs_seg[1] - xs_seg[0])))); seg = xs_seg[::step]
    far = seg[-1] + np.cumsum((seg[-1] - seg[-2]) * 1.085 ** np.arange(1, 400)); far = far[far < 0.55 * L][:n_far]
    an = L - np.concatenate([[0.0], np.cumsum(20e-9 * 1.25 ** np.arange(n_an))])[::-1]; an = an[an > far[-1] * 1.05]
    return np.concatenate([seg, far, np.geomspace(far[-1], an[0], 14)[1:-1], an]), step, len(seg)

def critical_stress(void_radius_nm, t_bar_side_nm):
    """Flaw-limited nucleation stress: Laplace limit 2*gamma/R for a pre-existing fill void, times an
    adhesion penalty when the side-wall barrier is starved relative to the nominal process."""
    r = np.maximum(np.asarray(void_radius_nm, float), 1e-6) * 1e-9
    s = np.minimum(EM["sigma_crit0"], 2 * EM["gamma"] / r)
    return s * np.clip(np.asarray(t_bar_side_nm) / LIB[(0, 0)]["met"]["barrier_side_mean"], 0.4, 1.0)

def crossing_time(u, t):
    """First time u(t) >= 1 per row (log-time interpolation); inf if never."""
    ge = u >= 1.0; idx = ge.argmax(1); hit = ge.any(1)
    i0 = np.maximum(idx - 1, 0); r = np.arange(len(u))
    f = np.clip((1.0 - u[r, i0]) / np.maximum(u[r, idx] - u[r, i0], 1e-12), 0, 1)
    lt = np.log(np.maximum(t[i0], 1e-30)) + f * (np.log(t[idx]) - np.log(np.maximum(t[i0], 1e-30)))
    tn = np.where((idx == 0) | (t[i0] <= 0), t[idx], np.exp(lt))
    return np.where(hit, tn, np.inf)

def risk_score(t_nuc):
    """Bounded EM Risk Score in [0,1]: lognormal probability that a void nucleates within the 10-year
    horizon, given the deterministic (median) nucleation time from the Korhonen solution."""
    with np.errstate(divide="ignore"):
        return ndtr((np.log(EM["t_life"]) - np.log(t_nuc)) / EM["s_ln"])

def solve_korhonen(x, J, T, h, rho, dEa, sig_crit, store_t=None, store_x=None):
    """d(sigma)/dt = d/dx[ kappa (d(sigma)/dx + G) ],  kappa = Da B Omega / kT,  G = e Z* rho j / Omega,
    blocking (zero-flux) boundaries. Backward Euler on a non-uniform finite-volume grid, batched over dies."""
    N, nx = J.shape
    Da = EM["D0"] * (EM["delta"] / h) * np.exp(-(EM["Ea"] + dEa[:, None]) * QE / (KB * T))
    kap = Da * EM["B"] * EM["Omega"] / (KB * T); G = QE * EM["Zstar"] * rho * J / EM["Omega"]
    dx = np.diff(x); kf = 2 * kap[:, 1:] * kap[:, :-1] / (kap[:, 1:] + kap[:, :-1]); Gf = 0.5 * (G[:, 1:] + G[:, :-1])
    vol = np.zeros(nx); vol[:-1] += dx / 2; vol[1:] += dx / 2
    lo = np.zeros((N, nx)); up = np.zeros((N, nx)); src = np.zeros((N, nx))
    lo[:, 1:] = kf / dx / vol[1:]; up[:, :-1] = kf / dx / vol[:-1]
    src[:, :-1] += kf * Gf / vol[:-1]; src[:, 1:] -= kf * Gf / vol[1:]       # tension builds at the cathode (x = 0)
    t = np.concatenate([[0.0], np.geomspace(EM["t_min"], EM["t_max"], EM["n_t"])])
    sig = np.zeros((N, nx)); smax = np.zeros((N, len(t)))
    out = np.zeros((N, len(store_t), len(store_x)), dtype=np.float32) if store_t is not None else None
    cp = np.zeros((N, nx)); dp = np.zeros((N, nx))
    for n in range(1, len(t)):
        dt = t[n] - t[n - 1]; a, c = -dt * lo, -dt * up; b = 1.0 + dt * (lo + up); r = sig + dt * src
        cp[:, 0] = c[:, 0] / b[:, 0]; dp[:, 0] = r[:, 0] / b[:, 0]             # batched Thomas algorithm
        for i in range(1, nx):
            m = b[:, i] - a[:, i] * cp[:, i - 1]
            cp[:, i] = c[:, i] / m; dp[:, i] = (r[:, i] - a[:, i] * dp[:, i - 1]) / m
        sig[:, -1] = dp[:, -1]
        for i in range(nx - 2, -1, -1):
            sig[:, i] = dp[:, i] - cp[:, i] * sig[:, i + 1]
        smax[:, n] = sig.max(1)
        if out is not None and n in store_t:
            out[:, list(store_t).index(n)] = sig[:, store_x]
    t_nuc = crossing_time(smax / sig_crit[:, None], t)
    return dict(t=t, smax=smax, sigma=out, t_nuc=t_nuc, risk=risk_score(t_nuc), kappa_far=kap[:, -1], G_far=G[:, -1])

# ---- Section 4.2 · die-level labelling
LIB = None

def init_library(lib):
    """Builds the library arrays of Section 4.2 from the simulation library LIB[(class, severity level)]."""
    global LIB, _nl, _xs, XK, _step, NSEG, _arr, LJ, LT, LH, _met, LRV, LTB, LRS, T_IDX, X_IDX, T_ALL, I_PROBE
    LIB = lib
    # ---- library arrays for deterministic interpolation in severity
    _nl = len(SEV_GRID); _xs = LIB[(0, 0)]["xs"]
    XK, _step, NSEG = make_grid(_xs, EM["L"])
    _arr = lambda k: np.array([[LIB[(ci, li)][k][::_step] for li in range(_nl)] for ci in range(len(CLASSES))])
    LJ, LT, LH = _arr("J"), _arr("T"), _arr("h")
    _met = lambda k: np.array([[LIB[(ci, li)]["met"][k] for li in range(_nl)] for ci in range(len(CLASSES))])
    LRV, LTB = _met("void_radius"), _met("barrier_side_mean")
    LRS = np.array([[LIB[(ci, li)]["R_seg"] for li in range(_nl)] for ci in range(len(CLASSES))])
    T_IDX = np.unique(np.linspace(1, EM["n_t"], 32).astype(int)); X_IDX = np.unique(np.linspace(0, len(XK) - 1, 48).astype(int))
    T_ALL = np.concatenate([[0.0], np.geomspace(EM["t_min"], EM["t_max"], EM["n_t"])])
    I_PROBE = int(np.argmin(np.abs(T_ALL - EM["t_probe"])))

def physics_labels(cls, sev, store=True, chunk=8192, dEa_extra=None, crit_mult=None):
    """Ground truth for dies with signature class cls and local severity sev (arrays)."""
    cls, sev = np.asarray(cls), np.asarray(sev, float)
    f = sev * (_nl - 1); l0 = np.minimum(f.astype(int), _nl - 2); w = (f - l0)
    lerp = lambda A: A[cls, l0] * (1 - w.reshape(-1, *[1] * (A.ndim - 2))) + A[cls, l0 + 1] * w.reshape(-1, *[1] * (A.ndim - 2))
    Jseg, Tseg, hseg = lerp(LJ), lerp(LT), lerp(LH)
    emb = lambda S: np.concatenate([S, np.repeat(S[:, -1:], len(XK) - NSEG, 1)], 1)   # uniform far field
    J, T, h = emb(Jseg), emb(Tseg), emb(hseg)
    rho = PHYS["rho_cu0"] * (1 + PHYS["tcr_cu"] * (T - PHYS["T_sub"]))
    dEa = sev * LOOKUP[cls, PARAMS.index("dEa_cap")] + (0.0 if dEa_extra is None else np.asarray(dEa_extra))   # optional per-die scatter (Section 4.5)
    sc = critical_stress(lerp(LRV), lerp(LTB)) * (1.0 if crit_mult is None else np.asarray(crit_mult))
    st = sorted(set(T_IDX) | {I_PROBE})
    res = [solve_korhonen(XK, J[i:i + chunk], T[i:i + chunk], h[i:i + chunk], rho[i:i + chunk], dEa[i:i + chunk],
                          sc[i:i + chunk], st, np.arange(len(XK)) if store else np.arange(NSEG)) for i in range(0, len(cls), chunk)]
    sig = np.concatenate([r["sigma"] for r in res]); ip = st.index(I_PROBE)
    q = np.linspace(0, NSEG - 1, CFG["seq_len"]); rs = lambda S: np.stack([np.interp(q, np.arange(NSEG), s_) for s_ in S])
    seq = np.stack([rs(Jseg) / PHYS["j_op"], (rs(Tseg) - PHYS["T_sub"]) / 10.0,
                    rs(sig[:, ip, :NSEG]) / sc[:, None]], -1).astype(np.float32)          # (N, 64, 3)
    R_tot = lerp(LRS) + rho[:, -1] * (EM["L"] - XK[NSEG - 1]) / h[:, -1]                # Day-0 resistance per unit depth
    out = dict(seq=seq, t_nuc=np.concatenate([r["t_nuc"] for r in res]), risk=np.concatenate([r["risk"] for r in res]),
               sig_crit=sc, smax=np.concatenate([r["smax"] for r in res]), R_tot=R_tot, J_far=J[:, -1], T_far=T[:, -1])
    if store:
        keep = [st.index(i) for i in T_IDX]
        out["field"] = sig[:, keep][:, :, X_IDX] / SIG_REF                               # (N, 32, 48) for the neural operator
        if len(cls) <= 64:
            out["sigma_full"], out["st"] = sig, st
    return out
