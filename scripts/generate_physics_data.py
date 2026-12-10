#!/usr/bin/env python3
"""
generate_physics_data.py - regenerates the cached physics data used by the project notebook
"Closing the Visibility Gap: physics-informed deep learning for die-level interconnect EM risk" (ECE 8803 AI4Semiconductor).

Stages (outputs go to <proj>/cache/):
  --stage subset        WM-811K -> balanced clean / defect subset      -> wm811k_subset_full.pkl                     (~1 min)
  --stage simulations   145 coupled ViennaPS + scikit-fem simulations  -> sims_full/c*_s*.pkl, sim_library_full.pkl  (~2-3 h, 8 cores)
  --stage labels        Korhonen EM labels of the 611,925 sampled dies -> labels_full.pkl (4.85 GB)                  (~45 min)
  --stage all           the three stages in order (default)

Options:
  --proj PATH   project folder containing archive.zip (WM-811K from Kaggle); default /content/drive/MyDrive/AI4Semi_Project
  --force       recompute outputs that already exist (the simulation stage is otherwise resumable per simulation)

Example (Colab, CPU High-RAM runtime, Google Drive mounted):
  !python /content/drive/MyDrive/AI4Semi_Project/scripts/generate_physics_data.py --stage all

Requirements: Python 3.10+, numpy, scipy, pandas, joblib, ViennaPS, scikit-fem (the last two are installed if missing).
The code is identical to Sections 1-4 of the notebook (plots and demos omitted), so the outputs match the cached files.
"""
import argparse, importlib, importlib.util, os, pickle, subprocess, sys, time, zipfile, warnings
for _pkg, _mod in [("ViennaPS", "viennaps"), ("scikit-fem", "skfem")]:
    if importlib.util.find_spec(_mod) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", _pkg], check=True)
import numpy as np, pandas as pd
from scipy import ndimage
from scipy.special import ndtr
from scipy.sparse.linalg import spsolve
warnings.filterwarnings("ignore")

_ap = argparse.ArgumentParser(description="Regenerate the cached physics data of the project notebook.")
_ap.add_argument("--stage", choices=["subset", "simulations", "labels", "all"], default="all")
_ap.add_argument("--proj", default="/content/drive/MyDrive/AI4Semi_Project")
_ap.add_argument("--force", action="store_true")
ARGS, _ = _ap.parse_known_args()

# ----------------------------------------------------------------------------- paths
PROJ         = ARGS.proj
WM811K_ZIP   = f"{PROJ}/archive.zip"
LSWMD_LOCAL  = "/content/LSWMD.pkl" if os.path.isdir("/content") else f"{PROJ}/LSWMD.pkl"
CACHE_DIR    = f"{PROJ}/cache"
SUBSET_CACHE = f"{CACHE_DIR}/wm811k_subset_full.pkl"
LIB_CACHE    = f"{CACHE_DIR}/sim_library_full.pkl"
LABELS_CACHE = f"{CACHE_DIR}/labels_full.pkl"
os.makedirs(CACHE_DIR, exist_ok=True)

# ----------------------------------------------------------------------------- configuration (notebook Section 0.2)
CFG = dict(seed=0, n_per_defect=None, dies_per_wafer=12, rho_full=0.5, sev_levels=17, grid_nm=0.5, rays=1000,
           map_px=64, seq_len=64, val_frac=0.15, test_frac=0.15, batch=512, width=128)
CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full"]

# ----------------------------------------------------------------------------- Section 1: WM-811K and the balanced subset
def load_wm811k(zip_path, local=LSWMD_LOCAL):
    if not os.path.exists(local):
        with zipfile.ZipFile(zip_path) as z:
            z.extract("LSWMD.pkl", os.path.dirname(local))
    try:
        df = pd.read_pickle(local)
    except Exception:                       # pickle written by a very old pandas
        import pandas.core.indexes as _ix
        sys.modules["pandas.indexes"] = _ix
        for _m in ("base", "range", "multi"):
            sys.modules[f"pandas.indexes.{_m}"] = importlib.import_module(f"pandas.core.indexes.{_m}")
        sys.modules["pandas.indexes.numeric"] = importlib.import_module("pandas.core.indexes.base")
        df = pd.read_pickle(local)
    lab = lambda v: (str(np.asarray(v).ravel()[0]) if np.asarray(v).size else "")
    df["label"] = df["failureType"].map(lab)
    return df

def balanced_subset(df, n_per_defect, min_px=20, min_pass=8, seed=0):
    """Equal numbers of clean ('none') and systematically compromised wafers; the compromised half
    is stratified over the 8 failure signatures so no single pattern dominates."""
    rng = np.random.default_rng(seed)
    ok = df["waferMap"].map(lambda m: min(m.shape) >= min_px and int((m == 1).sum()) >= min_pass)
    picks = []
    for c in CLASSES[1:]:
        idx = df.index[(df["label"] == c) & ok].to_numpy()
        n = len(idx) if n_per_defect is None else min(n_per_defect, len(idx))
        picks.append(rng.choice(idx, n, replace=False))
    n_def = sum(len(p) for p in picks)
    idx = df.index[(df["label"] == "none") & ok].to_numpy()
    picks.append(rng.choice(idx, min(n_def, len(idx)), replace=False))
    sel = df.loc[np.concatenate(picks)]
    return [dict(map=np.asarray(m, dtype=np.uint8), label=l, lot=str(lot), widx=int(w))
            for m, l, lot, w in zip(sel["waferMap"], sel["label"], sel["lotName"], sel["waferIndex"])]

# ----------------------------------------------------------------------------- Section 2: lookup matrix, severity, die sampling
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

def sample_all_dies(WAFERS):
    """Die sample of notebook Section 2.2 (seed 0): same order and values as in the notebook."""
    WLAB = np.array([CLASSES.index(w["label"]) for w in WAFERS])
    _rng = np.random.default_rng(CFG["seed"])
    P = CFG["map_px"]
    WMAP = np.stack([resize_map(w["map"], P) for w in WAFERS])            # (n_wafers, P, P) uint8
    d_w, d_rc, d_sev, d_rho = [], [], [], []
    for wi, w in enumerate(WAFERS):
        sel, sev = sample_dies(w["map"], CFG["dies_per_wafer"], _rng)
        d_w += [wi] * len(sel); d_sev += list(sev)
        d_rc += [((r + 0.5) / w["map"].shape[0], (c + 0.5) / w["map"].shape[1]) for r, c in sel]
    D_W, D_RC, D_SEV = np.array(d_w), np.array(d_rc, dtype=np.float32), np.array(d_sev)
    D_CLS = WLAB[D_W]
    return WLAB, D_W, D_SEV, D_CLS

# ----------------------------------------------------------------------------- Section 3: ViennaPS topography and scikit-fem fields
import viennaps as ps, viennals as vls
ps.setDimension(2)
ps.Logger.setLogLevel(ps.LogLevel.ERROR)

GAS, ILD, CU, BARRIER, CAP, VOID = 0, 1, 2, 3, 4, 5
MAT_NAMES = ["gas", "low-k ILD", "Cu", "TaN barrier", "SiCN cap", "void"]
# Longitudinal cut of a dual-damascene M1 - via - M2 segment at the cathode end of the line. Units: nm
GEOM = dict(grid=CFG["grid_nm"], W=320.0, h_line=36.0, h_via=36.0, w_via=16.0, via_taper_deg=8.0,
            x_line0=-140.0, x_via=-118.0, h_m1=24.0, t_cap=6.0, t_ild_top=40.0, t_ild_bot=30.0)

def _surface_segments(lset):
    m = vls.Mesh(); vls.ToSurfaceMesh(lset, m).apply()
    nodes = np.asarray(m.getNodes(), dtype=float)[:, :2]; lines = np.asarray(m.getLines(), dtype=int)
    return nodes[lines] if len(lines) else np.zeros((0, 2, 2))

def _inside(segs, xc, yc):
    """Even-odd rule: a point is inside a level set if an upward ray crosses its surface an odd number of times."""
    cnt = np.zeros((len(yc), len(xc)), dtype=np.int32)
    x1, y1, x2, y2 = segs[:, 0, 0], segs[:, 0, 1], segs[:, 1, 0], segs[:, 1, 1]
    lo, hi = np.minimum(x1, x2), np.maximum(x1, x2)
    for k in np.where(hi - lo > 1e-12)[0]:
        j0, j1 = np.searchsorted(xc, lo[k], "left"), np.searchsorted(xc, hi[k], "left")
        if j1 > j0:
            ys = y1[k] + (y2[k] - y1[k]) * (xc[j0:j1] - x1[k]) / (x2[k] - x1[k])
            cnt[:, j0:j1] += ys[None, :] > yc[:, None]
    return (cnt % 2) == 1

def simulate_topography(p, g=GEOM, rays=None, seed=7):
    """Barrier PVD -> Cu fill -> CMP for process parameters p. Returns the material raster and metrology."""
    rays = rays or CFG["rays"]; d = g["grid"]; half = g["W"] / 2
    z_m1_top = -(g["h_line"] + g["h_via"]); z_m1_bot = z_m1_top - g["h_m1"]; z_bot = z_m1_bot - g["t_ild_bot"]
    dom = ps.Domain(d, g["W"], g["h_line"] + g["h_via"] + 60.0, ps.BoundaryType.REFLECTIVE_BOUNDARY)
    ps.MakePlane(dom, z_m1_bot, ps.Material.SiO2).apply()                 # ILD under M1
    ps.MakePlane(dom, z_m1_top, ps.Material.Co, True).apply()             # M1 (separate id from the M2 Cu)
    ps.MakePlane(dom, 0.0, ps.Material.SiCOH, True).apply()               # inter-level low-k
    # dual-damascene etch: M2 trench + tapered via, by boolean subtraction
    box = vls.Domain(dom.getGrid())
    vls.MakeGeometry(box, vls.Box([g["x_line0"], -g["h_line"]], [half + 5 * d, 5 * d])).apply()
    dom.applyBooleanOperation(box, vls.BooleanOperationEnum.RELATIVE_COMPLEMENT)
    wv = max(g["w_via"] - p["via_cd_shrink"], 6.0)
    wt = wv + 2.0 * g["h_via"] * np.tan(np.deg2rad(g["via_taper_deg"]))
    via = vls.Domain(dom.getGrid())
    vls.MakeGeometry(via, vls.PointCloud([[g["x_via"] - wv / 2, z_m1_top], [g["x_via"] + wv / 2, z_m1_top],
                                          [g["x_via"] + wt / 2, -g["h_line"] + d], [g["x_via"] - wt / 2, -g["h_line"] + d]])).apply()
    dom.applyBooleanOperation(via, vls.BooleanOperationEnum.RELATIVE_COMPLEMENT)
    rt = ps.RayTracingParameters(); rt.raysPerPoint = int(rays); rt.useRandomSeeds = False; rt.rngSeed = seed
    adv = ps.AdvectionParameters(); adv.ignoreVoids = True
    def deposit(material, thickness, stick, exponent):
        dom.duplicateTopLevelSet(material)
        pr = ps.Process(dom, ps.SingleParticleProcess(rate=1.0, stickingProbability=float(stick),
                                                      sourceExponent=float(exponent)), float(thickness))
        pr.setParameters(rt); pr.setParameters(adv); pr.apply()
    deposit(ps.Material.TaN, p["barrier_thk"], p["barrier_stick"], 3.0)   # directional PVD barrier
    deposit(ps.Material.Cu, 1.5 * g["h_line"], p["fill_stick"], 1.0)      # Cu fill (pinch-off -> seam void)
    z_top = -float(p["dishing"])
    ps.Planarize(dom, z_top).apply()                                       # CMP

    # rasterise the layered level sets for the field solver
    x = np.arange(-half + d / 2, half, d); y = np.arange(z_bot + d / 2, g["t_cap"] + g["t_ild_top"], d)
    lsets = dom.getLevelSets()
    mat = np.full((len(y), len(x)), -1, dtype=np.int8)
    for lset, mid in zip(lsets, [ILD, CU, ILD, BARRIER, CU]):
        mat[(mat < 0) & _inside(_surface_segments(lset), x, y)] = mid
    Y = np.broadcast_to(y[:, None], mat.shape)
    mat[(mat < 0) & (Y < z_m1_bot)] = ILD
    mat[(mat < 0) & (Y < z_top)] = VOID                                    # enclosed and unfilled
    mat[(mat < 0) & (Y < z_top + g["t_cap"])] = CAP
    mat[mat < 0] = ILD

    # metrology
    X = np.broadcast_to(x[None, :], mat.shape)
    void_area = float((mat == VOID).sum() * d * d)
    rows_v = np.where((y > z_m1_top + 2) & (y < -g["h_line"] + 2))[0]
    cu_w = [((mat[r] == CU) & (np.abs(x - g["x_via"]) < wt / 2 + 2)).sum() * d for r in rows_v]
    seg_b, seg_u = _surface_segments(lsets[3]), _surface_segments(lsets[2])     # sub-grid barrier thickness
    xf = np.arange(g["x_via"] - wv / 2 + 2.0, g["x_via"] + wv / 2 - 2.0, 0.5); yf = np.arange(z_m1_top - 1.0, z_m1_top + 12.0, 0.1)
    t_bot = float(np.median((_inside(seg_b, xf, yf) & ~_inside(seg_u, xf, yf)).sum(0) * 0.1))
    yf2 = np.arange(z_m1_top + 8.0, -g["h_line"] - 6.0, 2.0); xf2 = np.arange(g["x_via"] - wt / 2 - 3.0, g["x_via"], 0.1)
    side = (_inside(seg_b, xf2, yf2) & ~_inside(seg_u, xf2, yf2)).sum(1) * 0.1 * np.cos(np.deg2rad(g["via_taper_deg"]))
    met = dict(barrier_bottom=t_bot, barrier_side_mean=float(side.mean()), barrier_side_min=float(side.min()),
               void_area=void_area, void_radius=float(np.sqrt(void_area / np.pi)),
               via_cu_min_width=float(min(cu_w)), via_cd=float(wv))
    # via-bottom barrier as exactly one raster row; its true thickness enters the solver as a series resistance
    jb = np.where(np.abs(x - g["x_via"]) < wv / 2)[0]; ib = int(np.where(y > z_m1_top)[0][0])
    blk = mat[ib:ib + int(round(4 / d)), jb[0]:jb[-1] + 1]; blk[blk == BARRIER] = CU
    if t_bot > 0.05:
        mat[ib, jb[0]:jb[-1] + 1] = BARRIER
    return dict(mat=mat, x=x, y=y, z_top=z_top, metrics=met, via_bottom_row=ib, via_cols=(int(jb[0]), int(jb[-1]) + 1))

from skfem import MeshQuad, Basis, FacetBasis, ElementQuad1, ElementQuad0, BilinearForm, LinearForm
from skfem.helpers import dot, grad

PHYS = dict(T_sub=378.15,       # substrate / use temperature [K] (105 C)
            j_op=2.0e10,        # use-condition current density in the nominal line [A/m2] (2 MA/cm2)
            rho_cu0=5.0e-8,     # Cu resistivity at T_sub incl. size effect at ~20 nm CD [Ohm m]
            tcr_cu=2.5e-3,      # thin-film Cu TCR [1/K]
            rho_bar=2.5e-6,     # TaN/Ta barrier resistivity [Ohm m]
            lorenz=2.44e-8,     # Wiedemann-Franz: k_Cu = L T / rho
            k_bar=4.0, k_ild=0.30, k_cap=0.9, k_void=0.026,     # thermal conductivities [W/m/K]
            h_sub=2.0e5,        # effective heat-transfer coefficient through the stack to the substrate [W/m2/K]
            t_line_nom=33.0e-9) # nominal Cu thickness of the M2 line [m]

@BilinearForm
def _lap(u, v, w): return w["c"] * dot(grad(u), grad(v))
@BilinearForm
def _mass(u, v, w): return u * v
@LinearForm
def _load(v, w): return w["q"] * v
@LinearForm
def _unit(v, w): return 1.0 * v

def solve_fields(topo, phys=PHYS, n_picard=2, keep_fields=False):
    """Steady-state electric currents  div(sigma grad V) = 0  coupled with Joule heating
    div(k grad T) + sigma |grad V|^2 = 0  (temperature-dependent Cu resistivity, Picard iteration)
    on the flawed geometry; constant-current drive. Returns 1-D J(x), T(x) along the top Cu/cap interface."""
    mat, x, y = topo["mat"], topo["x"], topo["y"]
    ny, nx = mat.shape; dn = x[1] - x[0]; d = dn * 1e-9
    xn = np.concatenate([x - dn / 2, [x[-1] + dn / 2]]) * 1e-9; yn = np.concatenate([y - dn / 2, [y[-1] + dn / 2]]) * 1e-9
    mesh = MeshQuad.init_tensor(xn, yn)
    cen = mesh.p[:, mesh.t].mean(1)
    ej = np.clip(np.round((cen[0] - xn[0]) / d - 0.5).astype(int), 0, nx - 1)
    ei = np.clip(np.round((cen[1] - yn[0]) / d - 0.5).astype(int), 0, ny - 1)
    basis = Basis(mesh, ElementQuad1()); basis0 = basis.with_element(ElementQuad0())
    node = np.zeros((ny + 1, nx + 1), dtype=int)
    node[np.round((mesh.p[1] - yn[0]) / d).astype(int), np.round((mesh.p[0] - xn[0]) / d).astype(int)] = np.arange(mesh.p.shape[1])

    cond = (mat == CU) | (mat == BARRIER)                                  # conducting network
    lab, _ = ndimage.label(cond)
    z_m1_top = -(GEOM["h_line"] + GEOM["h_via"])
    in_m1 = np.where((y < z_m1_top) & cond[:, 0])[0]                       # terminal 1: M1, left edge
    in_m2 = np.where((y > -GEOM["h_line"]) & cond[:, -1])[0]               # terminal 2: M2, right edge
    keep = lab == lab[in_m2[len(in_m2) // 2], -1]
    if not keep[in_m1[len(in_m1) // 2], 0]:
        raise RuntimeError("open circuit: the via does not connect M1 and M2")
    cond &= keep
    bar_scale = np.ones(mat.shape); tb = topo["metrics"]["barrier_bottom"]
    if tb > 0.05:
        bar_scale[topo["via_bottom_row"], topo["via_cols"][0]:topo["via_cols"][1]] = dn / tb

    T = np.full(mat.shape, phys["T_sub"])
    n1, n2 = node[in_m1[0]:in_m1[-1] + 2, 0], node[in_m2[0]:in_m2[-1] + 2, -1]
    D_el = np.concatenate([n1, n2])
    fb = FacetBasis(mesh, ElementQuad1(), facets=mesh.facets_satisfying(lambda q: np.abs(q[1] - yn[0]) < 1e-3 * d, boundaries_only=True))
    R_h = phys["h_sub"] * _mass.assemble(fb); b_h = phys["h_sub"] * phys["T_sub"] * _unit.assemble(fb)
    I_target = phys["j_op"] * phys["t_line_nom"]
    for _ in range(n_picard):
        rho_cu = phys["rho_cu0"] * (1 + phys["tcr_cu"] * (T - phys["T_sub"]))
        sig = (np.where(mat == CU, 1.0 / rho_cu, 0.0) + np.where(mat == BARRIER, bar_scale / phys["rho_bar"], 0.0)) * cond
        A = _lap.assemble(basis, c=basis0.interpolate(sig[ei, ej])).tocsr()
        used = np.unique(basis.element_dofs[:, cond[ei, ej]]); I_free = np.setdiff1d(used, D_el)
        V = np.zeros(mesh.p.shape[1]); V[n1] = 1.0
        V[I_free] = spsolve(A[I_free][:, I_free].tocsc(), -A[I_free][:, D_el] @ V[D_el])
        Vg = V[node]
        Ex = -(Vg[:-1, 1:] + Vg[1:, 1:] - Vg[:-1, :-1] - Vg[1:, :-1]) / (2 * d)
        Ey = -(Vg[1:, :-1] + Vg[1:, 1:] - Vg[:-1, :-1] - Vg[:-1, 1:]) / (2 * d)
        scale = I_target / abs(np.sum(sig[:, nx - 3] * Ex[:, nx - 3]) * d)   # rescale to the target current
        Ex, Ey, Vg = Ex * scale, Ey * scale, Vg * scale
        Jx, Jy = sig * Ex, sig * Ey; q = sig * (Ex ** 2 + Ey ** 2)
        k = np.select([mat == CU, mat == BARRIER, mat == CAP, mat == VOID],
                      [phys["lorenz"] * T / rho_cu, phys["k_bar"], phys["k_cap"], phys["k_void"]], phys["k_ild"])
        K = (_lap.assemble(basis, c=basis0.interpolate(k[ei, ej])) + R_h).tocsc()
        Tn = spsolve(K, _load.assemble(basis, q=basis0.interpolate(q[ei, ej])) + b_h)[node]
        T = 0.25 * (Tn[:-1, :-1] + Tn[1:, :-1] + Tn[:-1, 1:] + Tn[1:, 1:])
    xs = np.where(x > GEOM["x_line0"] + 6.0)[0]                             # top Cu / cap interface of M2
    top = np.array([np.where(mat[:, j] == CU)[0].max() for j in xs])
    nav = max(1, int(round(2 / dn)))
    out = dict(xs=(x[xs] - x[xs][0]) * 1e-9,
               J=np.array([np.mean(np.abs(Jx[t - nav + 1:t + 1, j])) for t, j in zip(top, xs)]),
               T=T[top, xs],
               h=np.array([(mat[y > -GEOM["h_line"] - 1][:, j] == CU).sum() for j in xs]) * d,
               R_seg=float(scale / I_target), J_max=float(np.hypot(Jx, Jy).max()), T_max=float(T.max()),
               heat_in=float(q.sum() * d * d), heat_out=float(phys["h_sub"] * (0.5 * (Tn[0, 1:] + Tn[0, :-1]) - phys["T_sub"]).sum() * d))
    if keep_fields:
        out["fields"] = dict(Jmag=np.hypot(Jx, Jy).astype(np.float32), T=T.astype(np.float32))
    return out

SEV_GRID = np.linspace(0.0, 1.0, CFG["sev_levels"])
def run_condition(ci, s, keep=False):
    p = process_params(ci, s)
    t0 = time.time(); topo = simulate_topography(p); t1 = time.time()
    f = solve_fields(topo, keep_fields=keep); t2 = time.time()
    e = dict(p=p, met=topo["metrics"], xs=f["xs"], J=f["J"], T=f["T"], h=f["h"], R_seg=f["R_seg"],
             J_max=f["J_max"], T_max=f["T_max"], t_topo=t1 - t0, t_fem=t2 - t1)
    if keep:
        e.update(mat=topo["mat"], x=topo["x"], y=topo["y"], fields=f["fields"])
    return e

SIM_DIR = f"{CACHE_DIR}/sims_full"          # one file per coupled simulation -> resumable after a disconnect
os.makedirs(SIM_DIR, exist_ok=True)
_last = len(SEV_GRID) - 1
TASKS = [(0, 0)] + [(ci, li) for ci in range(len(CLASSES)) for li in range(1, len(SEV_GRID))]
_sim_file = lambda ci, li: f"{SIM_DIR}/c{ci}_s{li}.pkl"

def _sim_job(ci, li, threads):
    """Runs in a fresh worker process (joblib/loky): same ViennaPS set-up as above, then one coupled run."""
    import viennaps as _ps
    _ps.setDimension(2); _ps.Logger.setLogLevel(_ps.LogLevel.ERROR)
    if hasattr(_ps, "setNumThreads"):
        _ps.setNumThreads(threads)
    try:
        return ci, li, run_condition(ci, SEV_GRID[li], keep=(li == _last or (ci, li) == (0, 0))), None
    except Exception as ex:
        return ci, li, None, repr(ex)

# ----------------------------------------------------------------------------- Section 4: Korhonen solver and risk score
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

# ----------------------------------------------------------------------------- stages
def stage_subset():
    if os.path.exists(SUBSET_CACHE) and not ARGS.force:
        print(f"[subset] {SUBSET_CACHE} exists - skipped (--force recomputes it)"); return
    t0 = time.time()
    df = load_wm811k(WM811K_ZIP)
    DATA_STATS = dict(total=len(df), labelled=int((df["label"] != "").sum()),
                      counts=df.loc[df["label"] != "", "label"].value_counts().to_dict())
    WAFERS = balanced_subset(df[df["label"] != ""], CFG["n_per_defect"], seed=CFG["seed"])
    pickle.dump((WAFERS, DATA_STATS), open(SUBSET_CACHE, "wb"))
    print(f"[subset] {len(WAFERS):,} wafers -> {SUBSET_CACHE} ({time.time() - t0:.0f} s)")

def stage_simulations():
    if os.path.exists(LIB_CACHE) and not ARGS.force:
        print(f"[simulations] {LIB_CACHE} exists - skipped (--force recomputes it)"); return
    if ARGS.force:
        for t in TASKS:
            if os.path.exists(_sim_file(*t)):
                os.remove(_sim_file(*t))
    todo = [t for t in TASKS if not os.path.exists(_sim_file(*t))]
    n_cpu = os.cpu_count(); n_thr = 2 if n_cpu >= 4 else 1; n_jobs = max(1, n_cpu // n_thr)
    print(f"{len(TASKS)} conditions, {len(TASKS) - len(todo)} already on Drive, running {len(todo)} "
          f"on {n_jobs} worker processes x {n_thr} threads ({n_cpu} CPUs)")
    failed, t0 = [], time.time()
    if todo:
        from joblib import Parallel, delayed, parallel_config
        with parallel_config(backend="loky", inner_max_num_threads=n_thr):
            for k, (ci, li, e, err) in enumerate(Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
                    delayed(_sim_job)(ci, li, n_thr) for ci, li in todo), 1):
                if err is None:
                    pickle.dump(e, open(_sim_file(ci, li), "wb"))
                else:
                    failed.append((CLASSES[ci], li, err))
                if k % 8 == 0 or k == len(todo) or err:
                    el = time.time() - t0
                    print(f"  {k}/{len(todo)} done, {el / 60:.1f} min elapsed, ~{el / k * (len(todo) - k) / 60:.0f} min left"
                          + (f" | FAILED {CLASSES[ci]} s{li}: {err}" if err else ""), flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} simulations failed: {failed}")
    nominal = pickle.load(open(_sim_file(0, 0), "rb"))
    LIB = {(ci, 0): nominal for ci in range(len(CLASSES))}
    LIB.update({(ci, li): pickle.load(open(_sim_file(ci, li), "rb")) for ci, li in TASKS[1:]})
    pickle.dump(LIB, open(LIB_CACHE, "wb"))
    print(f"[simulations] {len(LIB)} conditions -> {LIB_CACHE}")

if __name__ == "__main__":
    stages = ["subset", "simulations", "labels"] if ARGS.stage == "all" else [ARGS.stage]
    if "subset" in stages:
        stage_subset()
    if "simulations" in stages:
        stage_simulations()
    if "labels" in stages:
        if os.path.exists(LABELS_CACHE) and not ARGS.force:
            print(f"[labels] {LABELS_CACHE} exists - skipped (--force recomputes it)")
        else:
            WAFERS, DATA_STATS = pickle.load(open(SUBSET_CACHE, "rb"))
            WLAB, D_W, D_SEV, D_CLS = sample_all_dies(WAFERS)
            LIB = pickle.load(open(LIB_CACHE, "rb"))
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
                dEa = sev * LOOKUP[cls, PARAMS.index("dEa_cap")] + (0.0 if dEa_extra is None else np.asarray(dEa_extra))   # optional per-die scatter (notebook Section 4.5)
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
            cls, sev, block = D_CLS, D_SEV, 40000
            key = dict(n=int(len(cls)), cls_sum=int(np.sum(cls)), sev_sum=round(float(np.sum(sev)), 6),
                       sev_levels=CFG["sev_levels"], grid_nm=CFG["grid_nm"], rays=CFG["rays"])
            parts, t0 = [], time.time()
            for i in range(0, len(cls), block):
                r = physics_labels(cls[i:i + block], sev[i:i + block])
                r.pop("sigma_full", None); r.pop("st", None)
                r = {k: (v.astype(np.float32) if v.dtype == np.float64 and v.ndim > 1 else v) for k, v in r.items()}
                parts.append(r)
                print(f"  Korhonen: {min(i + block, len(cls)):,} / {len(cls):,} dies, {time.time() - t0:.0f} s")
            lab = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            lab["key"] = key; lab["t_compute"] = time.time() - t0
            pickle.dump(lab, open(LABELS_CACHE, "wb"), protocol=4)
            print(f"saved {LABELS_CACHE} ({os.path.getsize(LABELS_CACHE) / 1e9:.2f} GB)")
