"""ViennaPS topography engine and scikit-fem field solver, used by the demo's live-simulation button: verbatim copies
of the notebook cells of Sections 3.1 and 3.2. Keep in sync with the notebook."""
import numpy as np
from scipy import ndimage
from scipy.sparse.linalg import spsolve
from em_physics import CFG, PHYS

# ---- Section 3.1 · topography engine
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

# ---- Section 3.2 · field solver
from skfem import MeshQuad, Basis, FacetBasis, ElementQuad1, ElementQuad0, BilinearForm, LinearForm
from skfem.helpers import dot, grad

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
