"""Interactive demo of "Closing the Visibility Gap": physics-informed EM risk screening of passing dies.

The demo runs on a CPU runtime. It uses the physics code and the surrogate architectures of the notebook
(em_physics.py, em_sim.py and em_models.py are verbatim copies of notebook cells) and a small data bundle
(demo_bundle.pkl, written by make_demo_bundle.py) instead of the 4.85 GB label file.

Launch from the notebook (Appendix B), or from a shell:
    python app.py --bundle <PROJ>/demo/demo_bundle.pkl --proj <PROJ> --share
"""
import os, sys, time, pickle, argparse, io

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np, pandas as pd
import torch
import gradio as gr
from matplotlib.figure import Figure
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.patches import Patch
import matplotlib.patheffects as pe
from matplotlib.ticker import FuncFormatter, LogLocator
from scipy import ndimage
from scipy.special import ndtr

import em_physics as ph
import em_models as md

# ------------------------------------------------------------------ constants
CLASSES = ph.CLASSES
YEAR = ph.YEAR
I_DEA = ph.PARAMS.index("dEa_cap")
LIVE_RES = {"fast: 1.0 nm grid, 200 rays (about 5 s)": (1.0, 200),               # live ViennaPS + FEM resolution
            "library resolution: 0.5 nm grid, 1000 rays (about 1 min)": (0.5, 1000)}
SPEC = 10.0                              # Day-0 resistance pass window [+/- %], as in Section 8.3
MODEL_SPECS = [                          # file slug, display name, constructor, sequence input
    ("cnn_lstm_fusion_map_seq", "CNN-LSTM fusion (map + seq)", lambda w: md.FusionCNNLSTM(w), "full"),
    ("cnn_only_wafer_map", "CNN only (wafer map)", lambda w: md.FusionCNNLSTM(w, use_seq=False), "full"),
    ("lstm_only_sequence", "LSTM only (sequence)", lambda w: md.FusionCNNLSTM(w, use_map=False), "full"),
    ("deeponet_map_seq", "DeepONet (map + seq)", lambda w: md.DeepONetEM(w), "full"),
    ("cnn_lstm_fusion_map_j_t", "CNN-LSTM fusion (map + J,T)", lambda w: md.FusionCNNLSTM(w), "jt"),
    ("lstm_only_j_t", "LSTM only (J,T)", lambda w: md.FusionCNNLSTM(w, use_map=False), "jt"),
]
MODEL_INPUTS = {"cnn_lstm_fusion_map_seq": "wafer map + J, T, early stress", "cnn_only_wafer_map": "wafer map only",
                "lstm_only_sequence": "J, T, early stress", "deeponet_map_seq": "wafer map + J, T, early stress",
                "cnn_lstm_fusion_map_j_t": "wafer map + J, T", "lstm_only_j_t": "J, T"}
PARAM_INFO = {"barrier_thk": ("barrier thickness (field)", "nm"), "barrier_stick": ("barrier sticking probability", ""),
              "via_cd_shrink": ("via bottom-CD loss", "nm"), "fill_stick": ("Cu fill sticking probability", ""),
              "dishing": ("CMP dishing", "nm"), "dEa_cap": ("cap-interface activation-energy shift", "eV")}
MET_KEYS = ["barrier_bottom", "barrier_side_mean", "barrier_side_min", "void_radius", "void_area", "via_cu_min_width", "via_cd"]

# colours: text ink for the physics reference, validated categorical slots for the rest
INK, MUTED = "#222222", "#8a8a85"
C_FUSION, C_MAP, C_DON = "#2a78d6", "#eb6834", "#1baf7a"
C_CAUGHT, C_MISSED, C_OVERKILL, C_SHIP, C_FAIL = "#2a78d6", "#e34948", "#eda100", "#d9d8d3", "#3d3d3a"
WAFER_CMAP = ListedColormap(["white", "#d9d8d3", C_FAIL])                 # off-wafer, passing, failing
MAT_CMAP = ListedColormap(["white", "#d9d9d9", "#d98b3a", "#2b6cb0", "#6b46c1", "black"])   # as in Section 3.4
_reds = __import__("matplotlib").colormaps["Reds"]
_blues = __import__("matplotlib").colormaps["Blues"]
RISK_CMAP = LinearSegmentedColormap.from_list("risk", _reds(np.linspace(0.12, 1.0, 256)))
SEV_CMAP = LinearSegmentedColormap.from_list("sev", _blues(np.linspace(0.12, 1.0, 256)))
BASE_CMAP = ListedColormap(["white", "white", C_FAIL])                     # under-layer of the die-value maps

# ------------------------------------------------------------------ state (filled by load)
B = {}          # demo bundle
WAF = {}        # wafer id -> wafer record
MODELS = {}     # slug -> model (CPU, eval mode)
TAB = {}        # interpolation tables of the simulation library


def load(bundle_path, proj=None):
    """Reads the bundle, builds the library arrays of Section 4.2 and loads the trained surrogates."""
    t0 = time.time()
    with open(bundle_path, "rb") as fh:
        B.update(pickle.load(fh))
    B["proj"] = proj
    ph.init_library(B["lib"])
    for k in ("XK", "T_ALL"):
        if not np.allclose(getattr(ph, k), B["meta"][k]):
            raise RuntimeError(f"{k} rebuilt from the simulation library differs from the notebook's hand-over file")
    for k in ("EM", "PHYS"):
        if getattr(ph, k) != B["meta"][k]:
            raise RuntimeError(f"{k} in em_physics.py differs from the notebook's hand-over file")
    WAF.update({w["wi"]: w for w in B["wafers"]})
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))          # physical cores: faster than all hyper-threads
    width = ph.CFG["width"]
    for slug, name, ctor, mode in MODEL_SPECS:
        m = ctor(width)
        m.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in B["models"][slug].items()})
        MODELS[slug] = m.eval()
    nl, lib = len(ph.SEV_GRID), B["lib"]
    TAB["met"] = {k: np.array([[lib[(ci, li)]["met"][k] for li in range(nl)] for ci in range(len(CLASSES))]) for k in MET_KEYS}
    for k in ("J_max", "T_max", "R_seg"):
        TAB[k] = np.array([[lib[(ci, li)][k] for li in range(nl)] for ci in range(len(CLASSES))])
    TAB["t_topo"] = float(np.mean([e["t_topo"] for e in lib.values()]))
    TAB["t_fem"] = float(np.mean([e["t_fem"] for e in lib.values()]))
    B["R0"] = float(ph.physics_labels(np.array([0]), np.array([0.0]), store=False)["R_tot"][0])
    w = B["wafers"][0]
    predict_dies(w, w["dies"]["rc"][:1], w["dies"]["seq"][:1])          # warm-up of every model
    print(f"demo loaded in {time.time() - t0:.1f} s: {len(WAF)} wafers, {sum(len(w['dies']['sev']) for w in WAF.values())} dies, "
          f"{len(MODELS)} models")


# ------------------------------------------------------------------ helpers: physics
def lerp_lib(ci, s, table):
    """Severity interpolation in the simulation library (same rule as physics_labels in Section 4.2)."""
    nl = len(ph.SEV_GRID); f = float(s) * (nl - 1); l0 = min(int(f), nl - 2); w = f - l0
    return table[ci, l0] * (1 - w) + table[ci, l0 + 1] * w


def lerp_profile(ci, s, key):
    nl = len(ph.SEV_GRID); f = float(s) * (nl - 1); l0 = min(int(f), nl - 2); w = f - l0
    a, b = B["lib"][(ci, l0)], B["lib"][(ci, l0 + 1)]
    return a["xs"], a[key] * (1 - w) + b[key] * w


def risk_from_tnuc(t_nuc, s_ln=None):
    s_ln = ph.EM["s_ln"] if s_ln is None else s_ln
    with np.errstate(divide="ignore"):
        return ndtr((np.log(ph.EM["t_life"]) - np.log(t_nuc)) / s_ln)


def zlog(t_nuc):
    return np.clip(np.log10(np.minimum(t_nuc, 1e13) / YEAR), -1.5, 2.5)


def years(t):
    t = float(t)
    return "never (beyond 300 yr)" if not np.isfinite(t) or t > 300 * YEAR else f"{t / YEAR:.2f} yr"


def delta_r(r_tot):
    return 100.0 * (np.asarray(r_tot) / B["R0"] - 1.0)


# ------------------------------------------------------------------ helpers: surrogates
TAU_ALL = None
XI_ALL = None


def query(tau, xi):
    tt, xx = np.meshgrid(tau, xi, indexing="ij")
    return torch.tensor(np.stack([tt.ravel(), xx.ravel()], 1), dtype=torch.float32)


def _grids():
    global TAU_ALL, XI_ALL
    if TAU_ALL is None:
        TAU_ALL = (np.log10(ph.T_ALL[1:]) - 3.0) / 7.0
        XI_ALL = np.linspace(0, 1, len(ph.XK))
    return TAU_ALL, XI_ALL


def norm_seq(seq, mode):
    s = (np.asarray(seq, np.float32) - B["seq_mu"]) / B["seq_sd"]
    t = torch.tensor(s, dtype=torch.float32)
    if mode == "jt":
        t[:, :, 2] = 0.0                  # stress channel at its training mean, as in Section 9.1
    return t


def wafer_tensor(w, n):
    wm = w["wmap"]
    return torch.tensor(np.stack([wm == 2, wm == 1]), dtype=torch.float32)[None].expand(n, -1, -1, -1)


@torch.no_grad()
def deeponet_eval(m, w2, rc, sq, tau=None, xi=None):
    """DeepONet stress field sigma(x, t)/sigma_ref on a (tau, xi) grid and the predicted critical stress."""
    ta, xa = _grids(); tau = ta if tau is None else tau; xi = xa if xi is None else xi
    b, crit = m.encode(md.map_tensor(w2, rc), rc, sq)
    f = (b @ m.trunk(query(tau, xi)).T + m.b0).view(len(rc), len(tau), len(xi))
    return f.numpy().astype(float), crit.numpy().astype(float)


@torch.no_grad()
def predict_dies(w, rc, seq, slugs=None, bs=1024):
    """Every surrogate (or the listed ones) on dies at positions rc of wafer w; seq is the raw physics sequence."""
    out = {}
    rc = np.asarray(rc, np.float32)
    for slug, name, ctor, mode in MODEL_SPECS:
        if slugs is not None and slug not in slugs:
            continue
        m = MODELS[slug]; t0 = time.perf_counter(); risk, z, extra = [], [], {}
        for i in range(0, len(rc), bs):
            r_t = torch.tensor(rc[i:i + bs]); sq = norm_seq(seq[i:i + bs], mode); w2 = wafer_tensor(w, len(r_t))
            if isinstance(m, md.DeepONetEM):
                f, crit = deeponet_eval(m, w2, r_t, sq)
                smax = f.max(2); tn = ph.crossing_time(smax / crit[:, None], ph.T_ALL[1:])
                risk.append(ph.risk_score(tn)); z.append(zlog(tn)); extra = dict(smax=smax, crit=crit)
            else:
                lg, zz = m(md.map_tensor(w2, r_t), r_t, sq)
                risk.append(torch.sigmoid(lg).numpy()); z.append(zz.numpy() + 0.5)
        out[slug] = dict(risk=np.concatenate(risk), z=np.concatenate(z), ms=1e3 * (time.perf_counter() - t0), **extra)
    return out


# ------------------------------------------------------------------ plotting helpers
def _fig(w, h, ncols=1, nrows=1, **kw):
    fig = Figure(figsize=(w, h), dpi=100, layout="constrained")
    axs = fig.subplots(nrows, ncols, squeeze=False, **kw)
    return fig, axs


def _clean(ax, grid=True):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if grid:
        ax.grid(True, lw=0.4, color="#e6e5e0")
        ax.set_axisbelow(True)


def _label(ax, x, y, txt, color="white"):
    ax.annotate(txt, (x, y), xytext=(4, 3), textcoords="offset points", fontsize=8, color=color, fontweight="bold",
                path_effects=[pe.withStroke(linewidth=2, foreground="black")])


def _die_map(wm, pas, values):
    """Values of the passing dies on the wafer grid (everything else masked)."""
    g = np.full(wm.shape, np.nan); g[pas[:, 0], pas[:, 1]] = values
    return np.ma.masked_invalid(g)


def _show_wafer(ax, wm, title):
    ax.imshow(wm, cmap=WAFER_CMAP, vmin=0, vmax=2, interpolation="nearest")
    ax.set_title(title, fontsize=10); ax.axis("off")


def _show_risk(ax, wm, grid, title, cmap=RISK_CMAP, vmax=1.0):
    """Passing dies coloured by value on top of the wafer (white off-wafer, dark failing dies)."""
    ax.imshow(wm, cmap=BASE_CMAP, vmin=0, vmax=2, interpolation="nearest")
    im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=10); ax.axis("off")
    return im


# ------------------------------------------------------------------ tab 1: overview
def overview_html():
    S, d = B["summary"], B["data"]

    def res(metric, model, fmt="{:.4f}"):
        try:
            return fmt.format(S["results"][metric][model])
        except (KeyError, TypeError):
            return "n/a"

    gap = S.get("visibility_gap", {})
    pct = 100.0 * gap.get("pass_day0", 0) / max(gap.get("high_risk_dies", 1), 1)
    g = S.get("gdbn", {}).get("10-yr survival, physics", {})
    gv = list(g.values()) if g else [float("nan")] * 3
    op = S.get("operator_error", {})
    sp = S.get("speed", {}).get("batched, per die [ms]", {})
    lat = S.get("studies", {}).get("single_die_latency_ms", {}).get("CNN-LSTM fusion (map+seq)", {})
    t_sim = S.get("sim_seconds_each", 0.0)
    steps = [
        ("WM-811K wafer maps", f"{d['wm811k_total']:,} production wafers; balanced subset of {d['wafers']:,} wafers from {d['lots']:,} lots",
         "Wafer explorer"),
        ("Lookup matrix", "failure signature + local severity s &rarr; process excursion (barrier, fill, via CD, dishing, cap interface)",
         "Die inspector"),
        ("ViennaPS", "barrier PVD &rarr; Cu fill &rarr; CMP topography of a via - line segment", "Die inspector, What-if"),
        ("scikit-fem", "current density and Joule heating on the flawed geometry", "Die inspector, What-if"),
        ("Korhonen PDE", "stress build-up &rarr; time to void nucleation &rarr; 10-year EM risk score", "Die inspector, What-if"),
        ("Surrogates", f"CNN-LSTM fusion and DeepONet trained on {d['dies']:,} physics-labelled passing dies", "Die inspector, Results"),
        ("Screening", "good dies in bad neighbourhoods; the Day-0 visibility gap", "Wafer screening"),
    ]
    ink, sub = "color:var(--body-text-color)", "color:var(--body-text-color-subdued)"
    box = ("background:var(--background-fill-secondary);border:1px solid var(--border-color-primary);border-radius:8px;"
           f"padding:10px 12px;{ink};")
    flow = "".join(
        f"<div style='{box}'><div style='font-size:11px;{sub}'>step {i + 1}{' &rarr;' if i < len(steps) - 1 else ''}</div>"
        f"<div style='font-weight:600;font-size:15px;margin:2px 0 4px;{ink}'>{t}</div>"
        f"<div style='font-size:12.5px;line-height:1.35;{ink}'>{x}</div>"
        f"<div style='font-size:11px;color:var(--color-accent);margin-top:6px'>see: {tab}</div></div>"
        for i, (t, x, tab) in enumerate(steps))
    cards = [
        (f"{d['dies']:,}", "passing dies labelled with physics", f"{d['split']['train']:,} / {d['split']['val']:,} / {d['split']['test']:,} train / val / test (split by wafer)"),
        (f"{t_sim:.1f} s", "per coupled ViennaPS + FEM simulation", f"{S.get('simulations', 145)} conditions; Korhonen adds {1e3 * B['meta']['KORHONEN_WALL_S'] / d['dies']:.1f} ms per die"),
        (f"{res('risk R2', 'CNN-LSTM fusion (map+seq)')} / {res('AUROC (risk>0.5)', 'CNN-LSTM fusion (map+seq)')}",
         "fusion surrogate: risk R&sup2; / AUROC", f"held-out wafers; wafer map only: {res('risk R2', 'CNN only (wafer map)')} / {res('AUROC (risk>0.5)', 'CNN only (wafer map)')}"),
        (f"{100 * op.get('train_grid', float('nan')):.2f} % / {100 * op.get('dense_grid', float('nan')):.2f} %",
         "DeepONet stress-field error", "training grid / dense grid never queried in training"),
        (f"{pct:.1f} %", "of high-risk dies pass the Day-0 resistance test",
         f"{gap.get('pass_day0', 0):,} of {gap.get('high_risk_dies', 0):,} dies with risk &gt; 0.5 are within &plusmn;10 %"),
        (f"{gv[0]:.3f} / {gv[-1]:.3f}", "10-year survival of passing dies", "good (s &lt; 0.1) / bad (s &ge; 0.4) neighbourhood"),
        (f"{sp.get('CNN-LSTM fusion (map+seq)', float('nan')):.4f} ms", "fusion surrogate per die, batched",
         f"on the notebook's GPU ({S.get('device', 'GPU')})"),
        (f"{lat.get('GPU CUDA graph [ms]', float('nan')):.3f} ms", "fusion surrogate, one die at a time",
         f"CUDA graph on the GPU; {lat.get('CPU TorchScript, 4 thread(s) [ms]', float('nan')):.2f} ms on 4 CPU threads (TorchScript)"),
    ]
    card = ("background:var(--block-background-fill);border:1px solid var(--border-color-primary);border-radius:8px;"
            f"padding:10px 12px;{ink};")
    grid = "".join(f"<div style='{card}'><div style='font-size:22px;font-weight:650;{ink}'>{v}</div>"
                   f"<div style='font-size:13px;margin-top:2px;{ink}'>{l}</div><div style='font-size:11.5px;margin-top:4px;{sub}'>{s}</div></div>"
                   for v, l, s in cards)
    return (f"<div style='font-family:system-ui,sans-serif'>"
            f"<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:8px;margin-bottom:14px'>{flow}</div>"
            f"<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:10px'>{grid}</div></div>")


OVERVIEW_MD = """
**The question.** A die passes every Day-0 electrical test, yet it sits in a neighbourhood of failing dies.
Does it carry a hidden electromigration (EM) risk, and can that risk be predicted in milliseconds instead of minutes of simulation?

**How the demo is organised.**
*Wafer explorer*: real WM-811K wafers and the local severity *s* of every passing die.
*Die inspector*: the full physics chain for one die (process &rarr; structure &rarr; fields &rarr; stress &rarr; risk), recomputed live, next to all six surrogates.
*What-if*: change the signature, the severity and the modelling assumptions; optionally run ViennaPS + FEM live.
*Wafer screening*: physics and surrogate risk maps of a whole held-out wafer, and a comparison with a simple geometric screening rule.
*Results* and *Reproduce*: the notebook's numbers and how to regenerate them.

All wafers in this demo are **held-out test wafers** that no surrogate saw during training.
"""


# ------------------------------------------------------------------ tab 2: wafer explorer
def wafer_label(w):
    n_pass = int((w["map"] == 1).sum())
    star = "featured · " if w["featured"] else ""
    return f"{star}wafer {w['wi']} · {w['lot']} · {n_pass} passing dies"


def wafer_choices(ci):
    ws = sorted((w for w in WAF.values() if w["cls"] == int(ci)), key=lambda w: (not w["featured"], w["wi"]))
    return [(wafer_label(w), w["wi"]) for w in ws]


def all_wafer_choices():
    out = []
    for ci in range(len(CLASSES)):
        out += [(f"{CLASSES[ci]} · {lab}", wi) for lab, wi in wafer_choices(ci)]
    return out


def die_choices(wi):
    d = WAF[int(wi)]["dies"]
    return [(f"die {k} · s = {d['sev'][k]:.2f} · physics risk {d['risk'][k]:.2f}", k) for k in range(len(d["sev"]))]


def fig_wafer(w):
    wm, d = w["map"], w["dies"]
    fig, axs = _fig(13, 4.4, 3)
    axs = axs[0]
    _show_wafer(axs[0], wm, f"Day-0 wafer map ({CLASSES[w['cls']]}): grey pass, black fail")
    sev = np.ma.masked_invalid(np.where(wm == 1, ph.severity_map(wm), np.nan))
    im = _show_risk(axs[1], wm, sev, "local severity s of the passing dies", cmap=SEV_CMAP)
    fig.colorbar(im, ax=axs[1], shrink=0.8, label="s (0 nominal, 1 full excursion)")
    r = d["rc"][:, 0] * wm.shape[0] - 0.5; c = d["rc"][:, 1] * wm.shape[1] - 0.5
    axs[1].scatter(c, r, s=70, facecolors="none", edgecolors="#eda100", linewidths=1.8)
    for k in range(len(r)):
        _label(axs[1], c[k], r[k], str(k))
    _show_wafer(axs[2], w["wmap"], "64 x 64 map tensor seen by the CNN")
    return fig


def die_table(w):
    d, wm = w["dies"], w["map"]
    rr = np.floor(d["rc"][:, 0] * wm.shape[0]).astype(int); cc = np.floor(d["rc"][:, 1] * wm.shape[1]).astype(int)
    return pd.DataFrame({"die": np.arange(len(rr)), "row": rr, "col": cc, "local severity s": np.round(d["sev"], 3),
                         "physics EM risk": np.round(d["risk"], 3),
                         "time to void nucleation [yr]": [round(min(t / YEAR, 999.0), 2) for t in d["t_nuc"]],
                         "Day-0 resistance shift [%]": np.round(delta_r(d["R_tot"]), 2)})


def explore(wi):
    w = WAF[int(wi)]
    n_pass = int((w["map"] == 1).sum()); n_fail = int((w["map"] == 2).sum())
    md_ = (f"**Wafer {w['wi']}** · signature **{CLASSES[w['cls']]}** · {w['lot']} (wafer {w['widx']} of the lot) · "
           f"{n_pass} passing and {n_fail} failing dies · held-out test wafer.  \n"
           f"The 12 numbered dies are the ones sampled for this wafer in Section 2.2 (half drawn preferentially from bad "
           f"neighbourhoods). Only passing dies are evaluated: they are the ones that ship.")
    ch = die_choices(wi)
    k0 = int(np.argmax(w["dies"]["risk"]))
    return fig_wafer(w), die_table(w), md_, gr.Dropdown(choices=ch, value=k0)


def on_class(ci):
    ch = wafer_choices(ci)
    wi = ch[0][1]
    return (gr.Dropdown(choices=ch, value=wi),) + explore(wi)


# ------------------------------------------------------------------ tab 3: die inspector
_STRUCT_CACHE = {}


def fig_structure(ci):
    if ci in _STRUCT_CACHE:
        return _STRUCT_CACHE[ci]
    last = len(ph.SEV_GRID) - 1
    rows = [("nominal process", (0, 0)), (f"{CLASSES[ci]} at full severity (s = 1)", (ci, last))]
    fig, axs = _fig(14, 5.6, 3, 2)
    for row, (name, key) in zip(axs, rows):
        e = B["lib"][key]; ext = [e["x"][0], e["x"][-1], e["y"][0], e["y"][-1]]
        row[0].imshow(e["mat"], origin="lower", extent=ext, cmap=MAT_CMAP, vmin=0, vmax=5, interpolation="nearest")
        row[0].set_title(f"{name}: geometry", fontsize=10)
        im = row[1].imshow(e["fields"]["Jmag"] / 1e10, origin="lower", extent=ext, cmap="inferno", vmin=0, vmax=8)
        fig.colorbar(im, ax=row[1], shrink=0.85, label="|J| [1e10 A/m²]"); row[1].set_title("current density |J|", fontsize=10)
        im = row[2].imshow(e["fields"]["T"] - ph.PHYS["T_sub"], origin="lower", extent=ext, cmap="hot")
        fig.colorbar(im, ax=row[2], shrink=0.85, label="T - T_sub [K]"); row[2].set_title("Joule self-heating", fontsize=10)
        for a in row:
            a.set_ylabel("z [nm]", fontsize=8); a.tick_params(labelsize=7); a.set_xlim(-160, 40)
    for a in axs[1]:
        a.set_xlabel("x along the line [nm] (via and cathode end)", fontsize=8)
    names = ["low-k ILD", "Cu", "TaN barrier", "SiCN cap", "void"]
    axs[1, 0].legend(handles=[Patch(color=MAT_CMAP(i + 1), label=n) for i, n in enumerate(names)], fontsize=7, ncol=5,
                     loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
    fig.suptitle(f"Simulation-library conditions that bracket this die: nominal process (top) and {CLASSES[ci]} at full "
                 f"severity (bottom); ViennaPS geometry, FEM current density and self-heating", fontsize=10)
    _STRUCT_CACHE[ci] = fig
    return fig


def fig_profiles(ci, s):
    fig, axs = _fig(14, 3.3, 3)
    axs = axs[0]
    last = len(ph.SEV_GRID) - 1
    spec = [("J", lambda v: v / ph.PHYS["j_op"], "J(x) / j_op"), ("T", lambda v: v - ph.PHYS["T_sub"], "T(x) - T_sub [K]"),
            ("h", lambda v: v * 1e9, "Cu line thickness h(x) [nm]")]
    for a, (key, fn, lab) in zip(axs, spec):
        xs, v = lerp_profile(0, 0.0, key); a.plot(xs * 1e9, fn(v), color=MUTED, lw=1.5, ls="--", label="nominal die")
        xs, v = lerp_profile(ci, 1.0, key); a.plot(xs * 1e9, fn(v), color="#c3c2b7", lw=1.5, label=f"{CLASSES[ci]}, s = 1")
        xs, v = lerp_profile(ci, s, key); a.plot(xs * 1e9, fn(v), color=C_FUSION, lw=2, label=f"this die, s = {s:.2f}")
        a.set(xlabel="x along the Cu / cap interface [nm]", ylabel=lab); _clean(a)
    axs[0].legend(fontsize=8, frameon=False)
    axs[1].set_title("FEM-resolved cathode segment of the line (interpolated in the simulation library)", fontsize=10)
    return fig


def fig_korhonen(lab, don, k_don=None):
    """Physics stress evolution of the die and the DeepONet prediction of the same field."""
    fig, axs = _fig(15, 3.8, 3)
    axs = axs[0]
    st = np.array(lab["st"]); sig = lab["sigma_full"][0]; xk = ph.XK * 1e9
    ts = [1 * 86400, 30 * 86400, YEAR, 3 * YEAR, 10 * YEAR, 30 * YEAR]
    shades = _blues(np.linspace(0.35, 1.0, len(ts)))
    for t, col in zip(ts, shades):
        j = int(np.argmin(np.abs(ph.T_ALL[st] - t)))
        lab_t = f"{ph.T_ALL[st[j]] / 86400:.0f} d" if ph.T_ALL[st[j]] < YEAR else f"{ph.T_ALL[st[j]] / YEAR:.2g} yr"
        axs[0].semilogx(xk[1:], sig[j, 1:] / 1e6, color=col, lw=1.6, label=lab_t)
    axs[0].axhline(lab["sig_crit"][0] / 1e6, color=INK, ls=":", lw=1, label="critical stress")
    axs[0].set(xlabel="x from the cathode via [nm] (log)", ylabel="hydrostatic stress [MPa]", title="Korhonen stress build-up (physics)")
    axs[0].legend(fontsize=7, ncol=2, frameon=False); _clean(axs[0])
    t = ph.T_ALL[1:] / YEAR
    axs[1].loglog(t, np.maximum(lab["smax"][0, 1:], 1) / 1e6, color=INK, lw=2, label="physics")
    axs[1].loglog(t, np.maximum(don["smax"][0] * ph.SIG_REF, 1) / 1e6, color=C_DON, lw=2, ls="--", label="DeepONet")
    axs[1].axhline(lab["sig_crit"][0] / 1e6, color=INK, ls=":", lw=1, label="critical stress (physics)")
    axs[1].axhline(don["crit"][0] * ph.SIG_REF / 1e6, color=C_DON, ls=":", lw=1, label="critical stress (DeepONet)")
    axs[1].axvline(10, color=MUTED, lw=0.8)
    if np.isfinite(lab["t_nuc"][0]) and lab["t_nuc"][0] < ph.T_ALL[-1]:
        axs[1].plot(lab["t_nuc"][0] / YEAR, lab["sig_crit"][0] / 1e6, "o", color=INK, ms=6)
    axs[1].set(xlabel="time [yr]", ylabel="peak tensile stress [MPa]", ylim=(5, 1500), title="peak stress vs time (line: 10-year horizon)")
    axs[1].legend(fontsize=7, frameon=False); _clean(axs[1])
    j10 = int(np.argmin(np.abs(ph.T_ALL[st] - ph.EM["t_life"])))
    axs[2].semilogx(xk[1:], sig[j10, 1:] / 1e6, color=INK, lw=2, label="physics")
    axs[2].semilogx(xk[1:], don["field_st"][0, j10, 1:] * ph.SIG_REF / 1e6, color=C_DON, lw=2, ls="--", label="DeepONet")
    axs[2].set(xlabel="x from the cathode via [nm] (log)", ylabel="stress at 10 yr [MPa]", title="stress field at 10 years: physics vs DeepONet")
    axs[2].legend(fontsize=8, frameon=False); _clean(axs[2])
    return fig


def fig_inputs(w, rc, seq):
    fig, axs = _fig(15, 3.1, 4)
    axs = axs[0]
    m = md.map_tensor(wafer_tensor(w, 1), torch.tensor(np.asarray(rc, np.float32)))[0].numpy()
    for a, im, t in zip(axs[:3], m, ["channel 1: failing dies", "channel 2: passing dies", "channel 3: die under evaluation"]):
        a.imshow(im, cmap="Greys", vmin=0, vmax=1, interpolation="nearest"); a.set_title(t, fontsize=10); a.axis("off")
    q = np.linspace(0, 1, seq.shape[1])
    for k, (lab, col) in enumerate(zip(["J(x) / j_op", "(T(x) - T_sub) / 10 K", "stress(x, 30 d) / critical stress"],
                                       [C_FUSION, C_MAP, C_DON])):
        axs[3].plot(q, seq[0, :, k], color=col, lw=1.8, label=lab)
    axs[3].set(xlabel="position along the FEM segment (64 points)", title="sequence branch input"); _clean(axs[3])
    axs[3].legend(fontsize=7, frameon=False)
    return fig


def inspect(wi, k):
    w = WAF[int(wi)]; d = w["dies"]; k = int(k); ci = int(w["cls"]); s = float(d["sev"][k])
    rc = d["rc"][k:k + 1]
    t0 = time.perf_counter()
    lab = ph.physics_labels(np.array([ci]), np.array([s]), store=True)
    t_phys = 1e3 * (time.perf_counter() - t0)
    predict_dies(w, rc, lab["seq"]); preds = predict_dies(w, rc, lab["seq"])      # timed on the second (warm) call
    m = MODELS["deeponet_map_seq"]; st = np.array(lab["st"]); ta, xa = _grids()
    f_st, _ = deeponet_eval(m, wafer_tensor(w, 1), torch.tensor(rc), norm_seq(lab["seq"], "full"), tau=ta[st - 1])
    don = dict(smax=preds["deeponet_map_seq"]["smax"], crit=preds["deeponet_map_seq"]["crit"], field_st=f_st)

    r_phys, z_phys = float(lab["risk"][0]), float(zlog(lab["t_nuc"])[0])
    rows = [dict(model="physics: Korhonen PDE (recomputed live)", inputs="process, structure, fields, stress",
                 **{"EM risk (10 yr)": f"{r_phys:.4f}", "log10 TTF [yr]": f"{z_phys:.3f}", "|Δ risk|": "reference",
                    "CPU time [ms]": f"{t_phys:.0f}"})]
    for slug, name, _, _ in MODEL_SPECS:
        p = preds[slug]
        rows.append(dict(model=name, inputs=MODEL_INPUTS[slug],
                         **{"EM risk (10 yr)": f"{float(p['risk'][0]):.4f}", "log10 TTF [yr]": f"{float(p['z'][0]):.3f}",
                            "|Δ risk|": f"{abs(float(p['risk'][0]) - r_phys):.4f}", "CPU time [ms]": f"{p['ms']:.1f}"}))
    table = pd.DataFrame(rows)

    pp, nom = ph.process_params(ci, s), ph.NOMINAL
    ptab = "| process parameter | nominal | this die |\n|---|---|---|\n" + "\n".join(
        f"| {PARAM_INFO[p][0]} {'[' + PARAM_INFO[p][1] + ']' if PARAM_INFO[p][1] else ''} | {nom[p]:.3f} | **{pp[p]:.3f}** |"
        for p in ph.PARAMS)
    met = {kk: float(lerp_lib(ci, s, TAB["met"][kk])) for kk in MET_KEYS}
    met0 = {kk: float(TAB["met"][kk][0, 0]) for kk in MET_KEYS}
    jmax = float(lerp_lib(ci, s, TAB["J_max"])) / ph.PHYS["j_op"]; jmax0 = float(TAB["J_max"][0, 0]) / ph.PHYS["j_op"]
    rseg = 100 * (float(lerp_lib(ci, s, TAB["R_seg"])) / float(TAB["R_seg"][0, 0]) - 1)
    mtab = ("| structure and fields | nominal | this die |\n|---|---|---|\n"
            f"| side-wall barrier, mean [nm] | {met0['barrier_side_mean']:.2f} | **{met['barrier_side_mean']:.2f}** |\n"
            f"| via-bottom barrier [nm] | {met0['barrier_bottom']:.2f} | **{met['barrier_bottom']:.2f}** |\n"
            f"| fill-void equivalent radius [nm] | {met0['void_radius']:.2f} | **{met['void_radius']:.2f}** |\n"
            f"| via bottom CD [nm] | {met0['via_cd']:.1f} | **{met['via_cd']:.1f}** |\n"
            f"| peak current density J_max / j_op | {jmax0:.2f} | **{jmax:.2f}** |\n"
            f"| via-segment resistance change [%] | 0.0 | **{rseg:+.1f}** |\n"
            f"| critical stress for void nucleation [MPa] | {ph.EM['sigma_crit0'] / 1e6:.0f} | **{lab['sig_crit'][0] / 1e6:.0f}** |")
    dr = float(delta_r(lab["R_tot"])[0])
    passes = abs(dr) < SPEC; risky = r_phys > 0.5
    verdict = ("**In the visibility gap:** the die passes the Day-0 resistance test but is likely to nucleate an EM void within 10 years."
               if passes and risky else
               "**Visible at Day 0:** the resistance shift already fails the test." if not passes else
               "**Low risk:** the die passes Day-0 and is expected to survive the 10-year horizon.")
    cached = abs(r_phys - float(d["risk"][k]))
    rr = int(np.floor(rc[0, 0] * w["map"].shape[0])); cc = int(np.floor(rc[0, 1] * w["map"].shape[1]))
    title = (f"### Wafer {w['wi']} ({CLASSES[ci]}, {w['lot']}) · die {k} at row {rr}, column {cc}\n"
             f"**Local severity s = {s:.3f}**: failing-die density of the neighbourhood (Gaussian window, ~5 % of the wafer "
             f"diameter) divided by {ph.CFG['rho_full']}, clipped to 1. The lookup matrix turns it into process parameters, "
             f"and the simulation library into structure and fields:")
    result = (f"**Physics result:** time to void nucleation **{years(lab['t_nuc'][0])}**, EM risk score **{r_phys:.3f}** "
              f"(probability of a void within 10 years, lognormal shape {ph.EM['s_ln']}). "
              f"Day-0 line resistance shift **{dr:+.2f} %** (pass window ±{SPEC:.0f} %).  \n{verdict}  \n"
              f"<span style='font-size:12px;opacity:0.75'>Live recomputation vs the notebook's cached label: |Δrisk| = {cached:.1e}. "
              f"The Korhonen solve took {t_phys:.0f} ms; the ViennaPS + FEM simulations behind it ({TAB['t_topo']:.0f} s + {TAB['t_fem']:.0f} s "
              f"per condition) are reused from the 145-condition library. Surrogate times are for this runtime's CPU.</span>")
    head = gr.Dropdown(choices=die_choices(wi), value=k)
    return (title, ptab, mtab, result, table, fig_structure(ci), fig_profiles(ci, s), fig_korhonen(lab, don),
            fig_inputs(w, rc, lab["seq"]), head)


def on_inspect_wafer(wi):
    k = int(np.argmax(WAF[int(wi)]["dies"]["risk"]))
    return inspect(wi, k)


def goto_inspector(wi, k):
    return (gr.Tabs(selected="inspect"), gr.Dropdown(value=int(wi))) + inspect(wi, k)


# ------------------------------------------------------------------ tab 4: what-if
def _scenario_labels(cls, sev, dEa_scale, crit_mult):
    cls = np.asarray(cls); sev = np.asarray(sev, float)
    extra = sev * ph.LOOKUP[cls, I_DEA] * (float(dEa_scale) - 1.0)
    return ph.physics_labels(cls, sev, store=False, dEa_extra=extra, crit_mult=np.full(len(cls), float(crit_mult)))


def whatif(ci, s, dEa_scale, crit_mult, s_ln, all_cls):
    ci, s = int(ci), float(s)
    S = np.linspace(0, 1, 41)
    nominal = abs(dEa_scale - 1) < 1e-9 and abs(crit_mult - 1) < 1e-9 and abs(s_ln - ph.EM["s_ln"]) < 1e-9
    if all_cls:
        cls = np.repeat(np.arange(len(CLASSES)), len(S)); sev = np.tile(S, len(CLASSES))
        base = ph.physics_labels(cls, sev, store=False); scen = base if nominal else _scenario_labels(cls, sev, dEa_scale, crit_mult)
        fig, axs = _fig(14, 7.2, 3, 3, sharex=True, sharey=True)
        for c, a in enumerate(axs.ravel()):
            sl = slice(c * len(S), (c + 1) * len(S))
            a.plot(S, risk_from_tnuc(base["t_nuc"][sl]), color=MUTED, lw=1.5, ls="--", label="notebook assumptions")
            a.plot(S, risk_from_tnuc(scen["t_nuc"][sl], s_ln), color=C_FUSION, lw=2, label="this scenario")
            a.set_title(CLASSES[c], fontsize=10, fontweight="bold" if c == ci else "normal"); _clean(a)
            if c == ci:
                a.axvline(s, color=INK, lw=0.8)
        for a in axs[-1]:
            a.set_xlabel("local severity s")
        for a in axs[:, 0]:
            a.set_ylabel("EM risk (10 yr)")
        axs[0, 0].legend(fontsize=7, frameon=False)
    else:
        cls = np.full(len(S), ci)
        base = ph.physics_labels(cls, S, store=False); scen = base if nominal else _scenario_labels(cls, S, dEa_scale, crit_mult)
        fig, axs = _fig(15, 4.0, 3)
        axs = axs[0]
        rb, rs = risk_from_tnuc(base["t_nuc"]), risk_from_tnuc(scen["t_nuc"], s_ln)
        axs[0].plot(S, rb, color=MUTED, lw=1.5, ls="--", label="notebook assumptions")
        axs[0].plot(S, rs, color=C_FUSION, lw=2.2, label="this scenario")
        axs[0].axhline(0.5, color=MUTED, lw=0.6)
        axs[0].set(xlabel="local severity s", ylabel="EM risk score (10-year void probability)", ylim=(-0.02, 1.02),
                   title=f"{CLASSES[ci]}: EM risk vs severity")
        axs[0].legend(fontsize=8, frameon=False)
        dR = delta_r(scen["R_tot"])
        axs[1].axhspan(-SPEC, SPEC, color="#1baf7a", alpha=0.10, lw=0)
        axs[1].plot(S, dR, color=INK, lw=2)
        hi = rs > 0.5
        axs[1].fill_between(S, -SPEC, SPEC, where=hi & (np.abs(dR) < SPEC), color=C_MISSED, alpha=0.12, lw=0,
                            label="risk > 0.5 but passes Day-0")
        axs[1].set(xlabel="local severity s", ylabel="Day-0 line resistance shift [%]", title="Day-0 resistance check (green: ±10 % window)",
                   ylim=(min(-SPEC * 1.5, dR.min() - 1), max(SPEC * 1.5, dR.max() + 1)))
        axs[1].legend(fontsize=8, frameon=False, loc="upper left")
        tb, ts_ = np.minimum(base["t_nuc"] / YEAR, 1e3), np.minimum(scen["t_nuc"] / YEAR, 1e3)
        axs[2].semilogy(S, tb, color=MUTED, lw=1.5, ls="--", label="notebook assumptions")
        axs[2].semilogy(S, ts_, color=C_FUSION, lw=2.2, label="this scenario")
        axs[2].axhline(10, color=INK, lw=0.8)
        axs[2].yaxis.set_minor_locator(LogLocator(subs=(2.0, 5.0)))
        for fmt in (axs[2].yaxis.set_major_formatter, axs[2].yaxis.set_minor_formatter):
            fmt(FuncFormatter(lambda v, _: f"{v:g}"))
        axs[2].set(xlabel="local severity s", ylabel="time to void nucleation [yr]", title="median nucleation time (line: 10 years)")
        axs[2].legend(fontsize=8, frameon=False)
        for a in axs:
            a.axvline(s, color=INK, lw=0.8, ls=":"); _clean(a)
    one = _scenario_labels([ci], [s], dEa_scale, crit_mult)
    r1 = float(risk_from_tnuc(one["t_nuc"], s_ln)[0]); dr1 = float(delta_r(one["R_tot"])[0])
    pp = ph.process_params(ci, s)
    gap = r1 > 0.5 and abs(dr1) < SPEC
    txt = (f"**{CLASSES[ci]}, s = {s:.2f}:** time to void nucleation **{years(one['t_nuc'][0])}**, EM risk **{r1:.3f}**, "
           f"Day-0 resistance shift **{dr1:+.2f} %** -> "
           + ("**passes Day-0 but is high-risk (visibility gap).**" if gap else
              "fails the Day-0 resistance check." if abs(dr1) >= SPEC else "passes Day-0 and is low-risk.")
           + f"  \nProcess at this severity: barrier {pp['barrier_thk']:.2f} nm (stick {pp['barrier_stick']:.2f}), "
           f"via CD loss {pp['via_cd_shrink']:.1f} nm, fill stick {pp['fill_stick']:.3f}, dishing {pp['dishing']:.1f} nm, "
           f"cap ΔEa {pp['dEa_cap'] * dEa_scale:+.3f} eV.  \n"
           f"Scenario: cap-interface damage x{dEa_scale:.2f}, critical stress x{crit_mult:.2f}, lognormal shape {s_ln:.2f} "
           f"(notebook: x1, x1, {ph.EM['s_ln']}). Section 9.3 of the notebook retrains nothing for this: it only relabels, as here.")
    return fig, txt


def korhonen_from_profiles(f, met, ci, s, dEa_scale, crit_mult):
    """Korhonen solve on the live J(x), T(x), h(x) profiles, with the same grid and embedding as physics_labels."""
    xk, ns = ph.XK, ph.NSEG
    seg = {k: np.interp(xk[:ns], f["xs"], f[k]) for k in ("J", "T", "h")}
    emb = lambda a: np.concatenate([a, np.repeat(a[-1:], len(xk) - ns)])[None]
    J, T, h = emb(seg["J"]), emb(seg["T"]), emb(seg["h"])
    rho = ph.PHYS["rho_cu0"] * (1 + ph.PHYS["tcr_cu"] * (T - ph.PHYS["T_sub"]))
    dEa = np.array([s * ph.LOOKUP[ci, I_DEA] * dEa_scale])
    sc = np.atleast_1d(ph.critical_stress(met["void_radius"], met["barrier_side_mean"])) * crit_mult
    return ph.solve_korhonen(xk, J, T, h, rho, dEa, sc), float(sc[0])


def live_sim(ci, s, dEa_scale, crit_mult, s_ln, res=None):
    ci, s = int(ci), float(s)
    grid, rays = LIVE_RES.get(res, next(iter(LIVE_RES.values())))
    try:
        import em_sim as sim
    except Exception as e:                                      # ViennaPS or scikit-fem missing
        return None, f"The live simulation needs ViennaPS and scikit-fem (`pip install ViennaPS scikit-fem`): {e}"
    p = ph.process_params(ci, s)
    t0 = time.time()
    topo = sim.simulate_topography(p, g=dict(sim.GEOM, grid=grid), rays=rays)
    t1 = time.time()
    try:
        f = sim.solve_fields(topo, keep_fields=True)
    except RuntimeError as e:
        return None, f"ViennaPS finished in {t1 - t0:.1f} s, but the field solve stopped: {e}"
    t2 = time.time()
    kor, sc = korhonen_from_profiles(f, topo["metrics"], ci, s, dEa_scale, crit_mult)
    t3 = time.time()
    lib = _scenario_labels([ci], [s], dEa_scale, crit_mult)
    r_live = float(risk_from_tnuc(kor["t_nuc"], s_ln)[0]); r_lib = float(risk_from_tnuc(lib["t_nuc"], s_ln)[0])

    fig, axs = _fig(15, 6.4, 3, 2)
    ext = [topo["x"][0], topo["x"][-1], topo["y"][0], topo["y"][-1]]
    axs[0, 0].imshow(topo["mat"], origin="lower", extent=ext, cmap=MAT_CMAP, vmin=0, vmax=5, interpolation="nearest")
    axs[0, 0].set_title(f"live ViennaPS geometry ({grid} nm grid, {rays} rays)", fontsize=10)
    im = axs[0, 1].imshow(f["fields"]["Jmag"] / 1e10, origin="lower", extent=ext, cmap="inferno", vmin=0, vmax=8)
    fig.colorbar(im, ax=axs[0, 1], shrink=0.85, label="|J| [1e10 A/m²]"); axs[0, 1].set_title("live FEM current density", fontsize=10)
    im = axs[0, 2].imshow(f["fields"]["T"] - ph.PHYS["T_sub"], origin="lower", extent=ext, cmap="hot")
    fig.colorbar(im, ax=axs[0, 2], shrink=0.85, label="T - T_sub [K]"); axs[0, 2].set_title("live FEM self-heating", fontsize=10)
    for a in axs[0]:
        a.tick_params(labelsize=7); a.set_xlim(-160, 40)
    for a, key, fn, lab in [(axs[1, 0], "J", lambda v: v / ph.PHYS["j_op"], "J(x) / j_op"),
                            (axs[1, 1], "T", lambda v: v - ph.PHYS["T_sub"], "T(x) - T_sub [K]")]:
        xs, v = lerp_profile(ci, s, key)
        a.plot(xs * 1e9, fn(v), color=INK, lw=2, label="library (0.5 nm, 1000 rays), interpolated")
        a.plot(f["xs"] * 1e9, fn(f[key]), color=C_FUSION, lw=1.6, label=f"live run ({grid} nm, {rays} rays)")
        a.set(xlabel="x along the Cu / cap interface [nm]", ylabel=lab); _clean(a)
    axs[1, 0].legend(fontsize=7, frameon=False)
    t = ph.T_ALL[1:] / YEAR
    axs[1, 2].loglog(t, np.maximum(lib["smax"][0, 1:], 1) / 1e6, color=INK, lw=2, label="library")
    axs[1, 2].loglog(t, np.maximum(kor["smax"][0, 1:], 1) / 1e6, color=C_FUSION, lw=1.6, label="live run")
    axs[1, 2].axhline(lib["sig_crit"][0] / 1e6, color=INK, ls=":", lw=1)
    axs[1, 2].axhline(sc / 1e6, color=C_FUSION, ls=":", lw=1)
    axs[1, 2].axvline(10, color=MUTED, lw=0.8)
    axs[1, 2].set(xlabel="time [yr]", ylabel="peak tensile stress [MPa]", ylim=(5, 1500), title="Korhonen peak stress (dotted: critical)")
    axs[1, 2].legend(fontsize=7, frameon=False); _clean(axs[1, 2])
    m_live = topo["metrics"]; m_lib = {k: float(lerp_lib(ci, s, TAB["met"][k])) for k in MET_KEYS}
    txt = (f"**Live physics chain for {CLASSES[ci]} at s = {s:.2f}:** ViennaPS {t1 - t0:.1f} s, FEM {t2 - t1:.1f} s, "
           f"Korhonen {t3 - t2:.2f} s (library resolution: {TAB['t_topo']:.0f} s + {TAB['t_fem']:.0f} s per condition).\n\n"
           "| quantity | live run | library (interpolated) |\n|---|---|---|\n"
           f"| side-wall barrier, mean [nm] | {m_live['barrier_side_mean']:.2f} | {m_lib['barrier_side_mean']:.2f} |\n"
           f"| via-bottom barrier [nm] | {m_live['barrier_bottom']:.2f} | {m_lib['barrier_bottom']:.2f} |\n"
           f"| fill-void equivalent radius [nm] | {m_live['void_radius']:.2f} | {m_lib['void_radius']:.2f} |\n"
           f"| peak current density J_max / j_op | {f['J_max'] / ph.PHYS['j_op']:.2f} | {float(lerp_lib(ci, s, TAB['J_max'])) / ph.PHYS['j_op']:.2f} |\n"
           f"| time to void nucleation | {years(kor['t_nuc'][0])} | {years(lib['t_nuc'][0])} |\n"
           f"| EM risk (10 yr) | {r_live:.3f} | {r_lib:.3f} |\n\n"
           + ("At the coarser grid and with fewer rays, small differences from the library (and a different void shape for "
              "marginal fill conditions) are expected." if grid != ph.CFG["grid_nm"] else
              "This run uses the library's resolution: at a severity on the library grid (a multiple of 1/16) it reruns a "
              "library condition, and in between it shows how close the severity interpolation is."))
    return fig, txt


# ------------------------------------------------------------------ tab 5: wafer screening
def screen(wi, thr, k_nb):
    w = WAF[int(wi)]; wm = w["map"]; ci = int(w["cls"]); thr = float(thr); k_nb = int(k_nb)
    pas = np.argwhere(wm == 1); sev = ph.severity_map(wm)[pas[:, 0], pas[:, 1]]
    t0 = time.perf_counter()
    lab = ph.physics_labels(np.full(len(pas), ci), sev, store=False)
    t_phys = time.perf_counter() - t0
    rc = np.stack([(pas[:, 0] + .5) / wm.shape[0], (pas[:, 1] + .5) / wm.shape[1]], 1).astype(np.float32)
    pr = predict_dies(w, rc, lab["seq"], slugs={"cnn_lstm_fusion_map_seq", "cnn_only_wafer_map"})
    rf, rm = pr["cnn_lstm_fusion_map_seq"]["risk"], pr["cnn_only_wafer_map"]["risk"]
    rp = lab["risk"]
    nb = ndimage.convolve((wm == 2).astype(int), np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]]), mode="constant")[pas[:, 0], pas[:, 1]]
    truth = rp > thr; geo = nb >= k_nb; fus = rf > thr; mon = rm > thr

    fig, axs = _fig(15, 4.0, 4)
    axs = axs[0]
    _show_wafer(axs[0], wm, f"Day-0 map ({CLASSES[ci]}, wafer {w['wi']})")
    for a, v, t in [(axs[1], rp, "physics EM risk"), (axs[2], rf, "CNN-LSTM fusion surrogate"), (axs[3], rm, "wafer-map-only surrogate")]:
        im = _show_risk(a, wm, _die_map(wm, pas, v), t)
    fig.colorbar(im, ax=axs[1:], shrink=0.8, label="EM risk score (10-year void probability)")

    fig2, ax2 = _fig(15, 4.0, 3)
    ax2 = ax2[0]
    cats = ListedColormap([C_SHIP, C_CAUGHT, C_MISSED, C_OVERKILL])
    for a, flag, t in [(ax2[0], geo, f"geometric rule: >= {k_nb} failing neighbours"), (ax2[1], fus, f"fusion surrogate: risk > {thr:.2f}")]:
        code = np.where(flag & truth, 1, np.where(~flag & truth, 2, np.where(flag & ~truth, 3, 0)))
        g = np.full(wm.shape, np.nan); g[pas[:, 0], pas[:, 1]] = code
        a.imshow(np.ma.masked_invalid(np.where(wm == 0, 1.0, np.nan)), cmap=ListedColormap(["white"]), interpolation="nearest")
        a.imshow(np.ma.masked_invalid(np.where(wm == 2, 1.0, np.nan)), cmap=ListedColormap([C_FAIL]), interpolation="nearest")
        a.imshow(np.ma.masked_invalid(g), cmap=cats, vmin=-0.5, vmax=3.5, interpolation="nearest")
        a.set_title(t, fontsize=10); a.axis("off")
    ax2[0].legend(handles=[Patch(color=C_CAUGHT, label="high-risk, discarded (caught)"), Patch(color=C_MISSED, label="high-risk, shipped (escape)"),
                           Patch(color=C_OVERKILL, label="low-risk, discarded (overkill)"), Patch(color=C_SHIP, label="low-risk, shipped"),
                           Patch(color=C_FAIL, label="failing die")], fontsize=7, loc="upper center", bbox_to_anchor=(1.05, -0.02),
                  ncol=3, frameon=False)
    dR = delta_r(lab["R_tot"])
    ax2[2].axvspan(-SPEC, SPEC, color="#1baf7a", alpha=0.10, lw=0)
    ax2[2].scatter(dR, rp, s=9, color=INK, alpha=0.6, lw=0)
    ax2[2].axhline(thr, color=MUTED, lw=0.8)
    ax2[2].set(xlabel="Day-0 line resistance shift [%] (green: pass window)", ylabel="physics EM risk",
               title="every passing die: Day-0 shift vs lifetime risk", xlim=(min(-SPEC * 1.5, dR.min() - 1), max(SPEC * 1.5, dR.max() + 1)))
    _clean(ax2[2])

    def row(name, flag):
        return {"rule": name, "discarded": int(flag.sum()), "high-risk caught": int((flag & truth).sum()),
                "escapes (high-risk shipped)": int((~flag & truth).sum()), "overkill (low-risk discarded)": int((flag & ~truth).sum()),
                "expected EM failures shipped (10 yr)": f"{float(rp[~flag].sum()):.1f}"}
    none = np.zeros(len(rp), bool)
    rules = pd.DataFrame([row("ship every passing die", none), row(f"geometric rule (>= {k_nb} failing neighbours)", geo),
                          row(f"wafer-map-only surrogate (risk > {thr:.2f})", mon), row(f"CNN-LSTM fusion surrogate (risk > {thr:.2f})", fus),
                          row(f"physics reference (risk > {thr:.2f})", truth)])
    bins = [("good (s < 0.1)", sev < .1), ("intermediate (0.1 <= s < 0.4)", (sev >= .1) & (sev < .4)), ("bad (s >= 0.4)", sev >= .4)]
    surv = pd.DataFrame([{"neighbourhood": n, "passing dies": int(m.sum()),
                          "10-yr survival, physics": f"{1 - float(rp[m].mean()):.3f}" if m.any() else "",
                          "fusion surrogate": f"{1 - float(rf[m].mean()):.3f}" if m.any() else "",
                          "wafer-map-only surrogate": f"{1 - float(rm[m].mean()):.3f}" if m.any() else ""} for n, m in bins])
    hi = rp > 0.5
    txt = (f"**{len(pas)} passing dies** on wafer {w['wi']} ({CLASSES[ci]}). Physics labels (Korhonen on library-interpolated "
           f"profiles) took **{t_phys:.1f} s**; the fusion surrogate took **{pr['cnn_lstm_fusion_map_seq']['ms'] / 1e3:.2f} s** on this CPU "
           f"(the notebook's batched GPU time is {B['summary'].get('speed', {}).get('batched, per die [ms]', {}).get('CNN-LSTM fusion (map+seq)', float('nan')):.4f} ms per die).  \n"
           f"High-risk dies (risk > 0.5): **{int(hi.sum())}**, of which **{int((hi & (np.abs(dR) < SPEC)).sum())}** pass the Day-0 "
           f"resistance check.  \n<span style='font-size:12px;color:#6b6b66'>The rule comparison is an illustration on one wafer: the physics "
           f"label is the reference, and the geometric rule is a simple neighbourhood baseline that the notebook does not evaluate.</span>")
    return fig, fig2, rules, surv, txt


# ------------------------------------------------------------------ tab 6: results
def _fmt(df, digits=4):
    """Fixed-decimal strings for the float columns (integers stay integers)."""
    df = df.copy()
    for c in df.columns:
        if c in ("dies", "passing dies"):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{int(v):,}")
        elif pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
    return df


def _cols(d, first="", digits=4):
    """{column: {row: value}} (pandas to_dict) -> table."""
    return _fmt(pd.DataFrame(d), digits).reset_index().rename(columns={"index": first})


def _rows(d, first="", digits=4):
    """{row: {column: value}} -> table."""
    return _fmt(pd.DataFrame(d).T, digits).reset_index().rename(columns={"index": first})


def results_tables():
    S = B["summary"]; St = S.get("studies", {})
    head = pd.DataFrame({"result": list(S.get("headline", {}).keys()), "value": list(S.get("headline", {}).values())})
    acc = _cols(S["results"], "model")
    speed = _cols(S.get("speed", {}), "model")
    lat = _rows(St.get("single_die_latency_ms", {}), "model (Section 9.5)", 3)
    gdbn = _cols(S.get("gdbn", {}), "neighbourhood", 3)
    parts = [("9.1 without the stress channel", St.get("without_stress_channel", {})),
             ("9.2 split by lot", St.get("lot_split", {}).get("models", {})),
             ("9.4 per-die random variation", St.get("per_die_variation", {}).get("models", {}))]
    studies = _fmt(pd.DataFrame([dict(study=s, model=m, **v) for s, d in parts for m, v in d.items()]))
    sens = _rows(St.get("sensitivity", {}), "scenario (Section 9.3)", 3)
    lot, var = St.get("lot_split", {}), St.get("per_die_variation", {})
    notes = []
    if "n_lots" in lot:
        notes.append(f"**Lot split (9.2):** {lot['n_lots']:,} lots; with the wafer split, "
                     f"{100 * float(lot.get('wafer_split_test_wafers_sharing_a_train_lot', float('nan'))):.1f} % of the test wafers "
                     f"share a lot with a training wafer.")
    if var.get("survival"):
        notes.append("**Per-die variation (9.4), 10-yr survival:** " + "; ".join(f"{k} {float(v):.3f}" for k, v in var["survival"].items()) + ".")
    cs = _rows(B["class_stats"], "signature", 3)
    return head, acc, speed, lat, gdbn, studies, sens, "  \n".join(notes), cs


def fig_visgap():
    v = B["vis_sample"]
    fig, axs = _fig(14, 4.2, 2)
    a = axs[0, 0]
    a.axvspan(-SPEC, SPEC, color="#1baf7a", alpha=0.10, lw=0)
    hi = v["risk"] > 0.5
    a.scatter(v["dR"][~hi], v["risk"][~hi], s=4, color=MUTED, alpha=0.4, lw=0, label="risk <= 0.5")
    a.scatter(v["dR"][hi], v["risk"][hi], s=4, color=C_MISSED, alpha=0.5, lw=0, label="risk > 0.5")
    a.axhline(0.5, color=INK, lw=0.6)
    a.set(xlabel="Day-0 line resistance shift vs nominal [%]", ylabel="physics EM risk", xlim=(-15, 60),
          title=f"Visibility gap ({len(v['dR']):,} random dies of the {B['data']['dies']:,})")
    a.legend(fontsize=8, frameon=False, markerscale=3); _clean(a)
    a = axs[0, 1]
    cs = B["class_stats"]
    names = list(cs.keys()); share = [cs[n]["share risk > 0.5"] for n in names]
    a.barh(names[::-1], share[::-1], color=C_FUSION, height=0.6)
    for i, val in enumerate(share[::-1]):
        a.text(val + 0.01, i, f"{val:.2f}", va="center", fontsize=8)
    a.set(xlabel="share of passing dies with EM risk > 0.5", xlim=(0, 1.05), title="physics: high-risk share per wafer signature")
    _clean(a)
    return fig


def gallery():
    from PIL import Image
    return [(Image.open(io.BytesIO(b)), name.replace(".png", "").replace("_", " ")) for name, b in sorted(B.get("figures", {}).items())]


# ------------------------------------------------------------------ tab 7: reproduce
SECTIONS = [
    ("0", "Setup", "any", "mount Drive, project paths, configuration", "-", "-"),
    ("1", "WM-811K wafer maps", "CPU High-RAM", "load WM-811K, balanced clean / defect subset", "archive.zip, cache/wm811k_subset_full.pkl", "-"),
    ("2", "Signature -> process", "CPU High-RAM", "lookup matrix, local severity, die sampling, wafer split", "-", "-"),
    ("3", "ViennaPS + FEM", "CPU High-RAM", "live nominal run, 145-condition simulation library", "cache/sim_library_full.pkl", "-"),
    ("4", "Korhonen EM labels", "CPU High-RAM", "solver, labels, verification, relabelling studies, hand-over",
     "cache/labels_full.pkl", "cache/part1_outputs.pkl"),
    ("5", "Multi-modal dataset", "GPU (L4)", "restore Part I, model input tensors", "cache/part1_outputs.pkl, cache/labels_full.pkl", "-"),
    ("6", "Surrogate models", "GPU (L4)", "train or load the four models", "runs/full/checkpoints", "runs/full/checkpoints (RETRAIN only)"),
    ("7", "Evaluation", "GPU (L4)", "accuracy, neural operator, inference speed", "-", "-"),
    ("8", "Screening", "GPU (L4)", "risk maps, survival by neighbourhood, visibility gap", "-", "-"),
    ("9", "Studies", "GPU (L4)", "no stress channel, lot split, sensitivity, per-die variation, latency", "runs/full/checkpoints", "-"),
    ("10", "Summary", "GPU (L4)", "headline results, saved outputs", "-", "results/summary.json, results/models, results/figures"),
    ("B", "Interactive demo", "CPU", "this demo", "demo/*.py, demo/demo_bundle.pkl", "demo/demo_bundle.pkl (first run)"),
]


def section_table():
    tm = B["summary"].get("timing", {})
    allt = {**tm.get("part1", {}), **tm.get("part2", {})}
    per = {}
    totals = {k.split("_")[0] for k in allt if k.endswith("_total")}
    for k, v in allt.items():
        sec = "".join(ch for ch in k.split("_")[0] if ch.isdigit())
        if sec in totals and not k.endswith("_total"):
            continue
        try:
            per[sec] = per.get(sec, 0.0) + float(v)
        except (TypeError, ValueError):
            pass
    rows = []
    for sec, name, rt, what, reads, writes in SECTIONS:
        t = per.get(sec)
        rows.append({"section": sec, "name": name, "runtime": rt, "what it does": what, "reads": reads, "writes": writes,
                     "timed stages [s]": f"{t:.1f}" if t is not None else ""})
    return pd.DataFrame(rows)


FILES = [("WM-811K archive", "archive.zip"), ("balanced wafer subset", "cache/wm811k_subset_full.pkl"),
         ("simulation runs (one per condition)", "cache/sims_full"), ("simulation library", "cache/sim_library_full.pkl"),
         ("EM labels of all dies", "cache/labels_full.pkl"), ("Part I -> Part II hand-over", "cache/part1_outputs.pkl"),
         ("model checkpoints", "runs/full/checkpoints"), ("data-generation script", "scripts/generate_physics_data.py"),
         ("results summary", "results/summary.json"), ("figures", "results/figures"), ("trained models", "results/models"),
         ("demo code", "demo/app.py"), ("demo data bundle", "demo/demo_bundle.pkl")]


def check_files():
    proj = B.get("proj")
    if not proj or not os.path.isdir(proj):
        return pd.DataFrame([{"item": "project folder", "status": "not found", "size": "", "path": str(proj)}])
    rows = []
    for item, rel in FILES:
        p = os.path.join(proj, rel)
        if os.path.isdir(p):
            n = len(os.listdir(p)); rows.append({"item": item, "status": "found", "size": f"{n} files", "path": rel})
        elif os.path.exists(p):
            rows.append({"item": item, "status": "found", "size": f"{os.path.getsize(p) / 1e6:,.1f} MB", "path": rel})
        else:
            rows.append({"item": item, "status": "missing", "size": "", "path": rel})
    return pd.DataFrame(rows)


REPRODUCE_MD = """
**Replicating the notebook.** Open `AI4Semiconductor_Project.ipynb` in Colab with the project folder `AI4Semi_Project` in *My Drive*.

1. **Part I (Sections 1 – 4) on a CPU High-RAM runtime.** Run Section 0, then Part I. It loads the cached physics data
   (subset, 145-condition simulation library, 4.85 GB label file), runs one ViennaPS + FEM simulation live, and writes the
   hand-over file `cache/part1_outputs.pkl`.
2. **Part II (Sections 5 – 10) on an L4 GPU runtime.** Switch the runtime, run Section 0 again, then Part II. With
   `RETRAIN = False` the trained surrogates are loaded from `runs/full/checkpoints` (about 8 minutes); `RETRAIN = True`
   retrains all 12 models (about 2 h on an A100).
3. **Regenerating the caches** (optional, CPU High-RAM): `python scripts/generate_physics_data.py --stage all` (about 3 – 4 h;
   the simulation stage is resumable).
4. **This demo** (Appendix B, any CPU runtime): run Section 0 and Appendix B. The first launch builds `demo/demo_bundle.pkl`
   from the caches (needs High-RAM once, 1 – 2 minutes); later launches only read the bundle.

The numbers in *Results* come from `results/summary.json`, written by Section 10 of the last full run.
"""


# ------------------------------------------------------------------ UI
def build(bundle_path, proj=None):
    load(bundle_path, proj)
    feat = [WAF[wi] for wi in B["featured"] if wi in WAF]
    w0 = feat[0] if feat else B["wafers"][0]
    c0 = int(w0["cls"])
    class_ch = [(c, i) for i, c in enumerate(CLASSES)]

    with gr.Blocks(title="Closing the Visibility Gap: EM risk screening demo") as demo:
        gr.Markdown("# Closing the Visibility Gap\nPhysics-informed deep learning for die-level interconnect electromigration risk "
                    "· ECE 8803 AI4Semiconductor project demo")
        with gr.Tabs() as tabs:
            with gr.Tab("Overview", id="overview"):
                gr.HTML(overview_html())
                gr.Markdown(OVERVIEW_MD)

            with gr.Tab("Wafer explorer", id="explore"):
                with gr.Row():
                    ex_cls = gr.Dropdown(class_ch, value=c0, label="wafer signature (WM-811K label)", scale=1)
                    ex_waf = gr.Dropdown(wafer_choices(c0), value=w0["wi"], label="held-out test wafer", scale=2)
                ex_md = gr.Markdown()
                ex_fig = gr.Plot(show_label=False, label="wafer")
                with gr.Row():
                    ex_die = gr.Dropdown([], label="sampled passing die", scale=2)
                    ex_go = gr.Button("Inspect this die", variant="primary", scale=1)
                ex_tab = gr.Dataframe(label="sampled passing dies of this wafer (physics labels from the notebook)", interactive=False, wrap=True)

            with gr.Tab("Die inspector", id="inspect"):
                with gr.Row():
                    in_waf = gr.Dropdown(all_wafer_choices(), value=w0["wi"], label="wafer", scale=2)
                    in_die = gr.Dropdown(die_choices(w0["wi"]), label="die", scale=2)
                    in_go = gr.Button("Recompute", scale=1)
                in_md = gr.Markdown()
                with gr.Row():
                    in_proc = gr.Markdown()
                    in_struct = gr.Markdown()
                in_res = gr.Markdown()
                in_tab = gr.Dataframe(label="physics vs the six surrogates for this die", interactive=False, wrap=True)
                in_f1 = gr.Plot(show_label=False, label="structure and fields of the library conditions that bracket this signature")
                in_f2 = gr.Plot(show_label=False, label="interface profiles of this die")
                in_f3 = gr.Plot(show_label=False, label="stress evolution: physics and DeepONet")
                in_f4 = gr.Plot(show_label=False, label="what the surrogates see")

            with gr.Tab("What-if", id="whatif"):
                with gr.Row():
                    wf_cls = gr.Dropdown(class_ch, value=CLASSES.index("Edge-Ring"), label="wafer signature")
                    wf_s = gr.Slider(0, 1, value=0.6, step=0.01, label="local severity s")
                    wf_all = gr.Checkbox(False, label="show every signature (small multiples)")
                with gr.Row():
                    wf_e = gr.Slider(0, 3, value=1.0, step=0.05, label="cap-interface damage (x lookup-matrix ΔEa)")
                    wf_c = gr.Slider(0.5, 1.5, value=1.0, step=0.01, label="critical stress multiplier")
                    wf_ln = gr.Slider(0.2, 1.0, value=float(ph.EM["s_ln"]), step=0.05, label="lognormal shape of failure times")
                wf_md = gr.Markdown()
                wf_fig = gr.Plot(show_label=False, label="physics response")
                with gr.Row():
                    wf_res = gr.Radio(list(LIVE_RES), value=next(iter(LIVE_RES)), label="resolution of the live simulation", scale=2)
                    wf_live = gr.Button("Run ViennaPS + FEM + Korhonen live for this condition", variant="primary", scale=1)
                lv_md = gr.Markdown()
                lv_fig = gr.Plot(show_label=False, label="live simulation")

            with gr.Tab("Wafer screening", id="screen"):
                with gr.Row():
                    sc_waf = gr.Dropdown(all_wafer_choices(), value=w0["wi"], label="held-out test wafer", scale=3)
                    sc_thr = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="risk threshold for discarding a die", scale=2)
                    sc_k = gr.Slider(1, 8, value=3, step=1, label="geometric rule: failing neighbours (of 8)", scale=2)
                    sc_go = gr.Button("Screen wafer", variant="primary", scale=1)
                sc_md = gr.Markdown()
                sc_f1 = gr.Plot(show_label=False, label="risk maps")
                sc_f2 = gr.Plot(show_label=False, label="screening decisions")
                sc_rules = gr.Dataframe(label="screening rules on this wafer", interactive=False, wrap=True,
                                        column_widths=["30%", "11%", "12%", "15%", "15%", "17%"])
                sc_surv = gr.Dataframe(label="10-year survival of the passing dies by neighbourhood", interactive=False, wrap=True)

            with gr.Tab("Results", id="results"):
                gr.Markdown("Numbers from `results/summary.json` (last full run of the notebook, Part II on an "
                            f"{B['summary'].get('device', 'GPU')}). Test set: {B['data']['split']['test']:,} dies on held-out wafers.")
                head, acc, speed, lat, gdbn, studies, sens, notes, cs = results_tables()
                gr.Dataframe(head, label="headline results (Section 10)", interactive=False, wrap=True)
                gr.Dataframe(acc, label="accuracy on the held-out test wafers (Section 7.1)", interactive=False, wrap=True)
                gr.Plot(fig_visgap(), show_label=False, label="Day-0 visibility gap and high-risk share per signature")
                gr.Dataframe(gdbn, label="10-year survival of passing dies by neighbourhood (Section 8.2)", interactive=False, wrap=True)
                gr.Dataframe(speed, label="inference time per die on the GPU (Section 7.3)", interactive=False, wrap=True)
                gr.Dataframe(lat, label="single-die latency in ms: CPU and GPU of the L4 runtime (Section 9.5)", interactive=False, wrap=True)
                gr.Dataframe(studies, label="accuracy studies on held-out dies (Sections 9.1, 9.2, 9.4)", interactive=False, wrap=True)
                gr.Dataframe(sens, label="assumption sensitivity: relabelled physics and the map-only surrogate (Section 9.3)",
                             interactive=False, wrap=True)
                gr.Markdown(notes)
                gr.Dataframe(cs, label="physics labels per wafer signature (all dies)", interactive=False, wrap=True)
                if B.get("figures"):
                    gr.Gallery(gallery(), label="figures saved by the notebook (results/figures)", columns=3, height="auto")

            with gr.Tab("Reproduce", id="reproduce"):
                gr.Markdown(REPRODUCE_MD)
                gr.Dataframe(section_table(), label="notebook sections", interactive=False, wrap=True)
                rp_go = gr.Button("Check the project files on Drive")
                rp_tab = gr.Dataframe(label="project files", interactive=False, wrap=True)

        insp_out = [in_md, in_proc, in_struct, in_res, in_tab, in_f1, in_f2, in_f3, in_f4, in_die]
        ex_cls.input(on_class, [ex_cls], [ex_waf, ex_fig, ex_tab, ex_md, ex_die])
        ex_waf.input(explore, [ex_waf], [ex_fig, ex_tab, ex_md, ex_die])
        ex_go.click(goto_inspector, [ex_waf, ex_die], [tabs, in_waf] + insp_out)
        in_waf.input(on_inspect_wafer, [in_waf], insp_out)
        in_die.input(inspect, [in_waf, in_die], insp_out)
        in_go.click(inspect, [in_waf, in_die], insp_out)
        wf_in = [wf_cls, wf_s, wf_e, wf_c, wf_ln, wf_all]
        for comp in (wf_s, wf_e, wf_c, wf_ln):
            comp.release(whatif, wf_in, [wf_fig, wf_md])
        wf_cls.input(whatif, wf_in, [wf_fig, wf_md]); wf_all.input(whatif, wf_in, [wf_fig, wf_md])
        wf_live.click(live_sim, [wf_cls, wf_s, wf_e, wf_c, wf_ln, wf_res], [lv_fig, lv_md])
        sc_in = [sc_waf, sc_thr, sc_k]; sc_out = [sc_f1, sc_f2, sc_rules, sc_surv, sc_md]
        sc_go.click(screen, sc_in, sc_out); sc_waf.input(screen, sc_in, sc_out)
        sc_thr.release(screen, sc_in, sc_out); sc_k.release(screen, sc_in, sc_out)
        rp_go.click(check_files, None, [rp_tab])

        def _init():
            k = int(np.argmax(w0["dies"]["risk"]))
            e = explore(w0["wi"])
            i = inspect(w0["wi"], k)
            wf = whatif(CLASSES.index("Edge-Ring"), 0.6, 1.0, 1.0, float(ph.EM["s_ln"]), False)
            return e + i + wf
        demo.load(_init, None, [ex_fig, ex_tab, ex_md, ex_die] + insp_out + [wf_fig, wf_md])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", default=os.path.join(HERE, "demo_bundle.pkl"))
    ap.add_argument("--proj", default=os.path.dirname(HERE))
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build(a.bundle, a.proj).launch(share=a.share, server_name="0.0.0.0", server_port=a.port)
