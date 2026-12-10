"""Builds demo/demo_bundle.pkl, the small data file used by the Gradio demo (app.py).

It reads the project's caches once (the 4.85 GB label file needs a High-RAM runtime) and keeps only what the demo
needs: the simulation library, about 25 held-out test wafers per signature with their sampled dies and physics labels,
the sequence normalisation of the training dies, a 20,000-die sample for the visibility-gap plot, the six trained
surrogates, results/summary.json and the notebook's figures.

    python make_demo_bundle.py --proj /content/drive/MyDrive/AI4Semi_Project
"""
import os, sys, glob, json, time, pickle, argparse
import numpy as np, torch

CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full"]
SLUGS = ["cnn_lstm_fusion_map_seq", "cnn_only_wafer_map", "lstm_only_sequence", "deeponet_map_seq",
         "cnn_lstm_fusion_map_j_t", "lstm_only_j_t"]

ap = argparse.ArgumentParser(description="Build the demo data bundle")
ap.add_argument("--proj", default="/content/drive/MyDrive/AI4Semi_Project")
ap.add_argument("--per-class", type=int, default=25, help="held-out test wafers per signature")
ap.add_argument("--max-dies", type=int, default=3000, help="largest wafer (dies) kept, so live screening stays fast")
ap.add_argument("--out", default=None)
a = ap.parse_args()
CACHE, RES = f"{a.proj}/cache", f"{a.proj}/results"
OUT = a.out or f"{a.proj}/demo/demo_bundle.pkl"
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f} s] {msg}", flush=True)


def load(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


P1 = load(f"{CACHE}/part1_outputs.pkl"); log("hand-over file of Section 4.6 loaded")
WAFERS, DATA_STATS = load(f"{CACHE}/wm811k_subset_full.pkl"); log(f"wafer subset loaded ({len(WAFERS):,} wafers)")
LIB = load(f"{CACHE}/sim_library_full.pkl"); log(f"simulation library loaded ({len(LIB)} entries)")
LAB = load(f"{CACHE}/labels_full.pkl"); log("EM labels of all dies loaded")
if LAB["key"] != P1["LABEL_KEY"]:
    sys.exit("the label file and the hand-over file belong to different die samples")

IDX, D_W, D_RC, D_SEV, D_CLS = (P1[k] for k in ("IDX", "D_W", "D_RC", "D_SEV", "D_CLS"))
WLAB, W_SPLIT, WMAP, LOT = (P1[k] for k in ("WLAB", "W_SPLIT", "WMAP", "LOT"))
YEAR, R0 = P1["YEAR"], P1["R0_NOMINAL"]

# sequence normalisation exactly as in Section 5.2
SEQ_MU = LAB["seq"][IDX["train"]].mean((0, 1)); SEQ_SD = LAB["seq"][IDX["train"]].std((0, 1)) + 1e-6
log("sequence normalisation computed from the training dies")

# held-out test wafers: the four wafers of Section 8.1 plus a random sample per signature
rng = np.random.default_rng(0)
size = np.array([int((w["map"] > 0).sum()) for w in WAFERS])
featured = [int(w) for w in P1["GDBN_WAFERS"]]
sel = set(featured)
for ci in range(len(CLASSES)):
    cand = np.where((W_SPLIT == 2) & (WLAB == ci) & (size <= a.max_dies))[0]
    sel |= set(int(x) for x in rng.choice(cand, min(a.per_class, len(cand)), replace=False))
sel = sorted(sel, key=lambda wi: (WLAB[wi], wi))
order = np.argsort(D_W, kind="stable"); starts = np.searchsorted(D_W[order], np.arange(len(WAFERS) + 1))
wafers = []
for wi in sel:
    ix = np.sort(order[starts[wi]:starts[wi + 1]])
    wafers.append(dict(wi=int(wi), cls=int(WLAB[wi]), lot=str(LOT[wi]), widx=int(WAFERS[wi]["widx"]), featured=wi in featured,
                       map=WAFERS[wi]["map"].astype(np.uint8), wmap=WMAP[wi].astype(np.uint8),
                       dies=dict(idx=ix, rc=D_RC[ix].astype(np.float32), sev=D_SEV[ix].astype(float),
                                 risk=LAB["risk"][ix].astype(float), t_nuc=LAB["t_nuc"][ix].astype(float),
                                 seq=LAB["seq"][ix].astype(np.float32), R_tot=LAB["R_tot"][ix].astype(float),
                                 sig_crit=LAB["sig_crit"][ix].astype(float))))
log(f"{len(wafers)} held-out wafers with {sum(len(w['dies']['idx']) for w in wafers):,} sampled dies selected")

# visibility-gap sample and per-signature statistics over all dies
vs = np.sort(rng.choice(len(D_W), 20000, replace=False))
vis = dict(dR=100 * (LAB["R_tot"][vs] / R0 - 1), risk=LAB["risk"][vs].astype(float), cls=D_CLS[vs], sev=D_SEV[vs])
Y_RISK, Y_TNUC = LAB["risk"], LAB["t_nuc"]
class_stats = {c: {"dies": int((D_CLS == i).sum()), "median severity": float(np.median(D_SEV[D_CLS == i])),
                   "median t_nuc [yr]": float(np.median(Y_TNUC[D_CLS == i]) / YEAR),
                   "mean EM risk": float(Y_RISK[D_CLS == i].mean()), "share risk > 0.5": float((Y_RISK[D_CLS == i] > .5).mean())}
               for i, c in enumerate(CLASSES)}
del LAB
log("visibility-gap sample and per-signature statistics computed")

models = {}
for s in SLUGS:
    sd = torch.load(f"{RES}/models/{s}.pt", map_location="cpu")
    models[s] = {k: v.numpy() for k, v in sd.items()}
log(f"{len(models)} trained surrogates read from results/models")
summary = json.load(open(f"{RES}/summary.json"))
figures = {os.path.basename(p): open(p, "rb").read() for p in sorted(glob.glob(f"{RES}/figures/*.png"))}

meta = {k: P1[k] for k in ("XK", "NSEG", "T_IDX", "X_IDX", "T_ALL", "I_PROBE", "EM", "PHYS", "SIG_REF", "YEAR",
                           "N_SIMS", "T_SIM", "KORHONEN_WALL_S", "R0_NOMINAL", "TIMING_PART1")}
data = dict(wm811k_total=int(DATA_STATS["total"]), wm811k_labelled=int(DATA_STATS["labelled"]), wafers=int(len(WLAB)),
            dies=int(len(D_W)), lots=int(len(set(LOT.tolist()))), clean=int((WLAB == 0).sum()), compromised=int((WLAB > 0).sum()),
            split={k: int(len(v)) for k, v in IDX.items()},
            split_wafers={k: int((W_SPLIT == v).sum()) for k, v in dict(train=0, val=1, test=2).items()})
bundle = dict(lib=LIB, wafers=wafers, featured=featured, seq_mu=SEQ_MU, seq_sd=SEQ_SD, vis_sample=vis, class_stats=class_stats,
              models=models, summary=summary, figures=figures, meta=meta, data=data, gdbn_maps=P1["GDBN_MAPS"],
              created=time.strftime("%Y-%m-%d %H:%M"))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "wb") as fh:
    pickle.dump(bundle, fh, protocol=4)
log(f"wrote {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")
