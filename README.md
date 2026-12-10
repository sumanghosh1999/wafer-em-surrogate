# Closing the Visibility Gap

**Physics-informed deep learning for predicting die-level interconnect electromigration (EM) risk from wafer defect signatures.**
*ECE 8803 · AI for Semiconductors, course project.*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sumanghosh1999/wafer-em-surrogate/blob/main/AI4Semiconductor_Project.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Read the [final report](docs/SumanGhosh_Final_Report.pdf)** and the slides: [5-minute presentation](docs/SumanGhosh_Presentation_5min.pdf) · [15-minute presentation](docs/SumanGhosh_ExtendedPresentation_15min.pdf). Editable versions (`.docx`, `.pptx`) are in [`docs/`](docs/).

A die can pass every Day-0 electrical test while sitting in a neighbourhood of failing dies: a *good die in a bad neighbourhood*. If the process drift that killed its neighbours also thinned its barrier, starved its via fill or damaged its cap interface, it carries a hidden EM risk that only shows up in the field.

This project turns the failure signature around each passing die into a physical process excursion, simulates the resulting interconnect, and solves its 10-year EM stress evolution. It then trains surrogate models that predict the same risk in well under a millisecond.

```
WM-811K wafer maps → lookup matrix (signature × local severity → process parameters)
  → ViennaPS (barrier PVD, Cu fill, CMP topography) → scikit-fem (current density, Joule heating)
  → Korhonen PDE (stress → time to void nucleation → 10-year EM risk score)
  → surrogates (CNN–BiLSTM fusion, DeepONet) → screening (survival, Day-0 visibility gap)
```

| Headline result (held-out test wafers) | Value |
|---|---|
| Passing dies labelled with physics | 611,925 (from 50,994 wafers, 10,728 lots) |
| High-risk dies (risk > 0.5) that pass a ±10 % Day-0 resistance test | 92.1 % (67,526 of 73,346) |
| CNN–LSTM fusion surrogate: risk R² / AUROC | 1.0000 / 1.0000 |
| Fusion without the solver's stress channel (control): risk R² / AUROC | 0.9966 / 0.9998 |
| Wafer-map-only CNN: risk R² / AUROC | 0.9189 / 0.9902 |
| DeepONet stress-field error (training grid / dense unseen grid) | 2.86 % / 2.78 % |
| 10-year survival of passing dies, good / bad neighbourhood | 0.974 / 0.625 |
| Cost per die: physics vs fusion surrogate (batched, NVIDIA L4) | 220.6 s per ViennaPS + FEM condition + 4.4 ms Korhonen vs 0.021 ms |

## Repository contents

The repository mirrors the project folder `AI4Semi_Project/` that the notebook expects on Google Drive.

```
AI4Semi_Project/
├── AI4Semiconductor_Project.ipynb   the project notebook, with the outputs of the last full run
├── README.md, LICENSE, requirements.txt, .gitignore
├── docs/                            course documents: final report and slides
│   ├── SumanGhosh_Final_Report (.pdf, .docx)                 final report (3 pages + references)
│   ├── SumanGhosh_Presentation_5min (.pdf, .pptx)            5-minute presentation (13 slides)
│   └── SumanGhosh_ExtendedPresentation_15min (.pdf, .pptx)   15-minute presentation (28 slides)
├── scripts/
│   └── generate_physics_data.py     regenerates the cached physics data (notebook Appendix A)
├── demo/                            interactive Gradio demo (notebook Appendix B)
│   ├── app.py                       the app (7 tabs)
│   ├── em_physics.py, em_sim.py, em_models.py   verbatim copies of the notebook's physics and model code
│   ├── make_demo_bundle.py          builds demo_bundle.pkl from the caches
│   ├── demo_bundle.pkl              37.7 MB: the demo's data (held-out wafers, labels, trained models)
│   ├── README.md                    demo documentation
│   └── presenter_guide.md           suggested walk-through for a presentation
├── results/                         written by Section 10 of the notebook
│   ├── summary.json                 all result tables and timings
│   ├── models/*.pt                  12 trained models (state_dict), 7.0 MB
│   └── figures/*.png                17 figures, 3.9 MB
├── runs/full/checkpoints/*.pt       12 training checkpoints, 28.0 MB (Part II loads these when RETRAIN = False)
└── cache/
    ├── wm811k_subset_full.pkl       90.8 MB: balanced wafer subset (Section 1.5)
    └── sim_library_full.pkl         22.7 MB: the 145 coupled ViennaPS + FEM simulations (Section 3.3)
```

**Not in the repository** (over GitHub's 100 MB limit, or not needed):
- `archive.zip`: the WM-811K dataset (download it; see Step 2).
- `cache/labels_full.pkl` (4.85 GB) and `cache/part1_outputs.pkl` (248 MB): regenerate them (see Step 3).
- `cache/sims_full/`: the per-simulation files, only an intermediate of the simulation stage; `sim_library_full.pkl` already contains them.

## What you can do with what

| Goal | What you need | Runtime | Time |
|---|---|---|---|
| Read the results | nothing: the notebook's saved outputs, `results/` | – | – |
| Run the demo | this repository (`demo/demo_bundle.pkl` is included) | CPU | ~1 min to start |
| Run the whole notebook, without retraining | this repository + WM-811K + the two regenerated files (Steps 1–3) | CPU High-RAM (Part I), GPU (Part II) | ~45 min to make the labels + ~20 min Part I + ~8 min Part II |
| Recompute everything from scratch | WM-811K + `scripts/generate_physics_data.py --stage all` + `RETRAIN = True` | CPU High-RAM, then A100 | ~3–4 h physics + ~2 h training |

## Setup

### Step 1 · Put the project folder on Google Drive

The notebook is written for Google Colab with Google Drive. All of its paths are defined in cell 0.1, starting from

```python
PROJ = "/content/drive/MyDrive/AI4Semi_Project"
```

1. Copy the contents of this repository to `My Drive/AI4Semi_Project/`, keeping the folder structure above (for example, *Code → Download ZIP*, or clone it).
2. Open `AI4Semiconductor_Project.ipynb` in Colab. You can use *File → Upload notebook*, open it from GitHub, or keep it anywhere in Drive.

To use another folder, change `PROJ` in cell 0.1. For the demo, also pass `--proj` to the scripts.

Keep the caches **on Drive**, not under `/content`: the runtime's local disk is erased when it disconnects. Every stage first checks whether its output already exists and loads it:
- the notebook loads the caches;
- the script skips finished stages unless you pass `--force`;
- the simulation stage resumes per condition.

So each file is computed only once.

### Step 2 · Download the WM-811K dataset

- **Source:** the WM-811K wafer map dataset (Wu, Jang and Chen, 2015). Download it from Kaggle at <https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map>; a free account is needed.
- **What you get:** the download is `archive.zip` (~157 MB). It contains `LSWMD.pkl` (~2.1 GB, 811,457 wafer maps).
- **Where to put it:** save it unchanged as `My Drive/AI4Semi_Project/archive.zip`. Do not unzip it. The notebook (Section 1.1) and the script extract `LSWMD.pkl` to the runtime's local disk (`/content/LSWMD.pkl`) when needed.
- **Original source:** the MIR Lab, National Taiwan University (<http://mirlab.org/dataSet/public/>).

### Step 3 · Generate the large files

Use a Colab **CPU runtime with High-RAM** (*Runtime → Change runtime type → CPU*, High-RAM on: 8 vCPUs, ~54 GB RAM). Mount Drive first, for example by running cell 0.1 of the notebook. Then run the commands from a notebook cell (`!python …`) or a Colab terminal.

| File (in `AI4Semi_Project/`) | Size | How to generate it | Needs | Time |
|---|---|---|---|---|
| `cache/labels_full.pkl` | 4.85 GB | `!python /content/drive/MyDrive/AI4Semi_Project/scripts/generate_physics_data.py --stage labels` | `cache/wm811k_subset_full.pkl`, `cache/sim_library_full.pkl` (both in the repo) | ~45 min, uses ~15 GB RAM |
| `cache/part1_outputs.pkl` | 248 MB | run Section 0 and **Part I (Sections 1–4)** of the notebook; Section 4.6 writes it | `archive.zip`, the two caches above, `labels_full.pkl` | ~15–20 min |

Optional: rebuild files that the repository already contains.

| File | How | Needs | Time |
|---|---|---|---|
| `cache/wm811k_subset_full.pkl` | `generate_physics_data.py --stage subset` | `archive.zip` | ~1 min |
| `cache/sim_library_full.pkl` | `generate_physics_data.py --stage simulations` (writes `cache/sims_full/`, resumable) | – | ~2–3 h on 8 CPU cores |
| all three caches | `generate_physics_data.py --stage all` (`--force` recomputes existing files) | `archive.zip` | ~3–4 h |
| `runs/full/checkpoints/` (as `results/checkpoints/`) | set `RETRAIN = True` in Section 6.2 | GPU | ~2 h on an A100 (12 models) |
| `demo/demo_bundle.pkl` | first launch of Appendix B, or `python demo/make_demo_bundle.py --proj <PROJ>` | the caches, `results/` | 1–2 min, High-RAM |

The script's code is identical to Sections 1–4 of the notebook, without the plots, so regenerated files match the ones the results were produced with.

## Running the notebook

| Part | Sections | Runtime | Time |
|---|---|---|---|
| Setup | 0: mount Drive, paths, configuration | any; run it first on **every** runtime | < 1 min |
| **Part I**: physics-based data generation | 1–4 | **CPU, High-RAM** | ~15–20 min with the caches present |
| **Part II**: surrogate learning and evaluation | 5–10 | **GPU** (L4; a T4 also works) | ~8 min with `RETRAIN = False` |
| Appendix A: regenerating the cached data | – | CPU, High-RAM | see Step 3 |
| Appendix B: interactive demo | – | CPU | ~1 min |

Changing the runtime type clears Python's memory. After switching to the GPU, run Section 0 again and continue at Part II. Part I hands its results to Part II through `cache/part1_outputs.pkl` on Drive.

## Running the demo

- **In Colab:** run Section 0, then Appendix B. It installs Gradio, ViennaPS and scikit-fem if needed and prints a public `https://….gradio.live` link, which works while the runtime stays connected.
- **Locally:**

  ```bash
  pip install -r requirements.txt
  python demo/app.py --share          # or without --share for http://localhost:7860
  ```

The demo has seven tabs. It shows wafers, one die's full physics chain recomputed live next to six surrogates, what-if studies including a live ViennaPS + FEM + Korhonen run, wafer screening, and the saved results. See [`demo/README.md`](demo/README.md) and [`demo/presenter_guide.md`](demo/presenter_guide.md).

## Software

Tested with:
- Python 3.13 on Google Colab;
- numpy 2.4.6, scipy 1.16.3, pandas 2.2.3, matplotlib 3.10.0, PyTorch 2.14.1, scikit-learn 1.6.1, joblib 1.6.0, psutil 5.9.5, Pillow 11.3.0;
- ViennaPS 4.7.0, scikit-fem 12.0.2, Gradio 6.31.0.

On Colab, only ViennaPS, scikit-fem and Gradio are missing, and the notebook installs them. For a local setup, see `requirements.txt`.

AI Usage Statement: Several parts of this project actively used AI assistance.

## Acknowledgements

I thank Dr. Asif Khan, instructor of ECE 8803 AI for Semiconductors, for the course in which this project was carried out, and my PhD advisor, Dr. Linda Milor, for her guidance. My earlier, foundational work on electromigration modelling with Korhonen PDEs, on which the physics here builds, was developed in a separate project (GRC Task) funded by the Semiconductor Research Corporation (SRC); I gratefully acknowledge that support.

## License

Released under the MIT License; see [LICENSE](LICENSE).

## References

**Data**
1. M.-J. Wu, J.-S. R. Jang, and J.-L. Chen, "Wafer map failure pattern recognition and similarity ranking for large-scale data sets," *IEEE Trans. Semicond. Manuf.*, vol. 28, no. 1, pp. 1–12, 2015. (WM-811K)

**Electromigration physics**

2. M. A. Korhonen, P. Børgesen, K. N. Tu, and C.-Y. Li, "Stress evolution due to electromigration in confined metal lines," *J. Appl. Phys.*, vol. 73, no. 8, pp. 3790–3799, 1993.
3. J. R. Black, "Electromigration—A brief survey and some recent results," *IEEE Trans. Electron Devices*, vol. ED-16, no. 4, pp. 338–347, 1969.
4. P. S. Ho, C.-K. Hu, M. Gall, and V. Sukharev, *Electromigration in Metals: Fundamentals to Nano-Interconnects*. Cambridge Univ. Press, 2022.
5. C.-K. Hu *et al.*, "Reduced electromigration of Cu wires by surface coating," *Appl. Phys. Lett.*, vol. 81, no. 10, pp. 1782–1784, 2002.
6. M. W. Lane, E. G. Liniger, and J. R. Lloyd, "Relationship between interfacial adhesion and electromigration in Cu metallization," *J. Appl. Phys.*, vol. 93, no. 3, pp. 1417–1421, 2003.
7. R. J. Gleixner, B. M. Clemens, and W. D. Nix, "Void nucleation in passivated interconnect lines: Effects of site geometries, interfaces, and interface flaws," *J. Mater. Res.*, vol. 12, no. 8, pp. 2081–2090, 1997.
8. X. Huang, Y. Tan, V. Sukharev, and S. X.-D. Tan, "Physics-based electromigration assessment for power grid networks," in *Proc. DAC*, 2014.

**Good-die-in-bad-neighbourhood screening**

9. W. C. Riordan, R. Miller, J. M. Sherman, and J. Hicks, "Microprocessor reliability performance as a function of die location for a 0.25 µm, five layer metal CMOS logic process," in *Proc. IEEE IRPS*, 1999, pp. 1–11.
10. A. D. Singh, P. Nigh, and C. M. Krishna, "Screening for known good die (KGD) based on defect clustering: An experimental study," in *Proc. IEEE ITC*, 1997, pp. 362–369.

**Simulation tools**

11. T. Reiter and L. Filipovic, "ViennaPS: A flexible framework for semiconductor process simulation," *SoftwareX*, vol. 32, 102453, 2025. <https://github.com/ViennaTools/ViennaPS>
12. T. Gustafsson and G. D. McBain, "scikit-fem: A Python package for finite element assembly," *J. Open Source Softw.*, vol. 5, no. 52, 2369, 2020. <https://github.com/kinnala/scikit-fem>

**Machine learning**

13. L. Lu, P. Jin, G. Pang, Z. Zhang, and G. E. Karniadakis, "Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators," *Nat. Mach. Intell.*, vol. 3, pp. 218–229, 2021.
14. S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Comput.*, vol. 9, no. 8, pp. 1735–1780, 1997.
15. T. Nakazawa and D. V. Kulkarni, "Wafer map defect pattern classification and image retrieval using convolutional neural network," *IEEE Trans. Semicond. Manuf.*, vol. 31, no. 2, pp. 309–314, 2018.
16. I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.
17. L. N. Smith and N. Topin, "Super-convergence: Very fast training of neural networks using large learning rates," in *Proc. SPIE*, vol. 11006, 2019.
18. S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, 100804, 2023. (wafer- and lot-level splits)
19. A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," in *Proc. NeurIPS*, 2019.
20. A. Abid *et al.*, "Gradio: Hassle-free sharing and testing of ML models in the wild," arXiv:1906.02569, 2019. (demo)
