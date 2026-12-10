# Interactive demo: Closing the Visibility Gap

A Gradio app that shows the project's workflow and results live:
WM-811K wafer maps → lookup matrix → ViennaPS → scikit-fem → Korhonen PDE → CNN-LSTM fusion / DeepONet surrogates → screening.

It runs on a **CPU runtime**: no GPU is needed.

## Files (`AI4Semi_Project/demo/`)

| File | What it is |
|---|---|
| `app.py` | The Gradio app (7 tabs). `build(bundle, proj)` returns the app; `python app.py --share` also launches it. |
| `em_physics.py` | Lookup matrix, local severity, physical constants, Korhonen solver and die labelling. Verbatim copy of notebook Sections 0.2, 2.1, 2.2, 3.2, 4.1 and 4.2. |
| `em_sim.py` | ViennaPS topography and scikit-fem field solver. Verbatim copy of Sections 3.1 and 3.2. Only imported by the live-simulation button. |
| `em_models.py` | Surrogate architectures and the model input tensor. Verbatim copy of Sections 6.1 and 5.2. |
| `make_demo_bundle.py` | Builds `demo_bundle.pkl` from the project caches (run once). |
| `demo_bundle.pkl` | The demo's data. It holds the simulation library, about 25 held-out test wafers per signature with their physics labels, the six trained surrogates, `results/summary.json` and the notebook's figures. |
| `presenter_guide.md` | A suggested walk-through for a presentation. |

## Running it

**From the notebook:** run Section 0, then Appendix B.
- Appendix B installs Gradio (and ViennaPS and scikit-fem if they are missing).
- On the first run it builds the bundle. This needs a *CPU High-RAM* runtime once, because the 4.85 GB label file is read; it takes 1–2 minutes.
- It then prints a public `https://….gradio.live` link, which works while the runtime stays connected.
- For a projector, add `?__theme=light` to the link to get the light theme.

**From a shell** (for example a Colab terminal):

```
cd /content/drive/MyDrive/AI4Semi_Project/demo
python make_demo_bundle.py --proj /content/drive/MyDrive/AI4Semi_Project   # first time only
python app.py --share
```

Requirements: `numpy scipy pandas matplotlib torch gradio`. The live-simulation button also needs `ViennaPS` and `scikit-fem`.

## Tabs

| Tab | Shows | Computed live |
|---|---|---|
| **Overview** | Pipeline and headline numbers | – |
| **Wafer explorer** | Held-out WM-811K wafers, the local severity map and the 12 sampled passing dies | Severity map |
| **Die inspector** | One die end to end: process parameters, structure and fields, interface profiles, Korhonen stress evolution, risk, Day-0 resistance shift. Also all six surrogates (with CPU timing), the DeepONet stress field against physics, and the model inputs. | Korhonen solve, all surrogates |
| **What-if** | Risk, Day-0 resistance shift and nucleation time against severity, for any signature and for changed assumptions (cap-interface damage, critical stress, lognormal shape). One button runs ViennaPS + FEM + Korhonen live, either fast (1.0 nm grid, 200 rays, about 5 s) or at the library's resolution (0.5 nm, 1000 rays, about 1 min; it reproduces the library exactly). | Korhonen solves; optional ViennaPS + FEM |
| **Wafer screening** | Physics, fusion and map-only risk maps of every passing die on a wafer; survival by neighbourhood; Day-0 shift against risk; screening rules compared | Korhonen for every passing die, surrogates |
| **Results** | Tables from `results/summary.json`, the visibility-gap plot and the notebook's figures | – |
| **Reproduce** | Sections, runtimes and files of the notebook; a button that checks the Drive files | File check |

## Notes

- **The physics is the notebook's code.**
  - `em_physics.py`, `em_sim.py` and `em_models.py` were copied cell-for-cell from the notebook.
  - On load, the app checks that the library grid and constants match the notebook's hand-over file.
  - The Die inspector shows that a live recomputation reproduces the cached label.
- **What runs live.** The Korhonen solve and every surrogate run live. The ViennaPS + FEM step comes from the 145-condition simulation library (220.6 s per condition at 0.5 nm and 1000 rays), as in the notebook. The live-simulation button reruns the whole chain for one condition, either fast at a coarser resolution or at the library's own resolution.
- **Timings.** All demo timings are for the CPU of the connected runtime. The notebook's GPU latencies are in the Results tab.
- **The geometric screening rule** in the Wafer screening tab is a simple neighbourhood baseline, shown for illustration. The notebook does not evaluate it.
