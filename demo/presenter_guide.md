# Presenter guide: live demo alongside the slides

A suggested 10–12 minute walk-through. Each step names the slide topic it goes with, the tab to show, what to click and what to say.

Numbers in quotes come from two places:
- the notebook's last full run (`results/summary.json`);
- the featured held-out Edge-Ring wafer 10047, which the demo opens with.

## Before the talk (5 minutes)

1. Open the notebook in Colab and connect a **CPU** runtime. High-RAM is only needed once, while the bundle is first built.
2. Run **Section 0**, then **Appendix B**. After about a minute it prints a `https://….gradio.live` link.
3. Open the link in a new browser tab. For a projector, add `?__theme=light` to the end of the link.
4. Warm up every tab once by clicking through them:
   - In *Wafer screening*, press **Screen wafer**.
   - In *What-if*, press **Run ViennaPS + FEM + Korhonen live**.
5. Keep the Colab tab open. The link only works while the runtime is connected, so disconnect the runtime after the talk.

## Walk-through

| # | Slide topic | Tab | Do | Say |
|---|---|---|---|---|
| 1 | Motivation: the visibility gap | **Overview** | Point at the pipeline row, then the cards. | "A die can pass every Day-0 test while sitting among failing dies. **92.1 %** of the dies with EM risk > 0.5 (67,526 of 73,346) are within ±10 % of the nominal resistance, so Day-0 tests cannot see them." |
| 2 | Data: WM-811K | **Wafer explorer** | It opens on the featured Edge-Ring wafer 10047. Switch the signature to *Scratch*, then *none*. | "These are real production maps. Each passing die gets a local severity *s*, the failing-die density around it. The numbered dies are the ones the notebook sampled. Only passing dies are scored, because those are the ones that ship." |
| 3 | Physics chain | **Die inspector** | Back on wafer 10047, die 0 (s = 0.68), press **Inspect this die**. Walk down the page. | "The lookup matrix turns signature and severity into process parameters: a thinner barrier, a via-CD loss and Cu-fill sticking. ViennaPS gives a thinned side-wall barrier (0.56 nm vs 1.11 nm) and a 4.6 nm fill void. The FEM gives current crowding (J_max 4.2 × j_op), and the critical stress halves to 203 MPa. Korhonen gives void nucleation at **4.4 years**, so the risk is **0.95**. The Korhonen solve is recomputed live and matches the notebook's label exactly." |
| 4 | The gap for one die | **Die inspector** | Read the verdict line. | "The Day-0 line resistance is only **+3.0 %** off nominal, so this die passes, yet its 10-year EM risk is 0.95." |
| 5 | Surrogates | **Die inspector** | Show the table of six surrogates, then the DeepONet figure and the *what the surrogates see* figure. | "The fusion surrogate reproduces the physics in about **3 ms** on this CPU, against **337 ms** for the Korhonen step alone and **220.6 s** per ViennaPS + FEM condition. On held-out wafers its R² is **1.000**; the wafer map alone gives **0.919**. DeepONet predicts the whole stress field σ(x, t) within **2.9 %** and reads the risk off it." |
| 6 | Without the solver's stress channel | **Die inspector** | Point at the two *J,T* rows. | "With only the current-density and temperature profiles (no solver output), fusion still reaches R² **0.997**." |
| 7 | Sensitivity | **What-if** | Drag the severity slider. Set the cap-interface damage to 0, then 2. Tick *show every signature*. | "Risk climbs steeply with severity, while the Day-0 resistance stays inside the window (red band). Changing the modelling assumptions shifts how much risk there is, but not where it is (Section 9.3)." |
| 8 | The physics is real | **What-if** | Press **Run ViennaPS + FEM + Korhonen live** (fast setting, about 5 s). If there is time, select *library resolution* (about 1 min) at s = 0.625. | "This is the same chain, run live. It shows the geometry with the void, the current crowding and the self-heating, and its risk agrees with the library (for Edge-Ring at s = 0.6: 0.91 live vs 0.89). At library resolution and s = 10/16 it reruns a library condition exactly (risk 0.922)." |
| 9 | Screening | **Wafer screening** | Press **Screen wafer** for wafer 10047. Then pick the featured Scratch wafer 24180. Move the threshold and the neighbour count *k*. | "Physics, fusion and map-only risk maps for all 1,855 passing dies. Of the 221 high-risk dies, **all 221** pass the Day-0 resistance check. A neighbourhood rule (at least 3 failing neighbours) ships **119** of them, the map-only surrogate ships **16**, and the fusion surrogate ships **none**." On the Scratch wafer: "here CMP dishing raises the resistance, so **none** of its 149 high-risk dies pass Day-0. The gap depends on the signature, which a Day-0 test alone cannot tell apart." Close with the survival over all held-out dies: **0.974** in good neighbourhoods vs **0.625** in bad ones. |
| 10 | Results summary | **Results** | Show the headline table, then the accuracy table and the visibility-gap figure. | "Everything here comes from the notebook's saved summary, and the gallery holds the notebook's own figures." |
| 11 | Q&A: how to replicate | **Reproduce** | Press **Check the project files on Drive**. | "Part I runs on a CPU High-RAM runtime and Part II on an L4. Every file the notebook reads and writes is listed here, and the caches can be regenerated with the script." |

## If something goes wrong

- **The link stopped working.** The runtime has disconnected. Run Section 0 and Appendix B again to get a new link.
- **The live simulation reports an open circuit.** At extreme severities, the coarse 1 nm grid can pinch the via shut. Use a lower severity, or switch to library resolution.
- **Slow responses.** Every visitor shares one CPU runtime. Close any other tabs that have the demo open.
