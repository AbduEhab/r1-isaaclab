# HANDOFF — R1 thesis project (state as of 2026-12-02)

This file is the single entry point for a new agent picking up this workspace. Read it fully, then read the
documents listed in §2 in order.

---

## 1. Project in one paragraph

Master's thesis project on a **Unitree R1 humanoid (24 joints, NO actuated hands)**. Direction after a long
gap analysis: **"calibrated novelty/change detection over a prior Gaussian-splat map, feeding a risk-aware
planner"** — i.e. a robot that notices the world changed since its map was captured and plans safely around
unmodelled/changed geometry. The concept was **proved in Isaac Sim on 2026-11-26** (see §5). A 300+ paper
literature corpus was built by citation chaining (plus 114 Uni Stuttgart OPUS works). The thesis itself is
**not written yet**; the next big unknown is robustness to localisation error / re-localisation.

Supervisor feedback so far: the literature review needs ~300 papers from the beginning of robotics, with
citation chaining ("children of children") — that has been done (§6).

Hard constraints (from the user):
- R1 has **no movable hands** → no grasping/dexterous-manipulation thesis; handless interaction only.
- **No COLMAP** — use NVIDIA's stack (`gsplat` + Isaac Sim / NuRec).
- **No pure benchmark/dataset theses** — benchmarks only as evaluation protocols inside a method thesis.
- No Sci-Hub or similar; only legitimate access (campus network/VPN/library).

---

## 2. Read order (documents)

Thesis-level docs live in `C:\per\thesis\docs\` and are mirrored in `C:\per\thesis\r1-isaaclab\docs\`.

1. `THESIS_GAPS_2026-11.md` — SOTA survey + 12 gap candidates + ranked thesis options.
2. `RESEARCH_LANDSCAPE_BROAD_2026-11.md` — broader landscape (VLA, world models, loco-manipulation, safety, benchmarks).
3. `THESIS_DEEP_DIVE_HANDLESS_2026-11.md` — all gaps re-examined for a handless R1, 15 ranked gaps.
4. `THESIS_GAP_VERIFICATION_2026-11.md` — **the honest verdict matrix**: most broad gaps are narrowed/closed;
   only Claim A (metric legged feed-forward SLAM) and G2 (calibrated novelty) survive.
5. `THESIS_G2_DESIGN.md` — full method design for the chosen G2 thesis (modules, scenarios, metrics, 12-week plan).
6. `LITREVIEW_G2.md` — literature review for G2 (6 themes, coverage matrix, threats/rebuttals).
7. `NOVELTY_PROOF_RESULTS.md` — **the Isaac Sim concept-proof results** (§5).
8. `LITERATURE_CORPUS.md` — the 414-entry corpus: how it was built and maintained.
9. Repo docs worth knowing: `DEPLOY.md`, `VGGT_SLAM.md`, `SPLAT_WAREHOUSE.md`, `SPLAT_MAP.md`, `NAVIGATION.md`,
   `WAREHOUSE.md`, `PAPER_NOTES.md`, `TRAINING.md`, `TROUBLESHOOTING.md`, `INSTALL.md`, `CONTAINER.md`.

---

## 3. Workspace map

```
C:\per\thesis\
  r1-isaaclab\          git repo (thesis code)  remote: https://github.com/AbduEhab/r1-isaaclab
  docs\                 thesis-level documents (see §2)
  literature\           literature corpus (414 entries, 331 PDFs, 83 missing, scripts at repo scripts/literature)
  runs\                 experiment artifacts (outside git):
    novelty_proof\        live/prior captures + analysis (concept proof)
    splat_flycam\         empty-warehouse flyover capture + trained splat (200k Gaussians)
    warehouse_splat\      first walkthrough capture + splat
    vggt\                 VGGT-SLAM outputs
    r1\                   old R1 splat pipeline artifacts
  tools\
    IsaacLab\             *.bat launchers (capture_walk, capture_flycam, capture_novelty, capture_novelty_prior)
    vggt-slam\            VGGT-SLAM clone, Dockerfiles, run_gsplat_*.bat
  .venv\                Python venv used for analysis scripts (has numpy, scipy, matplotlib, requests)
  .edge_profile\        Edge profile used for the failed university-login attempt (CDP port 9222)
  data\                 VGGT warehouse datasets/meta (also gitignored in repo)
  gsplat_cache\         torch_extensions JIT cache mounted into the gsplat container
```

Repo commit history (latest first, remote `main`):
```
ea4d4a8 OPUS harvest: +114 Uni Stuttgart works, corpus at 414 entries / 331 PDFs
bf98464 Portable downloader for the 83 paywalled papers
02d01a6 Citation-chained literature corpus: 300 papers, 166 OA PDFs
89f8f22 Isaac Sim concept proof: novelty detection vs prior splat map (results)
dbf6522 Literature review for G2
714413d Elaborate G2 design (Argos-aware)
a599616 Remove pure benchmark theses
206d020 Handless-R1 deep dive
9193667 Broader research landscape
e6e704e Gap verification
547bad9 (earlier) deployed distilled R1 policy, navigation stack, docs
```

Git identity used for commits: `-c user.name="Mohamed" -c user.email="moabde1@emea.corpdir.net"`.

---

## 4. Environment / how things run

- **Isaac Sim 6.2** at `C:\isaac-sim`; run scripts with `C:\isaac-sim\python.bat <script>`.
  Env vars: `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`, `PYTHONUNBUFFERED=1`.
  Warehouse asset load takes several minutes but is cached; start via the `.bat` launchers in
  `tools\IsaacLab\` (do not run multiple sims at once).
- Isaac tasks registered by `r1_isaaclab`: `Isaac-Velocity-Flat-R1` (base walk), `-Deploy`, `-Deploy-Distill`,
  `-Deploy86`, `-Nav`.
- **Analysis venv**: `C:\per\thesis\.venv\Scripts\python.exe` (numpy/scipy/matplotlib/requests/pypdf).
- **Docker** (for gsplat): `C:\Program Files\Docker\Docker\resources\bin\docker.exe`; image **`gsplat:25.10`**
  built from `tools\vggt-slam\Dockerfile.gsplat` (nvcr.io/nvidia/pytorch:25.10-py3 + `gsplat==1.5.3`).
  Standard mount set:
  `-v C:\per\thesis\runs:/data -v C:\per\thesis\r1-isaaclab\scripts\splat:/code -v C:\per\thesis\gsplat_cache:/root/.cache/torch_extensions -e TORCH_CUDA_ARCH_LIST=8.6`.
- **VGGT-SLAM** runs in its own containers, see `docs/VGGT_SLAM.md`; image and `.bat` in `tools\vggt-slam\`.
- Hardware: RTX A5000 Laptop 16 GB; Docker must be running; host has a **TLS-inspecting corporate proxy**
  (python requests needs `--insecure`/`verify=False`; see literature downloader).

---

## 5. Concept-proof results (already achieved — do not re-run unless needed)

Setup: prior map = empty warehouse captured from **72 viewpoints** (640×480 RGB-D, camera 2.45 m, 20° down)
plus a **200k-Gaussian splat** trained on the flyover capture; live pass = same 72 viewpoints with **4 new
static boxes** (0.6–1.2 m). Novelty = live depth nearer than prior depth by `max(0.15 m, 0.03·z)` →
back-projection → 2D connected components. Planner = A* (10 cm grid, robot radius 0.35 m).

Results (all verified in-session):
- Detection: **4/4 objects**, precision **1.00**, recall **1.00**, **0 false-positive pixels/frame**,
  GT footprint coverage 100/100/99/97 %; per-frame detection 0.66 (multi-frame accumulation gives 4/4).
- Planning: stale map path 10.00 m with **32 collision cells**; novelty-aware path 10.84 m with **0**.
- Noise sweep (σ = k·z²): k=0.001/0.002/0.003 → 1009/8669/18856 FP px/frame and unstable fixed-threshold
  precision → motivates the *calibrated* threshold (the actual thesis claim).
- **Negative result:** rendering the prior splat from novel viewpoints fails (2.09 M residual points,
  521 clusters, P=0.00 R=0.25) because splat render noise dominates; the working run stores depth
  observations with the map (a fair map-vs-reality test).

Artifacts: `runs\novelty_proof\{live, prior, analysis}\` (+ `analysis/planning_summary.png`,
`overlay_live_*.png`, `noise_sensitivity.png`, `planning_eval.json`, `depth_prior_detections.json`).
Scripts: `scripts/capture_novelty_live.py` (live & `--empty` prior), `scripts/splat/novelty_depth_prior.py`,
`scripts/novelty_nav_eval.py`.

**Critical camera-convention gotchas** (cost hours):
- Captured pose is in Isaac "world" convention (forward +X, up +Z); gsplat needs OpenCV. Convert with
  `c2w_cv = c2w @ D_CV` where `D_CV = [[0,0,1,0],[1,0,0,0],[0,-1,0,0],[0,0,0,1]]` (see `train_gsplat_warehouse.py`).
- **Image-x increases to the robot's left** in this convention: back-projection must negate the x term
  (`x_cam = -(u-cx)/f*z`) and GT polygon projection must negate u too. Detection "worked but mirrored" until this.
- gsplat `rasterization` expects **activated** values: `sigmoid(opacity)`, `exp(scale)`, normalized quats,
  clamped colours. Passing raw logits silently renders black.
- Training data must come from poses the splat was optimised against, or render noise swamps the residual.

Other existing assets/results:
- **Deployable distilled walker**: `deploy/runs/r1_distilled` (83-obs, no base-linear-velocity, 0 % flight at
  0.3/0.5/0.7 m/s → 0.302/0.462/0.629 m/s; `check_policy.py` 13/13). Runner: `deploy/r1_policy_runner.py`.
- Reference public policy: `deploy/runs/unitree_reference` (13/13, 0.439 m/s, 0 % flight).
- **VGGT-SLAM 2.0** working in Docker (`tools/vggt-slam`): tight 40-frame loop ATE 0.228 m, wide 70-frame
  loop ATE 0.918 m, arbitrary scale 3.79/4.47, 3 submaps, 0 loop closures. See `docs/VGGT_SLAM.md`.
- Warehouse sim: 24×39 m, 793 colliders, forklifts; `r1_isaaclab/warehouse.py` (`ENVS`, `spawn`,
  `spawn_conveyors`, `Occupancy` with A*), navigation stack docs `NAVIGATION.md`.
- Splat of empty warehouse: `runs/splat_flycam/final/gsplat_model.npz` (200k Gaussians, final loss 0.0230),
  `warehouse_splat.ply`, videos `warehouse_splat_walkthrough.mp4`.

---

## 6. Literature corpus (deliverable to the supervisor)

Location: `C:\per\thesis\literature\` (metadata + PDFs; metadata copies also committed under repo `docs/`).

- **414 entries, 331 PDFs**, spanning 1968–2026:
  - 300 from OpenAlex **citation chaining**: ~105 curated seeds across 13 themes → ancestors (3 209
    candidates) → children (4 010) → children of children; per-theme quotas keep it balanced.
  - **+114 open-access works from OPUS** (`elib.uni-stuttgart.de`, DSpace 8.5 REST API; the web UI is
    anti-bot-walled but the API works): 34 doctoral / 33 master / 13 bachelor theses, 32 articles, 1 preprint,
    1 study thesis (54 from 2025–2026). Tagged `theme=stuttgart_opus`, `provenance="elib (<query>)"` so they
    can be included/excluded as a group.
- **83 original papers still have no PDF** — mostly IEEE (16 ICRA, 5 IROS, T-RO, RAM), Springer LNCS, IJRR, RSS.
  OPUS does not hold these. This is the main open literature task.
- Files: `papers.json`/`papers.csv` (theme, provenance, year, venue, citations, DOI, OA url, local PDF),
  `bibtex.bib`, `by_theme/*.md` (14 reading lists), `missing_papers.csv` + `missing_pdfs.csv`,
  `_cache/` (raw OpenAlex responses), `elib_harvest_log.csv`.
- Scripts (repo `scripts/literature/`): `build_literature.py`, `download_pdfs.py`, `fetch_missing_pdfs.py`,
  `hunt_oa_pdfs.py`, `harvest_elib.py`, `download_missing_pdfs.py`.
- **Portable downloader for the 83** (run on a campus-connected machine):
  `C:\per\thesis\literature\download_missing_bundle.zip` → unzip, `pip install requests`,
  `python download_missing_pdfs.py --list missing_papers.csv --out pdfs` (flags: `--check`, `--proxy
  http://proxy.ub.uni-stuttgart.de:3128`, `--insecure`, `--limit N`). It resolves DOI → Crossref PDF links →
  publisher patterns, saves with corpus filenames, writes `download_results.csv`, `failed.txt`,
  `manual_todo.txt` (IEEE often still needs a manual click even on campus).
- Note: the user's VPN client at Uni Stuttgart failed to connect (Cisco Secure Client installed; agent
  running; `vpncli state` = "Unbekannt"; certificate/agent issue unresolved). The Edge profile
  `C:\per\thesis\.edge_profile` (CDP 9222) was used for the login attempt; Shibboleth route never confirmed.

---

## 7. Thesis status and next steps (priority order)

**Status:** plan + gap analysis + literature review + concept proof done. **No thesis prose written yet.**
Claim wording (from verification doc): not "we do change detection" (scooped by GS-LTS / Argos-SLAM); the
claim is **calibrated novelty scores with a false-safe guarantee, consumed by a risk-aware planner**, for a
handless humanoid; plus negative change and a hazard evaluation protocol.

1. **Go/no-go robustness experiment (most urgent).** Inject pose error (±5 cm, ±1°) and re-localise into the
   prior map instead of using same-viewpoint prior. If detection/planning survives → G2 viable as designed.
   If not → pivot the main claim to **Claim A** (contact-anchored metric feed-forward SLAM for a legged
   humanoid: VGGT-SLAM 2.0 + foot-contact/IMU scale anchoring; strongest verified gap in the corpus).
   Deliverable: a results doc like `NOVELTY_PROOF_RESULTS.md`, with curves vs pose error.
2. **Formal calibration.** Split-conformal calibration over multiple episodes/scenarios; report empirical
   false-safe rate vs target α, ECE/reliability; per-metre false-alarm rate. This is the core novelty; the
   current threshold sweep is only a placeholder.
3. **Scenario matrix.** Add negative change (removed pallet), dynamic actor (forklift), lighting change,
   degraded prior map. ≥ 8 scenarios × ≥ 30 episodes, randomized; baselines: fixed threshold, GS-LTS-style,
   Argos-style (if code available), SemSafe-3DGS-style static-map planner, oracle. Statistics: bootstrap CIs,
   3 seeds, pre-registered primary metric.
4. **Embodiment integration.** Replace A* with the distilled R1 walker + runtime safety shield (stop/replan
   if predicted risk > δ); measure interventions and hazard contacts.
5. **Splat-render path.** Decide: store depth observations with the map (current working choice) vs fix splat
   rendering (more training views / NuRec / GaussGym-style renderer) vs calibrate render error. Document the
   negative result and its implications.
6. **Thesis writing.** Chapters: 1 intro, 2 related work (from `LITREVIEW_G2.md` + corpus), 3 method, 4
   experiments, 5 calibration/guarantees, 6 limitations/discussion, 7 conclusion. Map each experiment to a
   chapter; keep OPUS theses clearly marked as local/secondary sources.

**Open questions for the user:**
- Is the physical R1 available for a hardware-validation chapter, and does `LowState` expose usable joint
  torque estimates? (Decides handless-interaction feasibility and hardware validation.)
- Should the thesis main claim be G2 as designed, or Claim A (metric SLAM) with G2 as a chapter?
- Should `stuttgart_opus` theses stay in the corpus/related work? (They are marked and filterable.)

---

## 8. Do-not list (hard-won)

- Do **not** re-introduce COLMAP anywhere; the NVIDIA gsplat + sim GT poses pipeline is the accepted one.
- Do **not** build the thesis as a pure benchmark/dataset (user explicitly rejected this).
- Do **not** claim "first change detection in splat maps" (GS-LTS, Argos / Argos-SLAM Oct 2026 exist) or
  "first splat navigation" (Splat-Nav, SemSafe-3DGS).
- Do **not** use Sci-Hub; the 83 missing PDFs are to be fetched via campus network/library access.
- Do **not** change camera-convention code without re-running the concept proof; the sign flip is subtle.
- Do **not** run two Isaac Sim instances simultaneously (asset load + GPU memory).

---

## 9. Quick commands

```powershell
# concept proof (if ever needed; ~10 min each with warehouse load)
C:\isaac-sim\python.bat C:\per\thesis\r1-isaaclab\scripts\capture_novelty_live.py
C:\isaac-sim\python.bat C:\per\thesis\r1-isaaclab\scripts\capture_novelty_live.py --empty --out C:\per\thesis\runs\novelty_proof\prior
C:\per\thesis\.venv\Scripts\python.exe C:\per\thesis\r1-isaaclab\scripts\splat\novelty_depth_prior.py
C:\per\thesis\.venv\Scripts\python.exe C:\per\thesis\r1-isaaclab\scripts\novelty_nav_eval.py

# corpus maintenance
C:\per\thesis\.venv\Scripts\python.exe C:\per\thesis\r1-isaaclab\scripts\literature\harvest_elib.py      # idempotent OPUS re-harvest
C:\per\thesis\.venv\Scripts\python.exe C:\per\thesis\r1-isaaclab\scripts\literature\download_pdfs.py      # OA refresh + README/orphan cleanup

# missing 83 (campus-connected machine)
unzip download_missing_bundle.zip; pip install requests
python download_missing_pdfs.py --list missing_papers.csv --out pdfs --limit 5   # smoke test
python download_missing_pdfs.py --list missing_papers.csv --out pdfs             # full run
```

After the download run: copy PDFs into `C:\per\thesis\literature\pdfs\`, then update `papers.json`
(`pdf` field) and rebuild indexes (run `harvest_elib.py` or a merge script; keep `missing_papers.csv` in sync).

---

## 10. Where the thesis document lives

There is **no thesis draft yet**. `C:\per\thesis\docs\REPORT.md` is the project report; the documents in §2
are the research base. The concept-proof results doc is the only complete "experiment write-up" and should be
the template for the experiment chapters.
