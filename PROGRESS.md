# PROGRESS.md — Advent of TabPFN-4 Door 17 (`AeroPFN`, Give Tabby Limbs)

## Goal
Build **AeroPFN**: real-time zero-shot adaptive UAV control in `MuJoCo-drones-gym` + validation on real physical flight data (Caltech Neural-Fly & CMU AirLab ALFA) combining stacked 1-call `TabPFN-3.5-Fast` GPU residual dynamics with `TabPFN-4` failure triage, strict safety/telemetry audits, interactive dashboard, and walkthrough video.

## Constraints
- **Hosted TabPFN-4 Quota:** Phase 0 spent **0 tokens** (`27,433,025`); Phase 1 real-hardware benchmark (`src/run_real_uav_bench.py`) spent **444,000 / 500,000** (`27,877,025 / 50,000,000`, `22,122,975` monthly remaining); Phase 2 & Phase 3 spent **0 tokens** (`27,877,025 / 50,000,000` verified unchanged).
- **MacBook Safety (Apple M2, 8 GB RAM):** Keep all heavy MuJoCo physics / GPU TabPFN-3.5 inference on **Colab T4** (`door17-p0-probe`), terminate runtimes immediately after completion (`No active sessions found`), and run local Python/tests with `OMP_NUM_THREADS=1`.
- **Neural-Fly License Hygiene:** Caltech `aerorobotics/neural-fly` is personal/educational use only — NEVER commit or redistribute any Neural-Fly CSVs or fitted caches; keep raw files strictly under gitignored `data/raw/` fetched via `src/fetch_real_uav_data.py`.
- **Secrets:** Never print, echo, log, or commit `TABPFN_TOKEN`, `HF_TOKEN`, or `.env`.
- **Isolation:** Keep `~/Desktop/advent_door08_thinking/`, `~/Desktop/advent_door10_tinsel/`, `~/Desktop/advent_door15_tabpfn_rel_pp/`, and `~/Desktop/prior labs/` untouched.
- **Stop Rule:** Phase 3 complete & staged cleanly on local `main`; STOP before adding GitHub remote or running `git push`.

## Done
- Initialized workspace scaffold, `.gitignore`, `pyproject.toml`, `Makefile`, Python 3.12 `.venv`, `.env` (`TABPFN_TOKEN`), and `colab/phase0_driver.py` + `colab/phase0_t4_probe.py`.
- Ran complete Colab T4 verification (`door17-p0-probe`: `Tesla T4 | torch 2.14.1+cu130 | mujoco 4.2.0 | tabpfn 10.5.0`):
  - Physics & EGL: `hover_thrust_balance_abs_err = 5.55e-17`, `payload_mass_plus40_qpos_max_diff = 0.0`, `smoke_track.png` & `smoke_fpv.png` (`480x640x3` RGB) + `obs["rgb"]` (`(1, 48, 64, 3)`) visually verified.
  - TabPFN-3.5-Fast (`V3_5_FAST`) T4 Roofline: `compile=True` achieved `28.97–30.77 ms` median (`30.25–38.16 ms` p95) flat across `N=180..12,000` (6.3× faster than Native MultiTarget `183.53–189.91 ms`); refit `310.21–441.68 ms`; recommended real-time control frequency **`24 Hz`** (`41.67 ms` period > `38.16 ms` p95).
  - Terminated Colab cleanly (`No active sessions found on server.`).
- Implemented `aeropfn/real_uav.py` and `src/fetch_real_uav_data.py`, locking `results/data_manifest/real_uav_manifest.json` (Neural-Fly `0ed5024` 41 flights / 186,357 rows, `[qx,qy,qz,qw]` error `7.47e-4` vs `2.00`, `210` low-wind base rows & `>= 2.0 s / >= 100`-sample guard band; CMU ALFA 47 sequences / 46 labeled + 29 No-Emergency-Reaction subset on 5 Hz backward `merge_asof` grid with `0` NaNs and strict date-disjoint splits).
- Created `tests/test_phase0.py`; verified `OMP_NUM_THREADS=1 make verify` (**`4 passed in 13.45s`**, zero DeprecationWarnings), `make audit-secrets`, `colab sessions` empty, and `tabpfn_client.get_api_usage()` = `27,433,025 / 50,000,000` (`0` tokens spent).
- Implemented full **Phase 1 `aeropfn` library** (`wrappers.py`, `baselines.py`, `controller.py`, `safety.py`), including exact algebraic `H(z)` residual EMA (`b=0.25`), `NominalDSLPID` feedforward, verified `CF2X_MIXER_B_INV` 4-motor isolation (`persistence_steps=2`, `83.3 ms` delay, `eta_hat` reallocation + `g_rot=0.0` decoupling), calibrated conformal safety gating (`u_gate=3.0`), and `K=30` delayed-swap (`8` steps) online TabPFN-3.5-Fast adaptation (`32–34 Hz` on T4).
- Ran **Phase 1 Real Physical UAV Hardware Benchmark** (`src/run_real_uav_bench.py` -> `results/eval/phase1_real_uav.json`, `results/eval/token_ledger.jsonl`, **`444,000 / 500,000` tokens** across 37 calls, 100% prediction-cached locally):
  - **Track 1 (Caltech Neural-Fly, `70wind` & `70p20sint` 20-shot):** `TabPFN-4` achieved `2.3582 N` (`0.095g`, `R²=0.1885`, `cov90=0.869`) on `70wind` and `2.5707 N` (`R²=0.5005`, `cov90=0.911`) on `70p20sint`, beating `Ridge` (`3.1216 N` / `3.1855 N`) and `LightGBM` (`3.4329 N` / `3.0163 N`); on `Intel -> Custom` `20-shot 100wind` `TabPFN-4` led at `3.0208 N` (`R²=0.3437`, `cov90=0.848`) vs `Ridge 3.3655 N` / `LightGBM 5.1620 N` (honest miss on in-domain `100wind` `20/50-shot` where Ridge won `3.6681 / 3.1344 N` vs TabPFN-4 `4.7207 / 6.6940 N`).
  - **Track 2 (CMU ALFA, `22,840` 5 Hz rows, `36` fault / `10` nominal):** `TabPFN-4` 0-shot achieved `ROC-AUC=0.8950 / PR-AUC=0.7658` vs `RF 0.8457 / 0.6781` and `LGBM 0.8227 / 0.6672`; Full Set recall **`94.4%` (`34/36`)**, **`1.876 s`** ADD, **`13.2 s`** MDD vs LGBM `83.3% / 2.873 s / 28.4 s` and RF `69.4% / 2.608 s / 50.4 s`; No-EMR (`19` flights) recall **`89.5%` (`17/19`)**, **`3.329 s`** ADD vs LGBM `73.7% / 5.443 s` and RF `47.4% / 6.378 s`.
- Ran clean **Colab T4 Phase 1 Closed-Loop Sim Suite** (`door17-p1-sim`, `colab/phase1_sim_bench.py`, terminated immediately with `No active sessions found`):
  - **Block 1 (`AeroPFN-Direct`):** `100.0%` survival (`5/5`), `0.5385 m` RMSE, `32.8 Hz`.
  - **Block 2 (`HoverAviary`, 7 controllers × 4 regimes × 10 seeds):** `snowstorm` `AeroPFN-Online+Safety` **`100.0%` (`0.6432 m`, `p=0.0` vs PID `90% / 0.8951 m`)**; `payload_40` **`100.0%` (`0.8500 m`)** (`EFRLS 100% / 0.7374 m`); **`rotor_fault_m0 (-30%)` `AeroPFN-Online+Safety 100.0%` (`0.5953 m`) vs ALL 6 OTHER CONTROLLERS `0.0%`**; `compound_unseen` in `HoverAviary` (`0.40 rad` box) `0.0%` across all 7 controllers (`AeroPFN` still isolated M2 `10/10` at `83.3 ms`).
  - **Block 3 (`FlyThroughAviary`, 15s):** `FT snowstorm` **`AeroPFN-Online+Safety` `100.0%`, `1.8/5` waypoints (best overall)**; `FT compound_unseen` **`100.0%` survival** (vs `60%` PID, `80%` EFRLS/LGBM/Meta).
  - **Block 4 (Safety & 4-Motor Isolation):** `rotor_fault_m0` `0.0% -> 100.0%`; **`100.0%` (`16/16`)** isolation accuracy across Motors `0..3` at **`83.33 ms`** median delay (`14/16` survival, **`0/26` false alarms** across nominal/snowstorm/payload).
  - **Block 5 (FPV Pixels):** `FPV_Raw256_Flow` **`100.0%` survival (`0.3639 m`, `32.1 Hz`)** vs `FPV_Raw256_Static` **`0.0%`** and `FPV_PCA24_Flow` `20.0%`.
  - Saved 4 `1280x480` EGL keyframe PNGs (`results/eval/sim_keyframes/*.png`) & 4 MP4 flight clips (`exports/sim_clips/*.mp4`); verified via `read_file` & `tests/test_phase1.py`.
- Completed **Phase 2 Packaging Sprint (0 API tokens, 0 Colab runs):**
  - Promoted all 4 `1280x480` MP4 clips + generated `640x240` (`34`-frame, `952.6 KiB`) looping `assets/clips/hero_rotor_fault.gif` (`assets/clips/` total `3.87 MiB <= 4 MiB`), plus promoted all 4 keyframe PNGs to `assets/keyframes/`.
  - Built `src/make_figures.py` generating 6 dark-slate 300-DPI figures (`assets/figures/fig1..fig6.png`), visually inspected all 6 via `read_file` with zero overlapping labels or clipped text.
  - Built `.streamlit/config.toml` and 4-tab **"Pine's Flight Deck"** dashboard (`app/aeropfn_app.py`) running in 100% Instant Zero-Key Mode (Matplotlib, interactive clips/keyframes, regime & T4 Hz-budget explorer, Neural-Fly/ALFA switcher, 37-call `444k` token ledger, and honest limitations).
  - Authored `README.md`, minimal `requirements.txt`, updated `Makefile` (`figures`, `verify`, `dashboard`, `.streamlit/` in `audit-secrets`), and added `tests/test_phase2_app.py` (including full interactive `AppTest` transitions across all tabs/selectors).
  - Confirmed `OMP_NUM_THREADS=1 make verify` (`13 passed`, 0 warnings), `make audit-secrets`, `colab sessions` empty, and `get_api_usage()` unchanged at `27,877,025 / 50,000,000`.
- Completed **Phase 3: Studio `Ryan` Walkthrough Video, Matching YouTube Thumbnail & Clean Local Git Staging (0 TabPFN tokens):**
  - Authored `src/video_script.py` -> `docs/video_script.md` (`379` spoken words, 7 beats) and synthesized 14 chunks with `Qwen3-TTS-12Hz-1.7B-CustomVoice` (`Ryan`) on Colab T4 (`door17-tts`, terminated immediately with `No active sessions found`).
  - Built `src/render_walkthrough_video.py`, captured 1080p Playwright clips of `app/aeropfn_app.py` (Tab 2/3/4 with zoomed contact sheets), composited all 4 real MuJoCo clips (`1760×660`) + 5 figures + outro card, and mastered `exports/aeropfn_door17.mp4` (`1920×1080`, `30 fps`, `H.264 + AAC 48 kHz stereo`, `194.87s`, `35.53 MB`, `av_sync_delta_s = 0.0333s`, `-14.2 LUFS` EBU R128); visually inspected 5 extracted QA frames via `read_file`.
  - Built `src/make_thumbnail.py` -> `assets/thumbnail_door17.png` (`1280×720`, `567.1 KB < 2 MB`, clear bottom-right timestamp corner), visually verified at full & `320×180` mobile preview via `read_file`.
  - Added clean `pytest.mark.skipif(not RAW_UAV_AVAILABLE)` gating ONLY on `test_real_uav_loaders_live_guards` in `tests/test_phase0.py` for zero-key fresh-clone portability, initialized local git on `main` (`Nishant bhati`), and verified both local and fresh-clone `OMP_NUM_THREADS=1 make verify`.
- Completed **Phase 3B: Robotics-Lab Documentary Video Audit & Studio Upgrade (`0` TabPFN tokens, `0` Colab runs):**
  - Audited prior render (`audit_before_cs.png`, 39 frames + per-second RMS tail): identified permanent 7-pill top banner + subtitle collisions over ALFA/Roofline/Ledger charts, motionless `12–20 s` static figures, letterboxed `1760×660` sim clips with no fault-onset callout, Tab 2 scroll clipping, flat single-chord bed, `1.06×` slightly rushed pace, and abrupt tail drop (`-61.89 dB`).
  - Upgraded `src/video_script.py`, `docs/video_script.md`, and `src/render_walkthrough_video.py`: full-bleed `1820×682` cinema sim framing + `0.6 s` Motor-0 fault pulse + snowstorm→flythrough cutaway + outro live drone PiP (`400×150`); `2×` supersampled (`3840×2160`→Lanczos `1920×1080`) Ken Burns drift + progressive panel spotlights across `fig1/2/3/4/6`; re-captured `tab2_lab_clean.mp4` inside `1740×820` rounded engineering browser bezel; replaced bulky top bar with sleek `3 px` animated bottom progress hairline + chapter ticks, fade-in/out lower-thirds, and safe bottom captions; tuned `Ryan` to `1.035×` (`15 ms` cosine micro-fades), evolving `420 Hz` low-pass `Cmaj9→Am9→Fmaj9→G6sus4` underscore with RMS ducking + beat whooshes + Motor-0 telemetry chime, and smooth `1.35 s` musical outro resolution (`tail_rms`: `-15.88 → -19.49 → -45.65 dB`).
  - Verified upgraded `exports/aeropfn_door17.mp4` (`1920×1080` `30 fps` H.264 High `crf 17` + AAC `48 kHz` stereo `192k`, `199.03 s` [`3:19`], `68.21 MB`, **`av_sync_delta_s = 0.0000 s`**, **`-14.1 LUFS`**, **`LRA 3.1 LU`**, **`Peak -1.0 dBFS`**, fixed Beat 3 timestamp `1:01`) via full 41-frame contact sheet (`audit_after_cs.png`) + 6 full-res `1920×1080` QA frames (`qa1..qa6.png`) with zero visual overlaps or defects.

## In progress
- Phase 3B documentary video upgrade complete and committed cleanly on local `main` — awaiting user review, YouTube URL, and push approval.

## Decisions
- **Control Frequency (`24 Hz`):** At `48 Hz` (`20.83 ms` budget), T4 `TabPFN-3.5-Fast` (`29–38 ms`) would overrun every control tick; `ctrl_freq = 24 Hz` (`41.67 ms` budget, `sim_freq = 240 Hz`, 10 physics substeps/tick) accommodates every stacked `compile=True` p95 inference inside real time, while `310–442 ms` online KV-cache refits must remain asynchronous/event-triggered.
- **Inference Packing:** Use stacked 1-call `(N*6)` regression (`~29–31 ms`) rather than Native MultiTarget `(N, 6)` (`~184–190 ms`) for ~6.3× lower closed-loop latency while extracting point + `[0.1, 0.5, 0.9]` quantiles in a single forward pass.
- Use `colab upload` for ephemeral `.env` delivery to `/content/.env` (and delete `/content/.env` before stopping) so tokens never appear in CLI arguments or shell logs.
- **Algebraic Q-Filter Residual EMA (`b=0.25`):** Filter `(a_obs - a_nom)` identically instead of velocity-only EMA smoothing, canceling spurious `(H(z)-1)*a_nom` maneuver phase lag (`StaticLGBM` nominal takeoff survival rose `0% -> 100%` on local 6DoF).
- **Slim Zero-Key Deployment:** Keep `requirements.txt` free of heavy GPU wheels (`torch`, `mujoco`, `tabpfn`) and enforce via AST test in `tests/test_phase2_app.py` that `app/aeropfn_app.py` never imports raw data or keyed API SDKs, enabling instant Streamlit Cloud deployment alongside tracked `assets/clips/` (`3.87 MiB`).

## Known bugs / Blockers
- None.

## Next step
- Wait for user review, YouTube URL for `README.md`, and approval before adding GitHub `origin` and running `git push`.
