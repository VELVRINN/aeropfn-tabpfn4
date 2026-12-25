# AeroPFN: Give Tabby Limbs — Real-Time Adaptive Flight & Sim-to-Real UAV Control

> **Advent of TabPFN-4 · Door 17 ("Give Tabby Limbs")** · *Built with PriorLabs-TabPFN* · Author: **Nishant bhati**

[![Watch the 3:19 AeroPFN Walkthrough Video on YouTube](assets/thumbnail_door17.png)](https://youtu.be/Os0ltFS-pHw)

- **Walkthrough Video (3:19, 1080p):** https://youtu.be/Os0ltFS-pHw
- **Public Repository:** https://github.com/VELVRINN/aeropfn-tabpfn4

![Mid-flight Rotor M0 (-30%) Recovery: Nominal DSL PID (Left, Crashed) vs. AeroPFN-Online + B_inv Safety (Right, 100% Survival)](assets/clips/hero_rotor_fault.gif)

---

### What Does TabPFN Control or Sense, and Where?

**AeroPFN** pairs **two execution tiers** so TabPFN operates **inside a real-time 24 Hz closed-loop quadrotor physics controller** (simulation) *and* **on two public real-flight hardware benchmarks** (physical logs):

1. **In Closed-Loop 3D Physics Simulation (`MuJoCo-drones-gym` Crazyflie 2.X, Colab Tesla T4, 0 API Tokens):**
   - **What TabPFN Senses & Controls:** An **on-policy `TabPFN-3.5-Fast` (`V3_5_FAST`)** model ingests causal inertial + motor-RPM residual features (`16` dims state+RPM, or **`256` raw 16×8 grayscale + optical-flow FPV pixels**) via **1-call Target-ID Stacking (`N × 6`)** to predict the 6D unmodeled aerodynamic/inertial disturbance residual `r_hat = [a_dist_world, tau_dist_body]` plus calibrated **`[q10, q90]`** conformal uncertainty bounds in **`~30.8 ms` median (`< 41.67 ms` @ 24 Hz)** — and in `AeroPFN-Direct` / `FPV_Raw256_Flow` directly outputs all **4 normalized motor RPM commands** end-to-end without PID (`32.1–32.8 Hz`).
   - **How It Keeps the Drone Alive Mid-Flight:** Our **Uncertainty Safety Supervisor** uses single-pass `q90 - q10` spread (`u_max`) to gate residual authority on out-of-distribution shocks while a **`B_inv` 2-step (`83.3 ms`) per-motor thrust-deficit isolator** pinpoints any degraded rotor (`M0..M3`), estimates multiplicative thrust efficiency `eta_hat`, decouples conflicting feedforward roll/pitch torque (`g_rot = 0.0`), and reallocates thrust asymmetrically through `NominalDSLPID`.
2. **On Real Physical UAV Flight Hardware (`Caltech Neural-Fly` & `CMU AirLab ALFA`, Hosted `TabPFN-4` API):**
   - **Track 1 (`Caltech Neural-Fly`):** Predicts 3D real-flight residual aerodynamic forces `f_a` (`N` and dimensionless `f_a / mg`) plus empirical 90% uncertainty intervals across unseen high wind (`8.5 m/s`), sinusoidal gusts (`8.5 ± 2.4 sin(t) m/s`), and **cross-airframe transfer (`Intel Aero 1.47 kg -> Custom Carbon 2.53 kg` @ `12.1 m/s`)**.
   - **Track 2 (`CMU AirLab ALFA`):** Performs causal 5 Hz mid-flight actuator/engine failure detection on a Carbon-Z fixed-wing UAV under strict flight-day disjoint splits, audited across both the **Full Labeled Set (`36` fault / `10` nominal)** and the pre-reaction **No-Emergency-Reaction Subset (`19` fault / `10` nominal)**.

---

### 1. Real-Time GPU Roofline: Why Target-ID Stacking Enables 24 Hz Flight

Running six separate regressions (`Native Multi-Target Loop`) on a Tesla T4 takes **`183.5–189.9 ms` (`~5.3 Hz`)**, missing real-time flight budgets by 4.5×. Packing all `6` residual channels into one table via Target-ID Stacking with `enable_torch_compile=True` holds median step latency flat at **`29.0–30.8 ms` (`p95 <= 38.2 ms`)** from `N = 180` up to `N = 12,000` context rows (`<= 1.14 GB` of `15 GB` VRAM), fitting cleanly inside a **`24 Hz` (`41.67 ms`)** closed-loop control tick while keeping `K=30` KV-cache refits asynchronous (`224–344 ms`).

| Configuration | `N = 180` Median / p95 | `N = 1,000` Median / p95 | `N = 6,000` Median / p95 | `N = 12,000` Median / p95 | Peak VRAM (`180 -> 12k`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stacked 1-Call (`compile=True`)** | **`29.22 / 30.31 ms`** | **`29.13 / 30.25 ms`** | **`29.77 / 36.83 ms`** | **`30.77 / 38.16 ms`** | **`349 -> 1,143 MB`** |
| Stacked 1-Call (`compile=False`) | `31.01 / 34.71 ms` | `41.53 / 55.01 ms` | `45.24 / 51.92 ms` | `32.99 / 37.35 ms` | `352 -> 1,520 MB` |
| Native Multi-Target Loop (6 calls) | — | `183.53 / 248.89 ms` | `189.91 / 204.57 ms` | — | `371 -> 452 MB` |

![Colab T4 Latency Roofline and Async KV-Cache Budget](assets/figures/fig1_t4_latency_roofline.png)

---

### 2. Closed-Loop 3D Flight Benchmarks (`MuJoCo-drones-gym` CF2X, 24 Hz, Table-4 Noise)

All simulations run under `Physics.MJC_GND_DRAG_DW` (`240 Hz` physics / `24 Hz` control) bypassing upstream `HoverAviary` `±5%` RPM clamps, using state-preserving `mj_setConst` payload changes and realistic sensor noise (`1 cm` pos, `5 cm/s` vel, `1 deg` RPY, `0.05 rad/s` gyro).

| Regime | Controller | Survival | RMSE Mean ± Std (m) | Post-Trigger RMSE (m) | Median Step / Hz |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`snowstorm`** (10 seeds) | `NominalDSLPID` | `90.0%` | `0.8951 ± 0.1160` | `0.8951` | `0.440 ms / 2270.7 Hz` |
| | `QFilterDOB` (`f_c=3Hz`) | `80.0%` | `0.6928 ± 0.1175` | `0.6928` | `0.445 ms / 2249.3 Hz` |
| | `EFRLS` (`lam=0.96`) | **`100.0%`** | **`0.6307 ± 0.1570`** | **`0.6307`** | `0.556 ms / 1798.2 Hz` |
| | `StaticMLP` / `StaticLGBM` | `70.0%` / `30.0%` | `0.7900` / `1.0477` | `0.7900` / `1.0477` | `1.022` / `6.613 ms` |
| | `AeroPFN-Meta` | `80.0%` | `0.8454 ± 0.1760` | `0.8454` | `31.088 ms / 32.2 Hz` |
| | **`AeroPFN-Online+Safety`** | **`100.0%`** | **`0.6432 ± 0.1370`** | **`0.6432`** | `30.931 ms / 32.3 Hz` |
| **`payload_40`** (10 seeds) | `NominalDSLPID` | `100.0%` | `0.8676 ± 0.0480` | `0.9953` | `0.441 ms / 2267.7 Hz` |
| (`+40%` mass @ 3.0s) | `QFilterDOB` | `90.0%` | `0.6819 ± 0.1194` | `0.6898` | `0.441 ms / 2267.1 Hz` |
| | **`EFRLS`** | **`100.0%`** | **`0.7374 ± 0.1306`** | **`0.7656`** | `0.587 ms / 1703.5 Hz` |
| | `StaticMLP` / `StaticLGBM` | `80.0%` / `100.0%` | `0.9773` / `0.8663` | `1.1366` / `0.9918` | `0.949` / `6.642 ms` |
| | `AeroPFN-Meta` / `Online+Safety` | `100.0%` / `100.0%` | `0.8347` / `0.8500` | `0.9544` / `0.9685` | `31.24` / `30.85 ms` |
| **`rotor_fault_m0`** (10 seeds) | All 6 Baselines (`PID..Meta`) | **`0.0%`** | `0.5812–0.7066` | `0.4550–0.7083` | `0.44–31.8 ms` |
| (`-30%` M0 @ 3.0s) | **`AeroPFN-Online+Safety`** | **`100.0%`** | **`0.5953 ± 0.1334`** | **`0.5835`** | `31.479 ms / 31.8 Hz` |
| **`compound_unseen`** (10 seeds) | All 7 Controllers (`HoverAviary`) | `0.0%` | `0.6307–0.8025` | `0.5978–0.9819` | `10/10` M2 isolated (`83.3 ms`) |
| **`FlyThrough` `snowstorm`** (5s) | `NominalDSLPID` / `LGBM` / `Meta` | `100.0%` | `1.0238 / 1.2228 / 1.0902` | Waypoints: `0.0/5` | `0.48–32.4 ms` |
| | `EFRLS` | `100.0%` | **`0.7545`** | Waypoints: `1.6/5` | `0.582 ms` |
| | **`AeroPFN-Online+Safety`** | **`100.0%`** | `0.7813` | **Waypoints: `1.8/5`** | `31.819 ms` |
| **`FlyThrough` `compound`** (5s) | `PID` / `EFRLS` / `LGBM` / `Meta` | `60%` / `80%` / `80%` / `80%` | `5.6858–8.2543` | Waypoints: `0.0–0.4/5` | `0.51–31.9 ms` |
| | **`AeroPFN-Online+Safety`** | **`100.0%`** | `6.7891` | Waypoints: `0.4/5` | `31.629 ms` |

- **Paired Bootstrap (`5,000` resamples):** `AeroPFN-Online+Safety` beats `NominalDSLPID` on `snowstorm` by **`-0.25195 m` (`95% CI [-0.3544, -0.1407]`, `p = 0.0`)**; ties `EF-RLS` in `snowstorm` (`+0.0125 m`, `p = 0.817`); trails continuous `EF-RLS` on steady `payload_40` (`+0.1126 m`, `p = 0.028`).

![Closed-Loop Survival, RMSE, and FlyThrough Waypoints](assets/figures/fig2_sim_survival_and_rmse.png)

---

### 3. Safety Supervisor, 4-Motor Isolation & Direct FPV Pixel Flight

- **Safety Ablation (`rotor_fault_m0`):** Removing the Safety Supervisor drops `AeroPFN-Online` from **`100.0%` -> `0.0%` survival** (`0.5953` vs `0.6053 m` pre-crash).
- **CF2X `B_inv` 4-Motor Fault Isolation (`16` Fault Episodes + `26` Clean Flights):** **`100.0%` (`16/16`) exact faulty-motor identification** (`M0..M3` `-30%`, `4/4` each) in **`83.33 ms`** median detection delay (`14/16 = 87.5%` survival), with **`0/26` (`0.0%`) false alarms** across nominal (`0/6`), snowstorm (`0/10`), and `+40%` payload (`0/10`).
- **Pixel-Table & Zero-PID Sanity (`TabPFN-3.5-Fast`):**
  - `FPV_Raw256_Static` (`16×16` pixels, no optical flow): **`0.0%` survival** (`13.0` mean steps) — proves temporal velocity cues are essential.
  - `FPV_PCA24_Flow` (`24` PCA features, `91.0%` variance): `20.0%` survival (`0.8541 m`, `33.9 Hz`).
  - **`FPV_Raw256_Flow` (`16×8` intensity + `4 ×` flow delta = `256` raw cols, zero convs):** **`100.0%` survival**, **`0.3639 m` RMSE** (`31.17 ms` / **`32.1 Hz`**).
  - **`AeroPFN-Direct` (zero-PID behavioral cloning on 12 state dims):** **`100.0%` survival**, **`0.5385 m` RMSE** (`30.46 ms` / **`32.8 Hz`**).

![Safety Ablation, 4-Motor Isolation Matrix, and 32 Hz FPV Pixels](assets/figures/fig3_safety_and_fpv_pixels.png)

---

### 4. Real Physical UAV Hardware Benchmarks (`Hosted TabPFN-4 API`)

#### Track 1 — Caltech Neural-Fly (Quadrotor Unseen Wind & Cross-Airframe Transfer)
Trained strictly on `<= 6.1 m/s` base flights (`210` rows) and audited with a strict `>= 2.0 s` / `>= 100`-sample temporal guard band on unseen experiment splits (`n = 1,911–1,914` per domain):

| Split / Transfer | Shot | `Ridge` RMSE / `R²` / `cov90` | `LightGBM` RMSE / `R²` / `cov90` | **`TabPFN-4` RMSE / `R²` / `cov90`** |
| :--- | :---: | :---: | :---: | :---: |
| **`70wind`** (`8.5 m/s`) | `0-shot` | `4.844 N / -2.42 / 44.8%` | `4.782 N / -2.34 / 40.1%` | **`4.699 N / -2.22 / 55.7%`** |
| | `20-shot` | `3.122 N / -0.42 / 75.4%` | `3.433 N / -0.72 / 68.8%` | **`2.358 N (0.095g) / +0.19 / 86.9%`** |
| | `50-shot` | `2.809 N / -0.15 / 80.2%` | `2.850 N / -0.19 / 72.3%` | **`2.497 N / +0.09 / 86.1%`** |
| **`70p20sint`** (`8.5±2.4sin`) | `20-shot` | `3.186 N / +0.23 / 77.3%` | `3.016 N / +0.31 / 77.3%` | **`2.571 N (0.104g) / +0.50 / 91.1%`** |
| | `50-shot` | `2.656 N / +0.47 / 87.2%` | `2.815 N / +0.40 / 79.7%` | **`2.513 N / +0.52 / 88.4%`** |
| **`100wind`** (`12.1 m/s`) | `20 / 50` | **`3.668 / 3.134 N`** (`81–88%`) | `4.957 / 5.798 N` (`61–62%`) | `4.721 / 6.694 N` (`80–82%`) |
| **`Intel -> Custom` `70wind`** | `0-shot` | `8.713 N / -10.08 / 37.8%` | `5.340 N / -3.16 / 44.2%` | **`4.711 N / -2.24 / 88.1%`** |
| **`Intel -> Custom` `100wind`** | `20-shot` | `3.366 N / +0.19 / 66.2%` | `5.162 N / -0.92 / 55.5%` | **`3.021 N (0.122g) / +0.34 / 84.8%`** |

![Caltech Neural-Fly Few-Shot and Cross-Airframe Transfer](assets/figures/fig4_neural_fly_sim2real.png)

#### Track 2 — CMU AirLab ALFA (Fixed-Wing Mid-Flight Actuator/Engine Failure, `22,840` 5 Hz Rows)
Strict flight-day split (`Jul–Sep 2018 -> Oct 5 & Oct 18, 2018`, `threshold = 0.5, persist = 3 ticks`), audited on both Full Set (`36` fault / `10` nominal) and **No-Emergency-Reaction (`19` fault / `10` nominal)**:

| Regime | Model | Step ROC / PR-AUC | Full Recall / Prec / ADD / MDD | No-EMR Recall / Prec / ADD / MDD | Nominal FAR |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`0-shot`** | `LightGBM` | `0.823 / 0.667` | `83.3% / 88.2% / 2.87s / 28.4s` | `73.7% / 77.8% / 5.44s / 28.4s` | `0.40` |
| | `RandomForest` | `0.846 / 0.678` | `69.4% / 89.3% / 2.61s / 50.4s` | `47.4% / 75.0% / 6.38s / 50.4s` | **`0.30`** |
| | **`TabPFN-4`** | **`0.895 / 0.766`** | **`94.4% (34/36) / 89.5% / 1.88s / 13.2s`** | **`89.5% (17/19) / 81.0% / 3.33s / 13.2s`** | `0.40` |
| **`20-shot`** | `LightGBM` | `0.821 / 0.671` | `83.3% / 90.9% / 2.89s / 30.2s` | `73.7% / 82.4% / 5.53s / 30.2s` | **`0.30`** |
| (`target-day`) | `RandomForest` | `0.848 / 0.684` | `75.0% / 90.0% / 3.40s / 50.4s` | `57.9% / 78.6% / 7.66s / 50.4s` | **`0.30`** |
| | **`TabPFN-4`** | **`0.896 / 0.772`** | **`94.4% / 89.5% / 1.88s / 13.2s`** | **`89.5% / 81.0% / 3.33s / 13.2s`** | `0.40` |

![CMU ALFA Causal Fault Detection Recall and Worst-Case MDD](assets/figures/fig5_alfa_fault_detection.png)

---

### 5. Two-Tier Architecture & Hosted `TabPFN-4` Token Audit

- **Token Spend:** `37` logged API calls (`12,000` estimated & `12,000` actual delta each) = **`444,000 / 500,000`** tokens (`start=27,433,025 -> end=27,877,025`; **`22,122,975` monthly credits remaining**), verified in [results/eval/token_ledger.jsonl](results/eval/token_ledger.jsonl). Closed-loop sim runs (`Tier 1`) consumed **0 API tokens**.

![AeroPFN Two-Tier System Blueprint](assets/figures/fig6_aeropfn_architecture.png)

---

### 6. Honest Limitations & Where Classical / Linear Baselines Win

1. **Steady Abrupt Mass Steps (`payload_40`):** `EF-RLS` (`0.7374 m`, `100%` survival) and `Q-Filter DOB` (`0.6819 m`, `90%` survival) outperform delayed `AeroPFN-Online+Safety` (`0.8500 m`, `p = 0.028`) on constant `+40%` payload steps because continuous recursive updates cancel step bias before the `8`-step (`333 ms`) standby swap finishes.
2. **Simultaneous Saturation Inside Strict Bounds (`HoverAviary compound_unseen`):** Under simultaneous Dryden wind (`[2.8, -1.2]` m/s) + `+25%` mass + `-25%` Motor 2 inside `HoverAviary`'s tight `MAX_TILT=0.40 rad / MAX_XY=1.5 m` envelope, all 7 controllers score `0.0%` survival (though `AeroPFN` still isolates Motor 2 cleanly on `10/10` runs at `83.3 ms` and reaches **`100.0%` survival** on `compound_unseen` in `FlyThroughAviary`).
3. **High-Wind Linear Extrapolation (`Neural-Fly 100wind`, `12.1 m/s`):** On in-domain `100wind` (`20/50-shot`), linear `Ridge` (`3.668 / 3.134 N`) out-extrapolates `TabPFN-4` (`4.721 / 6.694 N`) when aerodynamic drag grows monotonically beyond the `0..6.1 m/s` base envelope.
4. **Inference Cost & ALFA False-Alarm Tradeoff:** `TabPFN-3.5-Fast` requires `~31 ms` on a Tesla T4 GPU vs. `< 0.6 ms` CPU for PID/RLS; on ALFA at fixed `threshold=0.5`, `TabPFN-4` achieves the highest recall (`94.4%` / `89.5%` No-EMR) and lowest worst-case delay (`13.2 s` vs `30.2–50.4 s`) at `0.40` nominal FAR (`0.30` for RandomForest, strict sequence precision `54.8%` vs `64.3%`).

---

### 7. Quickstart & One-Command Reproduction (Zero API Keys / Zero GPU Required)

```bash
git clone https://github.com/VELVRINN/aeropfn-tabpfn4.git
cd aeropfn-tabpfn4

# 1. Verify all cached simulation, real-UAV, safety, figure, and Streamlit AppTest checks (0 API tokens)
OMP_NUM_THREADS=1 make verify

# 2. Launch Pine's Flight Deck interactive dashboard (plays all 4 MuJoCo MP4 clips locally / Streamlit Cloud)
OMP_NUM_THREADS=1 make dashboard

# 3. Regenerate all 6 publication figures from cached JSONs
OMP_NUM_THREADS=1 make figures

# 4. Audit zero secrets & zero redistributed Neural-Fly CSVs
make audit-secrets
```

For full Colab T4 simulation reproduction (`colab/phase1_sim_bench.py`) or live hosted `TabPFN-4` evaluation (`src/run_real_uav_bench.py`, dynamically fetching restricted raw CSVs via `src/fetch_real_uav_data.py`), set `TABPFN_TOKEN` in a gitignored `.env`.

### 8. Dataset Licenses & Attribution

| Component / Dataset | Source & License | Repo Handling |
| :--- | :--- | :--- |
| **Caltech Neural-Fly** | [`aerorobotics/neural-fly`](https://github.com/aerorobotics/neural-fly) (`0ed5024`) · **Personal & educational use only** | Strictly **never committed or redistributed**; fetched dynamically into gitignored `data/raw/` via [`src/fetch_real_uav_data.py`](src/fetch_real_uav_data.py) |
| **CMU AirLab ALFA** | [Figshare](https://ndownloader.figshare.com/files/24095870) · **CC0 Public Domain** | Fetched dynamically into gitignored `data/raw/`; manifest & aggregate metrics only in `results/` |
| **`MuJoCo-drones-gym` & CF2X** | [`tau-intelligence/MuJoCo-drones-gym`](https://github.com/tau-intelligence/MuJoCo-drones-gym) & Bitcraze Crazyflie 2.X | Open simulation dependency; verified `1280×480` renders bundled in `assets/clips/` |
| **Prior Labs `TabPFN`** | `tabpfn>=10.5.0` (`V3_5_FAST`) & `tabpfn-client>=0.11.6` (`TabPFN-4`) | *Built with PriorLabs-TabPFN*; hosted token audit locked in [`results/eval/token_ledger.jsonl`](results/eval/token_ledger.jsonl) |
