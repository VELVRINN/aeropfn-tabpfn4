# Door 17 Walkthrough Video Script — AeroPFN (`Qwen3-TTS Ryan` Documentary Cut)

- **Target Pacing:** Natural Documentary (`1.035x` Ryan, ~119 WPM) | **Spoken Words:** 379 | **Cadence Pauses + 1.35s Resolution Tail:** 7.21s | **Mastered Runtime:** ~198-200s (~3:19)
- **Live Video:** https://youtu.be/Os0ltFS-pHw | **Repository:** https://github.com/VELVRINN/aeropfn-tabpfn4
- **Voice Direction (`instruct`):** `Calm, warm, confident male tech explainer speaking at a steady unhurried pace with natural pauses, clear articulation, and friendly energy.`
- **Editorial Style:** Full-bleed `1820×682` MuJoCo flight clips with `0.6 s` rotor-fault pulse + split callouts, supersampled zero-jitter progressive figure spotlights, framed engineering browser demos, minimalist `3 px` bottom progress hairline + fade-in/out lower-thirds, evolving warm `Cmaj9→Am9→Fmaj9→G6sus4` underscore, and subtle transition/telemetry foley.

---

## Beat 1: Giving Tabby Wings

### `b1_c1` — `sim_clip:assets/clips/clip_rotor_fault_pid_vs_aeropfn.mp4`
- **Spoken:** Pine's scout drones crash the moment snowstorms or rotor failures strike mid-flight. Watch left versus right: nominal P-I-D flips violently when Motor Zero loses thirty percent thrust. `[PAUSE 0.26s]`
- **Caption:** `Left: Nominal DSL PID flips past 0.40 rad when Motor 0 loses 30% thrust at t = 3.0 s.`
- **Lower-Third (3.8s fade):** `AEROPFN · ADVENT OF TABPFN-4 DOOR 17` — *MuJoCo Crazyflie 2.X · 24 Hz Closed-Loop Control · Table-4 Sensor Noise*

### `b1_c2` — `sim_clip:assets/clips/clip_rotor_fault_pid_vs_aeropfn.mp4`
- **Spoken:** On the right, Aero P-F-N isolates the exact failing rotor in eighty-three milliseconds, reallocates thrust, and holds level hover with zero gradient updates. `[BEAT 0.62s]`
- **Caption:** `Right: AeroPFN isolates Motor 0 in 83.3 ms and holds upright hover (100% vs. 0% survival).`

## Beat 2: Target-ID Stacking @ 24 Hz

### `b2_c1` — `figure:assets/figures/fig6_aeropfn_architecture.png`
- **Spoken:** Aero P-F-N splits into two tiers: local Tab P-F-N three point five fast runs compiled inside a twenty-four Hertz loop, while hosted Tab P-F-N four handles asynchronous real-flight transfer. `[PAUSE 0.26s]`
- **Caption:** `Tier 1: Local T4 TabPFN-3.5-Fast (int8 KV-cache, compile=True) @ 24 Hz · Tier 2: Hosted TabPFN-4 API.`
- **Lower-Third (3.8s fade):** `TWO-TIER AEROPFN ARCHITECTURE` — *Zero-Token Local 24 Hz Loop + Metered Hosted TabPFN-4 Hardware Transfer*
- **Editorial Motion:** 2x supersampled drift + `tier_split` progressive spotlight

### `b2_c2` — `figure:assets/figures/fig1_t4_latency_roofline.png`
- **Spoken:** Calling six axes in a loop takes one hundred ninety milliseconds. Stacking them into one table cuts latency six point three X to twenty-nine milliseconds — plus direct behavior cloning hovers at thirty-two point eight Hertz. `[BEAT 0.62s]`
- **Caption:** `Target-ID Stacking cuts latency 6.3x (189.9 ms -> 29.0-30.8 ms, p95 <= 38.2 ms) · Direct BC: 100% @ 32.8 Hz.`
- **Editorial Motion:** 2x supersampled drift + `lr_split` progressive spotlight

## Beat 3: Closed-Loop MuJoCo Suite

### `b3_c1` — `sim_clip:assets/clips/clip_snowstorm_pid_vs_aeropfn.mp4`
- **Spoken:** Across seven controllers, four regimes, and ten noisy seeds in MuJoCo, Aero P-F-N survives one hundred percent of snowstorms and cuts hover error zero point two five meters over P-I-D. `[PAUSE 0.26s]`
- **Caption:** `Snowstorm Hover (Table-4 noise): 100% survival, 0.643 m RMSE (-0.252 m vs. PID, p = 0.000).`
- **Lower-Third (3.8s fade):** `CLOSED-LOOP MUJOCO BENCHMARK` — *7 Controllers × 4 Regimes × 10 Noisy Seeds · 240 Hz mjc_gnd_drag_dw Physics*

### `b3_c2` — `sim_clip:assets/clips/clip_flythrough_aeropfn_track_fpv.mp4`
- **Spoken:** In FlyThrough obstacle navigation, Aero P-F-N captures the most snowstorm gates and stands as the sole one hundred percent survivor under compound faults. `[PAUSE 0.26s]`
- **Caption:** `FlyThrough (15 s): 1.8/5 snowstorm gates (PID 0.0/5) and sole 100% survivor under compound faults.`

### `b3_c3` — `figure:assets/figures/fig2_sim_survival_and_rmse.png`
- **Spoken:** Look at the Motor Zero rotor fault bar: one hundred percent survival versus zero percent across all six baselines. `[BEAT 0.62s]`
- **Caption:** `Rotor M0 (-30%): AeroPFN-Online+Safety hits 100% survival vs. 0% across all six baselines.`
- **Editorial Motion:** 2x supersampled drift + `left_focus` progressive spotlight

## Beat 4: Safety & 32 Hz FPV

### `b4_c1` — `figure:assets/figures/fig3_safety_and_fpv_pixels.png`
- **Spoken:** One forward pass returns both the mean and ninety-minus-ten uncertainty bounds. Our B-inverse supervisor isolates all four rotors sixteen for sixteen in eighty-three milliseconds with zero false alarms. `[PAUSE 0.26s]`
- **Caption:** `Single-pass [q10, q90] + B_inv isolates 16/16 motors in 83.3 ms with 0/26 clean false alarms (0% -> 100%).`
- **Lower-Third (3.8s fade):** `CONFORMAL SAFETY & B_INV ISOLATION` — *16/16 Exact Motor ID in 83.3 ms · 0/26 Clean False Alarms · Zero Gradient Steps*
- **Editorial Motion:** 2x supersampled drift + `lr_split` progressive spotlight

### `b4_c2` — `sim_clip:assets/clips/clip_fpv_pixel_flight.mp4`
- **Spoken:** Even better: stacking sixteen-by-eight grayscale frames plus optical flow into a two-hundred-fifty-six column table stabilizes flight one hundred percent at thirty-two point one Hertz from raw pixels alone. `[BEAT 0.62s]`
- **Caption:** `FPV_Raw256_Flow: 100% survival (96/96 steps, 0.364 m RMSE @ 32.1 Hz) vs. 0% for static pixels.`

## Beat 5: Real Physical UAVs

### `b5_c1` — `figure:assets/figures/fig4_neural_fly_sim2real.png`
- **Spoken:** Moving to real hardware via hosted Tab P-F-N four: on Caltech Neural-Fly, twenty shots halve unseen wind and gust error with ninety-one percent coverage, and win Intel-to-Custom cross-airframe transfer. `[PAUSE 0.28s]`
- **Caption:** `Caltech Neural-Fly: 70wind 4.70->2.36 N, 70p20sint 5.70->2.57 N (91.1% cov90), Intel->Custom 3.02 N.`
- **Lower-Third (3.8s fade):** `CALTECH NEURAL-FLY HARDWARE` — *2.53 kg Custom PX4 Quadrotor · 12.1 m/s Wind Tunnel · Hosted TabPFN-4 API*
- **Editorial Motion:** 2x supersampled drift + `three_panel` progressive spotlight

### `b5_c2` — `app_clip:tab3_alfa`
- **Spoken:** On C-M-U ALFA fixed-wing flights, Tab P-F-N four reaches ninety-four point four percent recall overall and eighty-nine point five percent pre-reaction, cutting worst-case delay nearly four-X. `[BEAT 0.62s]`
- **Caption:** `CMU AirLab ALFA: 94.4% Full / 89.5% No-EMR recall · 3.33 s ADD · 13.2 s MDD (vs. 30.2-50.4 s).`
- **Lower-Third (3.8s fade):** `CMU AIRLAB ALFA HARDWARE` — *Carbon-Z T-28 Fixed-Wing · Flight-Day Disjoint Mid-Flight Actuator Failures*

## Beat 6: Honest Engineering Tradeoffs

### `b6_c1` — `app_clip:tab2_lab`
- **Spoken:** Staying honest about limits: continuous E-F-R-L-S beats delayed refits on steady forty-percent payload jumps, and HoverAviary's tight tilt cap breaks every controller under simultaneous storm and rotor loss. `[PAUSE 0.26s]`
- **Caption:** `payload_40: EF-RLS 0.737 m vs. AeroPFN 0.850 m (p = 0.028) · Hover compound: 0% all 7 (10/10 M2 isolated).`
- **Lower-Third (3.8s fade):** `HONEST ENGINEERING TRADEOFFS` — *Where Continuous Recursive RLS & Strict Control-Rate Budgets Still Win*

### `b6_c2` — `app_clip:tab4_ledger`
- **Spoken:** On twelve-meter-per-second constant wind, linear Ridge extrapolates better, and thirty-one millisecond G-P-U steps trade compute for zero-gradient adaptability over sub-millisecond P-I-D. `[BEAT 0.62s]`
- **Caption:** `Neural-Fly 100wind: Ridge 3.67/3.13 N > TabPFN-4 4.72/6.69 N · T4 31 ms vs. 0.5 ms CPU PID.`

## Beat 7: One-Command Repro

### `b7_c1` — `html_card:outro_card`
- **Spoken:** Launch Pine's Flight Deck offline with make dashboard, verify all thirteen tests with zero keys via make verify, and fetch Neural-Fly cleanly at runtime within our four hundred forty-four thousand audited credits. `[OUTRO TAIL 1.35s]`
- **Caption:** `Zero-Key Replay: make dashboard · make verify (13 passed, 0 warnings) · 444,000 / 500,000 TabPFN-4 tokens.`
