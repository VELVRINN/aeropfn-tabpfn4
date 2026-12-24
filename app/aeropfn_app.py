"""Pine's Flight Deck — Interactive Zero-Key AeroPFN Dashboard (Door 17).

Runs 100% locally / on Streamlit Community Cloud using ONLY cached artifacts under
results/ and assets/ (never touches raw CSV datasets or external API SDKs).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
ASSETS_DIR = ROOT / "assets"

BG_FIG = "#0B1220"
BG_AX = "#111C33"
SPINE_COL = "#334155"
TEXT_PRI = "#F8FAFC"
TEXT_SEC = "#CBD5E1"
EMERALD = "#10B981"
CYAN = "#38BDF8"
AMBER = "#F59E0B"
VIOLET = "#A78BFA"
CORAL = "#F43F5E"


def _style_fig(fig: plt.Figure, ax: plt.Axes) -> None:
    fig.patch.set_facecolor(BG_FIG)
    ax.set_facecolor(BG_AX)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COL)
    ax.spines["bottom"].set_color(SPINE_COL)
    ax.tick_params(colors=TEXT_SEC)
    ax.xaxis.label.set_color(TEXT_PRI)
    ax.yaxis.label.set_color(TEXT_PRI)
    ax.title.set_color(TEXT_PRI)
    ax.grid(True, color="#1E293B", linestyle="--", linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)


@st.cache_data
def load_all_artifacts() -> dict[str, Any]:
    with open(RESULTS_DIR / "phase0_t4_probe.json") as f:
        p0 = json.load(f)
    with open(RESULTS_DIR / "eval" / "phase1_sim_bench.json") as f:
        sim = json.load(f)
    with open(RESULTS_DIR / "eval" / "phase1_real_uav.json") as f:
        real = json.load(f)
    with open(RESULTS_DIR / "data_manifest" / "real_uav_manifest.json") as f:
        man = json.load(f)
    with open(RESULTS_DIR / "eval" / "token_ledger.jsonl") as f:
        ledger = [json.loads(line) for line in f if line.strip()]
    return {"p0": p0, "sim": sim, "real": real, "man": man, "ledger": ledger}


def render_tab1_hero(art: dict[str, Any]) -> None:
    sim = art["sim"]
    b2 = sim["block2_hover_suite"]
    b3 = sim["block3_flythrough"]
    b4 = sim["block4_safety_ablation"]
    b5 = sim["block5_fpv_pixels"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Rotor M0 Fault (-30%)",
        f"{b2['rotor_fault_m0']['AeroPFN-Online+Safety']['survival_pct']:.0f}% vs 0%",
        f"{b4['motor_isolation']['motor_isolation_accuracy_pct']:.0f}% (16/16) @ {b4['motor_isolation']['detection_delay_median_ms']:.1f} ms",
    )
    k2.metric(
        "Snowstorm Hover RMSE",
        f"{b2['snowstorm']['AeroPFN-Online+Safety']['rmse_mean_m']:.3f} m",
        f"{b2['snowstorm']['stats_online_vs_pid']['mean_diff_a_minus_b']:.3f} m vs PID (p=0.000)",
    )
    k3.metric(
        "FlyThrough Snowstorm",
        f"{b3['snowstorm']['AeroPFN-Online+Safety']['waypoints_mean']:.1f} / 5 gates",
        "Compound FlyThrough: 100% survival",
    )
    k4.metric(
        "Onboard FPV Pixel Control",
        f"{b5['FPV_Raw256_Flow']['survival_pct']:.0f}% @ {b5['FPV_Raw256_Flow']['achieved_hz']:.1f} Hz",
        f"{b5['FPV_Raw256_Flow']['rmse_mean_m']:.3f} m vs 0% static pixels",
    )

    st.divider()
    scenarios = {
        "1. Mid-Flight Rotor M0 Fault (-30% @ 3.0s): PID vs. AeroPFN + B_inv": (
            ASSETS_DIR / "clips" / "clip_rotor_fault_pid_vs_aeropfn.mp4",
            ASSETS_DIR / "keyframes" / "keyframe_rotor_fault.png",
            "Left: Nominal DSL PID flips past 0.40 rad and crashes (0% survival). Right: AeroPFN-Online isolates Motor 0 in 2 ticks (83.3 ms), computes B_inv eta_hat reallocation, decouples g_rot=0, and holds steady hover (100% survival across 10 seeds).",
        ),
        "2. Snowstorm Hover (Combined Wind + Gust + Dryden): PID vs. AeroPFN": (
            ASSETS_DIR / "clips" / "clip_snowstorm_pid_vs_aeropfn.mp4",
            ASSETS_DIR / "keyframes" / "keyframe_snowstorm.png",
            "Severe combined wind (3.4, -1.5 m/s + gusts + Dryden turbulence) under Table-4 sensor noise: AeroPFN-Online+Safety reaches 100.0% survival and cuts hover RMSE by -0.252 m vs Nominal PID (p=0.000).",
        ),
        "3. FlyThrough Compound Navigation (Chase + Onboard FPV)": (
            ASSETS_DIR / "clips" / "clip_flythrough_aeropfn_track_fpv.mp4",
            ASSETS_DIR / "keyframes" / "keyframe_flythrough.png",
            "15s waypoint navigation with chase camera (left) and onboard FPV perspective (right): AeroPFN-Online+Safety is the only controller with 100% survival in both FlyThrough regimes (1.8/5 snowstorm gates, 100% compound survival).",
        ),
        "4. Onboard FPV 16x16 Pixel Table (Direct 4-Motor Control)": (
            ASSETS_DIR / "clips" / "clip_fpv_pixel_flight.mp4",
            ASSETS_DIR / "keyframes" / "keyframe_fpv_pixel.png",
            "Feeding 16x8 grayscale + 16x8 temporal optical-flow differences as a 256-column table into stacked TabPFN-3.5-Fast yields 100.0% survival (0.364 m RMSE @ 32.1 Hz) vs 0.0% for static 256 pixels.",
        ),
    }
    choice = st.selectbox("Select Verified MuJoCo Flight Recording (Zero-Key Playback)", list(scenarios.keys()), key="hero_clip_select")
    clip_p, kf_p, desc = scenarios[choice]

    col_v, col_k = st.columns([1.25, 1.0])
    with col_v:
        if clip_p.exists():
            st.video(str(clip_p))
        st.caption(desc)
    with col_k:
        st.markdown("**Inspect Keyframe Snapshot**")
        if kf_p.exists():
            st.image(str(kf_p), width="stretch")


def render_tab2_sim_lab(art: dict[str, Any]) -> None:
    sim = art["sim"]
    p0 = art["p0"]
    b2 = sim["block2_hover_suite"]
    b3 = sim["block3_flythrough"]
    b4 = sim["block4_safety_ablation"]
    b5 = sim["block5_fpv_pixels"]

    regimes = {
        "Hover: snowstorm (10 seeds)": ("b2", "snowstorm"),
        "Hover: payload_40 (+40% mass @ 3s, 10 seeds)": ("b2", "payload_40"),
        "Hover: rotor_fault_m0 (-30% M0 @ 3s, 10 seeds)": ("b2", "rotor_fault_m0"),
        "Hover: compound_unseen (Dryden +25%m +M2 -25%, 10 seeds)": ("b2", "compound_unseen"),
        "FlyThrough 15s: snowstorm (5 seeds)": ("b3", "snowstorm"),
        "FlyThrough 15s: compound_unseen (5 seeds)": ("b3", "compound_unseen"),
    }
    sel_reg = st.selectbox("Inspect Benchmark Regime", list(regimes.keys()), key="sim_regime_select")
    src_kind, reg_key = regimes[sel_reg]

    rows = []
    if src_kind == "b2":
        tbl = b2[reg_key]
        for cname, vals in tbl.items():
            if cname.startswith("stats_"):
                continue
            rows.append(
                {
                    "Controller": cname,
                    "Survival (%)": vals["survival_pct"],
                    "RMSE Mean (m)": vals["rmse_mean_m"],
                    "RMSE Std (m)": vals["rmse_std_m"],
                    "Post-Trigger RMSE (m)": vals["post_rmse_mean_m"],
                    "Median Step (ms)": vals["step_median_ms"],
                    "Achieved Hz": vals["achieved_hz"],
                    "Async Refit (ms)": vals["refit_median_ms"],
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        c_s1, c_s2 = st.columns(2)
        spid = tbl["stats_online_vs_pid"]
        sefr = tbl["stats_online_vs_efrls"]
        c_s1.info(
            f"**Online+Safety vs NominalDSLPID (5,000-boot RMSE):** {spid['mean_diff_a_minus_b']:+.4f} m "
            f"(95% CI [{spid['ci95_low']:+.4f}, {spid['ci95_high']:+.4f}], p={spid['p_value']:.4f})"
        )
        c_s2.info(
            f"**Online+Safety vs EF-RLS (5,000-boot RMSE):** {sefr['mean_diff_a_minus_b']:+.4f} m "
            f"(95% CI [{sefr['ci95_low']:+.4f}, {sefr['ci95_high']:+.4f}], p={sefr['p_value']:.4f})"
        )
    else:
        tbl = b3[reg_key]
        for cname, vals in tbl.items():
            rows.append(
                {
                    "Controller": cname,
                    "Survival (%)": vals["survival_pct"],
                    "Waypoints (/5)": vals["waypoints_mean"],
                    "RMSE Mean (m)": vals["rmse_mean_m"],
                    "Median Step (ms)": vals["step_median_ms"],
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("B_inv 4-Motor Isolation & Safety Ablation")
        mi = b4["motor_isolation"]
        st.write(
            f"- **Safety Ablation (`rotor_fault_m0`):** No Safety `{b4['no_safety_rotor_m0']['survival_pct']:.1f}%` -> "
            f"**`B_inv + Safety {b4['with_safety_rotor_m0']['survival_pct']:.1f}%`**\n"
            f"- **Isolation Accuracy (`M0..M3` `-30%`, 16 eps):** **{mi['motor_isolation_accuracy_pct']:.1f}% (`16/16`)**, "
            f"median delay **`{mi['detection_delay_median_ms']:.2f} ms`**, survival `14/16`\n"
            f"- **Zero False Alarms (`0/26`):** Nominal `{mi['nominal_false_alarms']}`, "
            f"Snowstorm `{mi['snowstorm_false_alarms']}`, Payload `{mi['payload_false_alarms']}`"
        )
    with c_right:
        st.subheader("AeroPFN-Direct & Onboard FPV Pixel Control")
        b1 = sim["block1_direct_sanity"]
        fpv_rows = [
            {
                "Policy": "AeroPFN-Direct (Zero PID, 12 state cols)",
                "Survival (%)": b1["survival_pct"],
                "RMSE (m)": b1["rmse_mean_m"],
                "Step (ms)": b1["step_median_ms"],
                "Hz": b1["achieved_hz"],
            }
        ]
        for k, v in b5.items():
            fpv_rows.append(
                {
                    "Policy": k,
                    "Survival (%)": v["survival_pct"],
                    "RMSE (m)": v["rmse_mean_m"],
                    "Step (ms)": v["step_median_ms"],
                    "Hz": v["achieved_hz"],
                }
            )
        st.dataframe(pd.DataFrame(fpv_rows), width="stretch", hide_index=True)

    st.divider()
    st.subheader("Interactive Colab T4 Latency Roofline Explorer")
    hz_target = st.slider("Target Control Frequency (Hz)", min_value=15, max_value=50, value=24, step=1, key="hz_budget_slider")
    budget_ms = 1000.0 / hz_target
    st.caption(f"At **{hz_target} Hz**, step time budget is **{budget_ms:.2f} ms** (`p95 <= budget` required for real-time closed-loop execution).")

    roof = p0["tabpfn_roofline"]
    st_t = roof["stacked_compile_true"]
    st_f = roof["stacked_compile_false"]
    nat = roof["native_multitarget"]
    xs = np.arange(len(st_t))

    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    _style_fig(fig, ax)
    ax.plot(xs, [r["step_median_ms"] for r in st_t], marker="o", lw=2.3, color=EMERALD, label="Stacked 1-Call (compile=True) Median")
    ax.plot(xs, [r["step_p95_ms"] for r in st_t], marker=".", lw=1.4, ls="--", color=EMERALD, alpha=0.8, label="Stacked (compile=True) p95")
    ax.plot(xs, [r["step_median_ms"] for r in st_f], marker="s", lw=1.9, ls="--", color=CYAN, label="Stacked (compile=False) Median")
    ax.plot([2, 3], [r["step_median_ms"] for r in nat], marker="^", lw=2.3, color=CORAL, label="Native Multi-Target (6 calls)")
    ax.axhline(budget_ms, color=AMBER, lw=2.0, ls="--", label=f"Target {hz_target} Hz Budget ({budget_ms:.2f} ms)")
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r['n_rows']:,}" for r in st_t])
    ax.set_xlabel("Stacked Context Rows (N = timesteps x 6 channels)")
    ax.set_ylabel("Step Latency (ms, log)")
    ax.set_title("Colab Tesla T4 Real-Time Step Latency vs. Control Budget")
    ax.legend(loc="center left", ncol=2, fontsize=8.0, facecolor="#0F172A", edgecolor=SPINE_COL, labelcolor=TEXT_PRI)
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def render_tab3_real_uav(art: dict[str, Any]) -> None:
    real = art["real"]
    track = st.radio(
        "Select Physical Hardware Benchmark",
        ["Track 1: Caltech Neural-Fly (Quadrotor Wind Adaptation)", "Track 2: CMU AirLab ALFA (Fixed-Wing Fault Triage)"],
        horizontal=True,
        key="real_track_select",
    )

    if track.startswith("Track 1"):
        nf = real["track1_neural_fly"]
        c1, c2 = st.columns(2)
        reg = c1.selectbox("Unseen Wind Regime", ["70wind", "70p20sint", "100wind"], key="nf_regime_select")
        shot = c2.selectbox("Target-Flight Adaptation Budget", ["shot_0", "shot_20", "shot_50"], key="nf_shot_select")

        sub = nf["regimes"][reg][shot]
        nf_rows = []
        for mname in ("Ridge", "LightGBM", "TabPFN4"):
            d = sub[mname]
            nf_rows.append(
                {
                    "Model": mname,
                    "Vector RMSE (N)": d["vec_rmse_N"],
                    "Vector RMSE (g)": d["vec_rmse_g"],
                    "Vector MAE (N)": d["vec_mae_N"],
                    "Weighted R2": d["r2_weighted"],
                    "90% Coverage": f"{100.0 * d['cov90_mean']:.1f}%",
                    "90% Width (N)": d["width90_mean_N"],
                }
            )
        st.dataframe(pd.DataFrame(nf_rows), width="stretch", hide_index=True)

        col_plot, col_i2c = st.columns([1.05, 1.0])
        with col_plot:
            shots_x = [0, 20, 50]
            fig, ax = plt.subplots(figsize=(6.4, 3.6))
            _style_fig(fig, ax)
            for mname, col, mk in [("Ridge", AMBER, "s"), ("LightGBM", CORAL, "^"), ("TabPFN4", EMERALD, "o")]:
                ys = [nf["regimes"][reg][f"shot_{s}"][mname]["vec_rmse_N"] for s in shots_x]
                ax.plot(np.arange(len(shots_x)), ys, marker=mk, lw=2.3, color=col, label=mname)
            ax.set_xticks(np.arange(3))
            ax.set_xticklabels(["0-shot", "20-shot", "50-shot"])
            ax.set_ylabel("3D Force Vector RMSE (N)")
            ax.set_title(f"Neural-Fly Few-Shot Curve ({reg})")
            ax.legend(facecolor="#0F172A", edgecolor=SPINE_COL, labelcolor=TEXT_PRI)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        with col_i2c:
            st.markdown("**Cross-Airframe `Intel (1.47 kg) -> Custom (2.53 kg)` Transfer (`f_a / mg`)**")
            i2c_rows = []
            for k, lbl in [
                ("shot_0_70wind", "0-shot 70wind"),
                ("shot_0_70p20sint", "0-shot 70p20sint"),
                ("shot_0_100wind", "0-shot 100wind"),
                ("shot_20_100wind", "20-shot 100wind"),
            ]:
                for mname in ("Ridge", "LightGBM", "TabPFN4"):
                    d = nf["intel_to_custom_transfer"][k][mname]
                    i2c_rows.append(
                        {
                            "Transfer Split": lbl,
                            "Model": mname,
                            "RMSE (N)": d["vec_rmse_N"],
                            "R2": d["r2_weighted"],
                            "Cov90 (%)": round(100.0 * d["cov90_mean"], 1),
                        }
                    )
            st.dataframe(pd.DataFrame(i2c_rows), width="stretch", hide_index=True, height=280)
    else:
        alfa = real["track2_cmu_alfa"]
        c1, c2 = st.columns(2)
        shot_key = c1.selectbox("Adaptation Mode", ["models_0shot", "models_20shot_target_day"], key="alfa_shot_select")
        sub_key = c2.selectbox(
            "Evaluation Flight Protocol",
            ["full_set", "no_emr_subset"],
            format_func=lambda k: "Full Labeled Set (36 fault / 10 nominal)" if k == "full_set" else "No-Emergency-Reaction Subset (19 fault / 10 nominal)",
            key="alfa_subset_select",
        )
        src = alfa[shot_key]
        rows = []
        for mname in ("LightGBM", "RandomForest", "TabPFN4"):
            d = src[mname]
            s = d[sub_key]
            rows.append(
                {
                    "Model": mname,
                    "Step ROC-AUC": d["step_roc_auc"],
                    "Step PR-AUC": d["step_pr_auc"],
                    "Seq Recall (%)": round(100.0 * s["seq_recall"], 1),
                    "Seq Precision (%)": round(100.0 * s["seq_precision"], 1),
                    "Strict Prec (%)": round(100.0 * s["seq_precision_strict"], 1),
                    "Nominal FAR (%)": round(100.0 * s["nominal_false_alarm_rate"], 1),
                    "ADD (s)": s["add_s"],
                    "Worst-Case MDD (s)": s["mdd_s"],
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6))
        _style_fig(fig, ax1)
        _style_fig(fig, ax2)
        models = ["LightGBM", "RandomForest", "TabPFN4"]
        cols = [CORAL, VIOLET, EMERALD]
        recs = [100.0 * src[m][sub_key]["seq_recall"] for m in models]
        b1 = ax1.bar(models, recs, color=cols, width=0.55)
        for b, v in zip(b1, recs):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", color=TEXT_PRI, fontweight="bold")
        ax1.set_ylim(0, 112)
        ax1.set_ylabel("Flight Sequence Recall (%)")
        ax1.set_title(f"ALFA Sequence Recall ({sub_key})")

        x_d = np.arange(3)
        adds = [src[m][sub_key]["add_s"] for m in models]
        mdds = [src[m][sub_key]["mdd_s"] for m in models]
        ax2.bar(x_d - 0.18, adds, width=0.35, color=CYAN, label="ADD (s)")
        ax2.bar(x_d + 0.18, mdds, width=0.35, color=AMBER, label="Max MDD (s)")
        for i in range(3):
            ax2.text(i - 0.18, adds[i] + 0.8, f"{adds[i]:.2f}s", ha="center", fontsize=8.5, color=CYAN)
            ax2.text(i + 0.18, mdds[i] + 0.8, f"{mdds[i]:.1f}s", ha="center", fontsize=8.5, color=AMBER, fontweight="bold")
        ax2.set_xticks(x_d)
        ax2.set_xticklabels(models)
        ax2.set_ylim(0, 58)
        ax2.set_ylabel("Delay (seconds)")
        ax2.set_title("Detection Latency (Lower = Safer)")
        ax2.legend(facecolor="#0F172A", edgecolor=SPINE_COL, labelcolor=TEXT_PRI)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)


def render_tab4_ledger_and_limits(art: dict[str, Any]) -> None:
    tb = art["real"]["token_budget"]
    man = art["man"]
    p0 = art["p0"]["mujoco_drones"]["physics_assertions"]

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Verification & License Hygiene Audits")
        st.write(
            f"- **MuJoCo Physics:** CF2X hover balance err `{p0['hover_thrust_balance_abs_err']:.2e}` | "
            f"`mj_setConst` `+40%` mass qpos diff `{p0['payload_mass_plus40_qpos_max_diff']}`\n"
            f"- **Caltech Neural-Fly (`0ed5024`):** `41` flights / `186,357` rows; verified `[qx,qy,qz,qw]` err "
            f"`{man['neural_fly']['quaternion_verification']['max_xyzw_vs_R_abs_err']:.2e}` vs `[wxyz] {man['neural_fly']['quaternion_verification']['min_wxyz_vs_R_abs_err']:.2f}`; "
            f"`>= {man['neural_fly']['splits']['min_guard_band_time_s']}s` / `>= {man['neural_fly']['splits']['min_guard_band_samples']}` guard band; **Personal/Educational license — runtime fetch only (`src/fetch_real_uav_data.py`), never tracked or redistributed**\n"
            f"- **CMU ALFA (CC0):** `{man['cmu_alfa']['n_sequences_labeled']}` labeled + `{man['cmu_alfa']['n_sequences_no_emr_labeled']}` No-EMR flights on causal 5 Hz backward grid, `{man['cmu_alfa']['total_nan_cells']}` NaNs"
        )
    with c2:
        st.subheader("Honest Limitations & Where Baselines Win")
        st.warning(
            "1. **Steady +40% Payload (`payload_40`):** `EF-RLS` (`0.7374 m`, `100%` surv) and `Q-Filter DOB` (`0.6819 m`, `90%` surv) beat delayed `AeroPFN-Online` (`0.8500 m`, `p=0.028`) because continuous recursive updates respond before the 8-step async refit swap.\n"
            "2. **Extreme Compound Saturation (`HoverAviary compound_unseen`):** `0.0%` survival across all 7 controllers inside the strict `0.40 rad` tilt / `1.5 m` box, even though `AeroPFN-Online+Safety` still isolates Motor 2 on `10/10` episodes (`83.3 ms`) and survives `100%` in `FlyThroughAviary`.\n"
            "3. **Constant High-Wind Drag (`Neural-Fly 100wind` 12.1 m/s):** In-domain linear `Ridge` (`3.668 / 3.134 N`) out-extrapolates `TabPFN-4` (`4.721 / 6.694 N`) when extrapolating above the training wind speed envelope.\n"
            "4. **Compute & ALFA Precision Tradeoff:** TabPFN-3.5-Fast requires `~31 ms` on a T4 GPU vs `<0.6 ms` CPU for PID/RLS; on ALFA at `threshold=0.5`, `TabPFN-4` achieves highest recall (`94.4% / 89.5%`) and shortest worst-case delay (`13.2s`) at `0.40` nominal FAR (`0.30` for RF)."
        )

    arch_p = ASSETS_DIR / "figures" / "fig6_aeropfn_architecture.png"
    if arch_p.exists():
        st.image(str(arch_p), width="stretch")

    st.subheader(f"Hosted TabPFN-4 API Token Ledger ({tb['session_actual_delta']:,} / {tb['hard_cap']:,} Hard Cap)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Calls Executed", f"{len(art['ledger'])}")
    m2.metric("Session Tokens Used", f"{tb['session_actual_delta']:,}")
    m3.metric("Start -> End Credits", f"{tb['start_used_credits']:,} -> {tb['end_used_credits']:,}")
    m4.metric("Remaining Monthly", f"{tb['remaining_monthly_credits']:,}")
    st.dataframe(pd.DataFrame(art["ledger"]), width="stretch", hide_index=True, height=260)


def main() -> None:
    st.set_page_config(page_title="Pine's Flight Deck | AeroPFN (Door 17)", page_icon="🚁", layout="wide")
    st.title("Pine's Flight Deck — AeroPFN (Advent of TabPFN-4 Door 17)")
    st.caption(
        "Real-time 24 Hz closed-loop quadrotor control via Target-ID Stacked TabPFN-3.5-Fast + "
        "Uncertainty Safety Supervisor + Physical Hardware Transfer via Hosted TabPFN-4"
    )

    art = load_all_artifacts()
    tabs = st.tabs(
        [
            "Live 3D Flight Deck",
            "Closed-Loop Control & Safety Lab",
            "Real Hardware Transfer (Neural-Fly & ALFA)",
            "Architecture, Token Ledger & Limitations",
        ]
    )
    with tabs[0]:
        render_tab1_hero(art)
    with tabs[1]:
        render_tab2_sim_lab(art)
    with tabs[2]:
        render_tab3_real_uav(art)
    with tabs[3]:
        render_tab4_ledger_and_limits(art)


if __name__ == "__main__":
    main()
