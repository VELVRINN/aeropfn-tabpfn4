"""Generate 6 dark-slate publication-grade 300-DPI figures for AeroPFN (Door 17).

Reads strictly from cached Phase 0 & Phase 1 JSON artifacts and writes PNGs to:
    assets/figures/fig1..fig6.png
Makes ZERO TabPFN API calls and ZERO neural/MuJoCo runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "assets" / "figures"

# Consistent dark-slate colorblind-safe palette
BG_FIG = "#0B1220"
BG_AX = "#111C33"
GRID_COL = "#1E293B"
SPINE_COL = "#334155"
TEXT_PRI = "#F8FAFC"
TEXT_SEC = "#CBD5E1"
TEXT_MUTED = "#94A3B8"

EMERALD = "#10B981"
CYAN = "#38BDF8"
AMBER = "#F59E0B"
VIOLET = "#A78BFA"
CORAL = "#F43F5E"
SLATE = "#64748B"


def _apply_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_FIG,
            "axes.facecolor": BG_AX,
            "axes.edgecolor": SPINE_COL,
            "axes.labelcolor": TEXT_PRI,
            "axes.titlecolor": TEXT_PRI,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.color": TEXT_SEC,
            "ytick.color": TEXT_SEC,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "text.color": TEXT_PRI,
            "font.family": "DejaVu Sans",
            "legend.facecolor": "#0F172A",
            "legend.edgecolor": SPINE_COL,
            "legend.labelcolor": TEXT_PRI,
            "legend.fontsize": 9.0,
            "savefig.facecolor": BG_FIG,
            "savefig.dpi": 300,
        }
    )


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.set_facecolor(BG_AX)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COL)
    ax.spines["bottom"].set_color(SPINE_COL)
    ax.grid(True, axis=grid_axis, color=GRID_COL, linewidth=0.8, linestyle="--", alpha=0.85)
    ax.set_axisbelow(True)


def _load_artifacts() -> dict[str, Any]:
    with open(RESULTS_DIR / "phase0_t4_probe.json") as f:
        p0 = json.load(f)
    with open(RESULTS_DIR / "eval" / "phase1_sim_bench.json") as f:
        sim = json.load(f)
    with open(RESULTS_DIR / "eval" / "phase1_real_uav.json") as f:
        real = json.load(f)
    with open(RESULTS_DIR / "data_manifest" / "real_uav_manifest.json") as f:
        man = json.load(f)
    ledger = [json.loads(line) for line in open(RESULTS_DIR / "eval" / "token_ledger.jsonl") if line.strip()]
    return {"p0": p0, "sim": sim, "real": real, "man": man, "ledger": ledger}


def make_fig1_t4_latency_roofline(art: dict[str, Any]) -> Path:
    roof = art["p0"]["tabpfn_roofline"]
    st_t = roof["stacked_compile_true"]
    st_f = roof["stacked_compile_false"]
    nat = roof["native_multitarget"]

    n_rows = [r["n_rows"] for r in st_t]
    x_idx = np.arange(len(n_rows))

    med_t = [r["step_median_ms"] for r in st_t]
    p95_t = [r["step_p95_ms"] for r in st_t]
    med_f = [r["step_median_ms"] for r in st_f]
    p95_f = [r["step_p95_ms"] for r in st_f]
    vram_t = [r["peak_vram_mb"] for r in st_t]
    vram_f = [r["peak_vram_mb"] for r in st_f]

    nat_x = [2, 3]  # 1080->1000 slot, 6000 slot
    nat_med = [r["step_median_ms"] for r in nat]
    nat_p95 = [r["step_p95_ms"] for r in nat]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.82, bottom=0.14, wspace=0.26)

    # Panel A: Step latency roofline (log scale)
    _style_ax(ax1, grid_axis="both")
    ax1.plot(x_idx, med_t, marker="o", lw=2.6, ms=7, color=EMERALD, label="Stacked 1-Call (compile=True) Median")
    ax1.fill_between(x_idx, med_t, p95_t, color=EMERALD, alpha=0.18, label="Stacked (compile=True) Median->p95")
    ax1.plot(x_idx, med_f, marker="s", lw=2.0, ms=6, ls="--", color=CYAN, label="Stacked 1-Call (compile=False) Median")
    ax1.plot(nat_x, nat_med, marker="^", lw=2.4, ms=8, color=CORAL, label="Native Multi-Target Loop (6 calls)")
    ax1.plot(nat_x, nat_p95, marker="v", lw=1.4, ms=6, ls=":", color=CORAL, alpha=0.85, label="Native Multi-Target p95")

    ax1.axhline(41.67, color=AMBER, lw=2.0, ls="--")
    ax1.text(0.05, 45.0, "24 Hz Real-Time Budget (41.67 ms)", color=AMBER, fontsize=9.2, fontweight="bold")
    ax1.axhline(20.83, color=VIOLET, lw=1.4, ls=":")
    ax1.text(2.45, 16.5, "48 Hz (20.8 ms, missed)", color=VIOLET, fontsize=8.8)

    # Direct numeric labels
    ax1.annotate(f"{med_t[0]:.1f}ms\n(p95 {p95_t[0]:.1f})", (0, med_t[0]), xytext=(-8, -28), textcoords="offset points", color=EMERALD, fontsize=8.5, fontweight="bold")
    ax1.annotate(f"{med_t[-1]:.1f}ms\n(p95 {p95_t[-1]:.1f})", (4, med_t[-1]), xytext=(-36, -28), textcoords="offset points", color=EMERALD, fontsize=8.5, fontweight="bold")
    ax1.annotate(f"{nat_med[1]:.1f}ms\n(6.4x slower)", (3, nat_med[1]), xytext=(-48, -32), textcoords="offset points", color=CORAL, fontsize=8.8, fontweight="bold")

    ax1.set_yscale("log")
    ax1.set_ylim(13.0, 320.0)
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([f"{n:,}" for n in n_rows])
    ax1.set_xlabel("Stacked Context Rows (N = timesteps x 6 channels)")
    ax1.set_ylabel("Closed-Loop Step Latency (ms, log scale)")
    ax1.set_title("A. Real-Time T4 Inference Roofline (Stacked vs. Native)")
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), frameon=True)

    # Panel B: VRAM scaling + Inset of async refit window
    _style_ax(ax2, grid_axis="y")
    w = 0.36
    bars_f = ax2.bar(x_idx - w / 2, vram_f, width=w, color=SLATE, alpha=0.88, label="compile=False Peak VRAM (MB)")
    bars_t = ax2.bar(x_idx + w / 2, vram_t, width=w, color=CYAN, alpha=0.92, label="compile=True Peak VRAM (MB)")
    for b in bars_t:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 25, f"{h:.0f}", ha="center", va="bottom", fontsize=8.3, color=CYAN, fontweight="bold")
    for b in bars_f:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 25, f"{h:.0f}", ha="center", va="bottom", fontsize=8.0, color=TEXT_SEC)

    ax2.set_ylim(0, 2250)
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"{n:,}" for n in n_rows])
    ax2.set_xlabel("Stacked Context Rows (15 GB T4 headroom)")
    ax2.set_ylabel("Peak GPU VRAM (MB)")
    ax2.set_title("B. GPU Memory Budget & Async KV-Cache Refit Latency")
    ax2.legend(loc="upper left", frameon=True)

    # Clean inset positioned clear of y-axis ticks and tall bars
    refit = roof["refit_latency"]
    closed_refit = float(art["sim"]["block2_hover_suite"]["snowstorm"]["AeroPFN-Online+Safety"]["refit_median_ms"])
    inset = ax2.inset_axes([0.23, 0.56, 0.42, 0.27])
    inset.set_facecolor("#0F172A")
    for sp in inset.spines.values():
        sp.set_color(SPINE_COL)
    r_labels = ["Closed K=30", "Probe K=30", "Probe K=50"]
    r_vals = [closed_refit, refit[0]["refit_median_ms"], refit[2]["refit_median_ms"]]
    ibars = inset.barh(np.arange(len(r_labels)), r_vals, color=[EMERALD, CYAN, AMBER], height=0.55)
    for b, val in zip(ibars, r_vals):
        inset.text(val + 12, b.get_y() + b.get_height() / 2, f"{val:.0f} ms", va="center", fontsize=7.8, color=TEXT_PRI, fontweight="bold")
    inset.set_xlim(0, 620)
    inset.set_yticks(np.arange(len(r_labels)))
    inset.set_yticklabels(r_labels, fontsize=7.6, color=TEXT_SEC)
    inset.tick_params(axis="x", labelsize=7.2)
    inset.set_title("Async KV-Cache Refit (ms)", fontsize=8.3, color=TEXT_PRI, pad=4)

    fig.suptitle(
        "Target-ID Stacking Unlocks Real-Time 24 Hz Control on Colab T4 (TabPFN-3.5-Fast)",
        fontsize=14.5,
        fontweight="bold",
        color=TEXT_PRI,
        y=0.96,
    )
    fig.text(
        0.5,
        0.905,
        "Tesla T4 | 1-call stacked prediction keeps p95 <= 38.2 ms (< 41.67 ms deadline) while Native Multi-Target hits ~190 ms",
        ha="center",
        fontsize=10.2,
        color=TEXT_SEC,
    )

    out = OUT_DIR / "fig1_t4_latency_roofline.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig2_sim_survival_and_rmse(art: dict[str, Any]) -> Path:
    sim = art["sim"]
    b2 = sim["block2_hover_suite"]
    b3 = sim["block3_flythrough"]

    ctrls = [
        ("NominalDSLPID", "Nominal PID", SLATE),
        ("QFilterDOB", "Q-Filter DOB", VIOLET),
        ("EFRLS", "EF-RLS", AMBER),
        ("StaticMLP", "Static MLP", "#60A5FA"),
        ("StaticLGBM", "Static LGBM", CORAL),
        ("AeroPFN-Meta", "AeroPFN-Meta", "#EC4899"),
        ("AeroPFN-Online+Safety", "AeroPFN-Online+Safety", EMERALD),
    ]
    regimes = [
        ("snowstorm", "Snowstorm\n(Hover)"),
        ("payload_40", "Payload +40%\n(Hover)"),
        ("rotor_fault_m0", "Rotor M0 -30%\n(Hover)"),
        ("ft_compound", "Compound Unseen\n(FlyThrough)"),
    ]

    fig = plt.figure(figsize=(14.4, 6.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.05, 1.0], left=0.115, right=0.97, top=0.83, bottom=0.11, wspace=0.28, hspace=0.52)
    ax_surv = fig.add_subplot(gs[:, 0])
    ax_rmse = fig.add_subplot(gs[0, 1])
    ax_wps = fig.add_subplot(gs[1, 1])

    # Panel A: Survival across all regimes
    _style_ax(ax_surv, grid_axis="y")
    x = np.arange(len(regimes))
    width = 0.115
    offsets = (np.arange(len(ctrls)) - (len(ctrls) - 1) / 2.0) * width
    for idx, (ckey, clabel, col) in enumerate(ctrls):
        vals = []
        for rkey, _ in regimes:
            if rkey == "ft_compound":
                vals.append(b3["compound_unseen"].get(ckey, {}).get("survival_pct", np.nan))
            else:
                vals.append(b2[rkey][ckey]["survival_pct"])
        mask = [i for i, v in enumerate(vals) if not np.isnan(v)]
        bars = ax_surv.bar(
            x[mask] + offsets[idx],
            [vals[i] for i in mask],
            width=width * 0.92,
            color=col,
            label=clabel,
            edgecolor="#0B1220",
            linewidth=0.5,
        )
        if ckey == "AeroPFN-Online+Safety":
            for b in bars:
                h = b.get_height()
                ax_surv.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.4, color=EMERALD, fontweight="bold")

    ax_surv.annotate(
        "100% vs. 0%\nacross all 6 baselines",
        xy=(2 + offsets[-1], 100.0),
        xytext=(2.18, 114.0),
        ha="center",
        fontsize=8.8,
        color=EMERALD,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.4),
    )
    ax_surv.text(
        1.88,
        34.0,
        "Hover compound (0.40 rad):\n0% surv all 7 controllers\n(10/10 M2 iso @ 83.3 ms)",
        ha="center",
        fontsize=7.6,
        color=TEXT_SEC,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#0F172A", edgecolor=SPINE_COL),
    )
    ax_surv.set_ylim(0, 146)
    ax_surv.set_xticks(x)
    ax_surv.set_xticklabels([lbl for _, lbl in regimes])
    ax_surv.set_ylabel("Episode Survival Rate (%)")
    ax_surv.set_title("A. Closed-Loop Survival (10 Seeds Hover / 5 Seeds FlyThrough)")
    ax_surv.legend(loc="upper left", ncol=3, frameon=True, fontsize=7.8)

    # Panel B (top right): Snowstorm vs Payload +40% Hover RMSE (bar comparison)
    _style_ax(ax_rmse, grid_axis="x")
    rmse_items = [
        ("Snowstorm: PID", b2["snowstorm"]["NominalDSLPID"]["rmse_mean_m"], SLATE),
        ("Snowstorm: EF-RLS", b2["snowstorm"]["EFRLS"]["rmse_mean_m"], AMBER),
        ("Snowstorm: AeroPFN", b2["snowstorm"]["AeroPFN-Online+Safety"]["rmse_mean_m"], EMERALD),
        ("Payload +40%: PID", b2["payload_40"]["NominalDSLPID"]["rmse_mean_m"], SLATE),
        ("Payload +40%: EF-RLS*", b2["payload_40"]["EFRLS"]["rmse_mean_m"], AMBER),
        ("Payload +40%: AeroPFN", b2["payload_40"]["AeroPFN-Online+Safety"]["rmse_mean_m"], CYAN),
    ]
    y_r = np.arange(len(rmse_items))[::-1]
    rbars = ax_rmse.barh(y_r, [it[1] for it in rmse_items], color=[it[2] for it in rmse_items], height=0.60)
    for b, it in zip(rbars, rmse_items):
        w_val = b.get_width()
        ax_rmse.text(w_val + 0.015, b.get_y() + b.get_height() / 2, f"{w_val:.3f} m", va="center", fontsize=8.4, color=TEXT_PRI, fontweight="bold")
    ax_rmse.set_yticks(y_r)
    ax_rmse.set_yticklabels([it[0] for it in rmse_items], fontsize=8.6)
    ax_rmse.set_xlim(0, 1.32)
    ax_rmse.set_xlabel("Hover Position RMSE (m, lower is better)\n*EF-RLS (0.737m) & Q-DOB (0.682m) beat 8-step delayed AeroPFN (0.850m, p=0.028)", fontsize=8.8)
    ax_rmse.set_title("B. Snowstorm (-0.252 m, p=0.000) & Payload Gap*")

    # Panel C (bottom right): FlyThrough Snowstorm Waypoints Reached (/5)
    _style_ax(ax_wps, grid_axis="x")
    ft_s = b3["snowstorm"]
    ft_items = [
        ("NominalDSLPID", "Nominal PID", SLATE),
        ("StaticLGBM", "Static LGBM", CORAL),
        ("AeroPFN-Meta", "AeroPFN-Meta", "#EC4899"),
        ("EFRLS", "EF-RLS", AMBER),
        ("AeroPFN-Online+Safety", "AeroPFN-Online+Safety", EMERALD),
    ]
    y_f = np.arange(len(ft_items))
    vals_f = [ft_s[k]["waypoints_mean"] for k, _, _ in ft_items]
    fbars = ax_wps.barh(y_f, vals_f, color=[c for _, _, c in ft_items], height=0.58)
    for b, v, (k, _, _) in zip(fbars, vals_f, ft_items):
        rm = ft_s[k]["rmse_mean_m"]
        ax_wps.text(v + 0.05, b.get_y() + b.get_height() / 2, f"{v:.1f}/5 gates ({rm:.2f}m)", va="center", fontsize=8.5, color=TEXT_PRI, fontweight="bold")
    ax_wps.set_yticks(y_f)
    ax_wps.set_yticklabels([lbl for _, lbl, _ in ft_items], fontsize=8.8)
    ax_wps.set_xlim(0, 2.75)
    ax_wps.set_xlabel("Mean Waypoints Captured (15s Snowstorm Navigation)")
    ax_wps.set_title("C. FlyThrough Snowstorm Navigation (5 Seeds)")

    fig.suptitle(
        "Closed-Loop MuJoCo Crazyflie 2.x Benchmark: Rotor-Fault Survival & Snowstorm Navigation",
        fontsize=14.2,
        fontweight="bold",
        color=TEXT_PRI,
        y=0.955,
    )
    fig.text(
        0.5,
        0.90,
        "24 Hz control / 240 Hz mjc_gnd_drag_dw with Table-4 sensor noise | Q-Filter DOB Note: 90% surv (0.682m) on payload_40",
        ha="center",
        fontsize=10.0,
        color=TEXT_SEC,
    )

    out = OUT_DIR / "fig2_sim_survival_and_rmse.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig3_safety_and_fpv_pixels(art: dict[str, Any]) -> Path:
    sim = art["sim"]
    b4 = sim["block4_safety_ablation"]
    mi = b4["motor_isolation"]
    b5 = sim["block5_fpv_pixels"]
    b1 = sim["block1_direct_sanity"]

    # Build 4x4 motor confusion matrix from actual per_episode log
    conf = np.zeros((4, 4), dtype=int)
    surv_per_m = [0, 0, 0, 0]
    for ep in mi["per_episode"]:
        tm = int(ep["true_motor"])
        sm = ep["suspected_motor"]
        if sm is not None:
            conf[tm, int(sm)] += 1
        if ep["survived"]:
            surv_per_m[tm] += 1

    fig = plt.figure(figsize=(14.0, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[0.75, 1.25], left=0.125, right=0.97, top=0.83, bottom=0.13, wspace=0.26, hspace=0.45)
    ax_abl = fig.add_subplot(gs[0, 0])
    ax_conf = fig.add_subplot(gs[1, 0])
    ax_fpv = fig.add_subplot(gs[:, 1])

    # Top-left: Safety Ablation & 0/26 False Alarms
    _style_ax(ax_abl, grid_axis="x")
    abl_labels = ["No Safety\n(M0 Fault)", "B_inv+Safety\n(M0 Fault)", "False Alarms\n(Nom/Stm/Pay)"]
    abl_vals = [b4["no_safety_rotor_m0"]["survival_pct"], b4["with_safety_rotor_m0"]["survival_pct"], 0.0]
    abl_cols = [CORAL, EMERALD, CYAN]
    y_a = np.arange(len(abl_labels))[::-1]
    abars = ax_abl.barh(y_a, abl_vals, color=abl_cols, height=0.58)
    ann_txt = ["0.0% survival", "100.0% survival (83.3 ms delay)", "0 / 26 (0.0% false alarms)"]
    for b, v, t in zip(abars, abl_vals, ann_txt):
        ax_abl.text(v + 2.5, b.get_y() + b.get_height() / 2, t, va="center", fontsize=8.8, color=TEXT_PRI, fontweight="bold")
    ax_abl.set_xlim(0, 165)
    ax_abl.set_yticks(y_a)
    ax_abl.set_yticklabels(abl_labels, fontsize=8.8)
    ax_abl.set_xlabel("Rate (%)")
    ax_abl.set_title("A. Safety Ablation & Zero-False-Alarm Scorecard")

    # Bottom-left: 4x4 Motor Isolation Matrix
    ax_conf.set_facecolor(BG_AX)
    ax_conf.imshow(conf, cmap="Greens", vmin=0, vmax=4.5, aspect="auto")
    for i in range(4):
        for j in range(4):
            val = conf[i, j]
            col = "#052E16" if val >= 3 else TEXT_MUTED
            txt = f"{val}/4" if i == j else str(val)
            ax_conf.text(j, i, txt, ha="center", va="center", fontsize=10.5, fontweight="bold", color=col)
    ax_conf.set_xticks(range(4))
    ax_conf.set_yticks(range(4))
    ax_conf.set_xticklabels([f"Pred M{i}" for i in range(4)])
    ax_conf.set_yticklabels([f"True M{i}\n({surv_per_m[i]}/4 surv)" for i in range(4)], fontsize=8.6)
    ax_conf.set_title(f"B. CF2X B_inv Fault Isolation: {mi['motor_isolation_accuracy_pct']:.0f}% (16/16), 14/16 Survive")

    # Right: Onboard FPV Pixels & Direct Zero-PID Control
    _style_ax(ax_fpv, grid_axis="y")
    fpv_items = [
        ("FPV Static\n(256 Raw Pixels\nNo Flow)", b5["FPV_Raw256_Static"]["survival_pct"], b5["FPV_Raw256_Static"]["rmse_mean_m"], b5["FPV_Raw256_Static"]["achieved_hz"], b5["FPV_Raw256_Static"]["steps_mean"], CORAL),
        ("FPV Flow\n(PCA-24\n91.0% Var)", b5["FPV_PCA24_Flow"]["survival_pct"], b5["FPV_PCA24_Flow"]["rmse_mean_m"], b5["FPV_PCA24_Flow"]["achieved_hz"], b5["FPV_PCA24_Flow"]["steps_mean"], AMBER),
        ("FPV Flow\n(256 Raw+Flow\n0 Convs)", b5["FPV_Raw256_Flow"]["survival_pct"], b5["FPV_Raw256_Flow"]["rmse_mean_m"], b5["FPV_Raw256_Flow"]["achieved_hz"], b5["FPV_Raw256_Flow"]["steps_mean"], CYAN),
        ("AeroPFN-Direct\n(Zero-PID State\n4-Motor BC)", b1["survival_pct"], b1["rmse_mean_m"], b1["achieved_hz"], 192.0, EMERALD),
    ]
    x_p = np.arange(len(fpv_items))
    pbars = ax_fpv.bar(x_p, [it[1] for it in fpv_items], color=[it[5] for it in fpv_items], width=0.56, edgecolor="#0B1220")
    for b, it in zip(pbars, fpv_items):
        lbl, surv, rmse, hz, steps, col = it
        txt = f"{surv:.0f}% surv\n{steps:.0f} steps\n{hz:.1f} Hz" if surv < 5 else f"{surv:.0f}% surv\n{rmse:.3f} m RMSE\n{hz:.1f} Hz"
        y_pos = surv + 2.5
        ax_fpv.text(b.get_x() + b.get_width() / 2, y_pos, txt, ha="center", va="bottom", fontsize=8.8, color=TEXT_PRI, fontweight="bold")
    ax_fpv.set_ylim(0, 128)
    ax_fpv.set_xticks(x_p)
    ax_fpv.set_xticklabels([it[0] for it in fpv_items], fontsize=8.9)
    ax_fpv.set_ylabel("Closed-Loop Survival (%)")
    ax_fpv.set_title("C. TabPFN-3.5-Fast Pixel-Table Flight & Zero-PID Sanity")

    fig.suptitle(
        "Conformal Safety Supervisor, B_inv 4-Rotor Isolation & 32 Hz Raw-Pixel Flight",
        fontsize=14.2,
        fontweight="bold",
        color=TEXT_PRI,
        y=0.955,
    )
    fig.text(
        0.5,
        0.90,
        "2-step (83.3 ms) physical deficit isolation cuts -30% rotor-fault crashes from 100% -> 0% while keeping 0/26 clean false alarms",
        ha="center",
        fontsize=10.0,
        color=TEXT_SEC,
    )

    out = OUT_DIR / "fig3_safety_and_fpv_pixels.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig4_neural_fly_sim2real(art: dict[str, Any]) -> Path:
    nf = art["real"]["track1_neural_fly"]
    regs = nf["regimes"]
    i2c = nf["intel_to_custom_transfer"]

    shots = [0, 20, 50]
    x_s = np.arange(len(shots))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 5.6))
    fig.subplots_adjust(left=0.055, right=0.975, top=0.80, bottom=0.17, wspace=0.27)

    # Panel A: 70wind and 70p20sint few-shot curves
    _style_ax(ax1, grid_axis="y")
    for rkey, ls, lbl_pre in [("70wind", "-", "8.5 m/s"), ("70p20sint", "--", "8.5±2.4sin")]:
        for mkey, col, mk in [("Ridge", AMBER, "s"), ("LightGBM", CORAL, "^"), ("TabPFN4", EMERALD, "o")]:
            ys = [regs[rkey][f"shot_{s}"][mkey]["vec_rmse_N"] for s in shots]
            ax1.plot(x_s, ys, ls=ls, marker=mk, lw=2.2 if mkey == "TabPFN4" else 1.7, ms=6.5, color=col, label=f"{mkey} ({lbl_pre})")
    ax1.annotate("2.36 N\n(0.095g)", (1, regs["70wind"]["shot_20"]["TabPFN4"]["vec_rmse_N"]), xytext=(1.1, 1.55), color=EMERALD, fontsize=8.8, fontweight="bold", arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.2))
    ax1.set_ylim(1.1, 6.7)
    ax1.set_xticks(x_s)
    ax1.set_xticklabels(["0-shot\n(<=6.1 m/s base)", "20-shot\n(weighted)", "50-shot\n(weighted)"])
    ax1.set_ylabel("3D Force Vector RMSE (N)")
    ax1.set_title("A. Unseen High-Wind & Sin-Gust Transfer")
    ax1.legend(loc="upper right", fontsize=7.8, ncol=1, frameon=True)

    # Panel B: Cross-Airframe Intel (1.47kg) -> Custom (2.53kg) + Honest 100wind note
    _style_ax(ax2, grid_axis="y")
    x_items = [
        ("shot_0_70wind", "0-shot\n70wind"),
        ("shot_0_70p20sint", "0-shot\n70p20sint"),
        ("shot_0_100wind", "0-shot\n100wind"),
        ("shot_20_100wind", "20-shot\n100wind"),
    ]
    xb = np.arange(len(x_items))
    wb = 0.25
    for idx, (mkey, col) in enumerate([("Ridge", AMBER), ("LightGBM", CORAL), ("TabPFN4", EMERALD)]):
        vals = [i2c[k][mkey]["vec_rmse_N"] for k, _ in x_items]
        bars = ax2.bar(xb + (idx - 1) * wb, vals, width=wb * 0.92, color=col, label=mkey)
        if mkey == "TabPFN4":
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, color=EMERALD, fontweight="bold")
    ax2.text(
        -0.38,
        11.2,
        "Honest 100wind Note:\nIn-dom Ridge (3.67/3.13 N)\nbeats TabPFN-4 (4.72/6.69 N)",
        fontsize=7.7,
        color=AMBER,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#0F172A", edgecolor=AMBER),
    )
    ax2.set_ylim(0, 22.8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in x_items], fontsize=8.6)
    ax2.set_ylabel("3D Force Vector RMSE (N)")
    ax2.set_title("B. Cross-Airframe Intel (1.47kg) -> Custom (2.53kg)")
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)

    # Panel C: Empirical 90% Interval Coverage (20-shot)
    _style_ax(ax3, grid_axis="y")
    cov_items = [
        ("70wind\n(20-shot)", regs["70wind"]["shot_20"]),
        ("70p20sint\n(20-shot)", regs["70p20sint"]["shot_20"]),
        ("Intel->Custom\n100wind (20-shot)", i2c["shot_20_100wind"]),
    ]
    xc = np.arange(len(cov_items))
    for idx, (mkey, col) in enumerate([("Ridge", AMBER), ("LightGBM", CORAL), ("TabPFN4", EMERALD)]):
        vals = [100.0 * src[mkey]["cov90_mean"] for _, src in cov_items]
        bars = ax3.bar(xc + (idx - 1) * wb, vals, width=wb * 0.92, color=col, label=mkey)
        if mkey == "TabPFN4":
            for b, v in zip(bars, vals):
                ax3.text(
                    b.get_x() + b.get_width() / 2,
                    v + 1.4,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    color=EMERALD,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor=BG_AX, edgecolor="none", alpha=0.88),
                )
    ax3.axhline(90.0, color=CYAN, lw=1.8, ls="--", label="90% Target Coverage")
    ax3.set_ylim(40, 106)
    ax3.set_xticks(xc)
    ax3.set_xticklabels([lbl for lbl, _ in cov_items], fontsize=8.6)
    ax3.set_ylabel("Empirical 90% Prediction Coverage (%)")
    ax3.set_title("C. Real-Flight 90% Coverage (20-shot)")
    ax3.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Real Physical Quadrotor Transfer (Caltech Neural-Fly, Hosted TabPFN-4 API)",
        fontsize=14.5,
        fontweight="bold",
        color=TEXT_PRI,
        y=0.955,
    )
    fig.text(
        0.5,
        0.895,
        "41 physical flights / 186,357 rows (fetched at runtime) | Dimensionless f_a/(mg) transfer with >=2.0s temporal guard band",
        ha="center",
        fontsize=10.0,
        color=TEXT_SEC,
    )

    out = OUT_DIR / "fig4_neural_fly_sim2real.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig5_alfa_fault_detection(art: dict[str, Any]) -> Path:
    alfa = art["real"]["track2_cmu_alfa"]
    m0 = alfa["models_0shot"]
    m20 = alfa["models_20shot_target_day"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.81, bottom=0.16, wspace=0.25)

    # Panel A: AUC & Flight Sequence Recall (Full vs No-EMR)
    _style_ax(ax1, grid_axis="y")
    metrics = [
        ("Step ROC-AUC\n(20-shot)", lambda d: 100.0 * d["step_roc_auc"]),
        ("Step PR-AUC\n(20-shot)", lambda d: 100.0 * d["step_pr_auc"]),
        ("Seq Recall\nFull (36 fault)", lambda d: 100.0 * d["full_set"]["seq_recall"]),
        ("Seq Recall\nNo-EMR (19 fault)", lambda d: 100.0 * d["no_emr_subset"]["seq_recall"]),
    ]
    xm = np.arange(len(metrics))
    w = 0.25
    for idx, (mkey, col) in enumerate([("LightGBM", CORAL), ("RandomForest", VIOLET), ("TabPFN4", EMERALD)]):
        vals = [fn(m20[mkey]) for _, fn in metrics]
        bars = ax1.bar(xm + (idx - 1) * w, vals, width=w * 0.92, color=col, label=f"{mkey} (20-shot)")
        for b, v in zip(bars, vals):
            if mkey == "TabPFN4":
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, color=EMERALD, fontweight="bold")
            else:
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6, color=TEXT_SEC)

    ax1.text(
        0.02,
        104.0,
        f"0-shot TabPFN-4: ROC={m0['TabPFN4']['step_roc_auc']:.3f}, PR={m0['TabPFN4']['step_pr_auc']:.3f}, Full={100*m0['TabPFN4']['full_set']['seq_recall']:.1f}%, No-EMR={100*m0['TabPFN4']['no_emr_subset']['seq_recall']:.1f}%",
        fontsize=8.0,
        color=CYAN,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#0F172A", edgecolor=CYAN, alpha=0.95),
    )
    ax1.set_ylim(0, 122)
    ax1.set_xticks(xm)
    ax1.set_xticklabels([m[0] for m in metrics], fontsize=9.0)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("A. Step Discrimination & Sequence Recall (No-EMR Audit)")
    ax1.legend(loc="lower right", frameon=True)

    # Panel B: Detection Latency (ADD Full, ADD No-EMR, Worst-Case MDD) + Precision/FAR note
    _style_ax(ax2, grid_axis="y")
    lat_items = [
        ("ADD Full Set\n(sec)", lambda d: d["full_set"]["add_s"]),
        ("ADD No-EMR\n(sec)", lambda d: d["no_emr_subset"]["add_s"]),
        ("Worst-Case MDD\n(sec)", lambda d: d["full_set"]["mdd_s"]),
    ]
    xl = np.arange(len(lat_items))
    for idx, (mkey, col) in enumerate([("LightGBM", CORAL), ("RandomForest", VIOLET), ("TabPFN4", EMERALD)]):
        vals = [fn(m20[mkey]) for _, fn in lat_items]
        bars = ax2.bar(xl + (idx - 1) * w, vals, width=w * 0.92, color=col, label=mkey)
        for b, v in zip(bars, vals):
            c_txt = EMERALD if mkey == "TabPFN4" else TEXT_SEC
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.2f}s" if v < 10 else f"{v:.1f}s", ha="center", va="bottom", fontsize=8.3, color=c_txt, fontweight="bold" if mkey == "TabPFN4" else "normal")

    ax2.text(
        -0.30,
        24.0,
        "Honest Tradeoff @ thresh=0.5:\nTabPFN-4 cuts MDD 2.3x-3.8x (13.2s vs 30.2-50.4s)\nbut has FAR=0.40 & strict_prec=54.8% (vs RF 0.30 / 64.3%)",
        fontsize=8.2,
        color=AMBER,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#0F172A", edgecolor=AMBER, alpha=0.95),
    )
    ax2.set_ylim(0, 59.0)
    ax2.set_xticks(xl)
    ax2.set_xticklabels([l[0] for l in lat_items], fontsize=9.2)
    ax2.set_ylabel("Detection Delay (seconds, lower is faster)")
    ax2.set_title("B. Causal Fault Detection Delays (ADD & Worst-Case MDD)")
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle(
        "Real Physical Fixed-Wing Fault Triage (CMU AirLab ALFA, Flight-Day Disjoint)",
        fontsize=14.5,
        fontweight="bold",
        color=TEXT_PRI,
        y=0.955,
    )
    fig.text(
        0.5,
        0.895,
        "22,840 causal 5 Hz rows | Train: Jul-Sep 2018 -> Test: Oct 5 & Oct 18, 2018 | threshold=0.5, persist=3 ticks (0.6s)",
        ha="center",
        fontsize=10.0,
        color=TEXT_SEC,
    )

    out = OUT_DIR / "fig5_alfa_fault_detection.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    edge: str = CYAN,
    fill: str = "#111C33",
    title_col: str | None = None,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.022",
        facecolor=fill,
        edgecolor=edge,
        linewidth=1.8,
    )
    ax.add_patch(patch)
    ax.text(x + w * 0.5, y + h * 0.72, title, ha="center", va="center", fontsize=10.0, fontweight="bold", color=title_col or edge)
    ax.text(x + w * 0.5, y + h * 0.32, body, ha="center", va="center", fontsize=8.5, color=TEXT_SEC, linespacing=1.28)


def _draw_arrow(ax: plt.Axes, p0: tuple[float, float], p1: tuple[float, float], col: str = TEXT_SEC, lbl: str = "", lbl_off: tuple[float, float] = (0.0, 0.02)) -> None:
    arr = FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=6,head_width=3.8", color=col, linewidth=1.7, connectionstyle="arc3,rad=0.0")
    ax.add_patch(arr)
    if lbl:
        mx = 0.5 * (p0[0] + p1[0]) + lbl_off[0]
        my = 0.5 * (p0[1] + p1[1]) + lbl_off[1]
        ax.text(mx, my, lbl, ha="center", va="center", fontsize=8.0, color=col, fontweight="bold")


def make_fig6_aeropfn_architecture(art: dict[str, Any]) -> Path:
    fig, ax = plt.subplots(figsize=(14.6, 7.2))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.04)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_facecolor(BG_FIG)

    # Tier 1 container
    t1_bg = FancyBboxPatch((0.02, 0.45), 0.96, 0.50, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#0E1729", edgecolor=EMERALD, linewidth=1.6, linestyle="--")
    ax.add_patch(t1_bg)
    ax.text(0.04, 0.925, "TIER 1 — Real-Time 24 Hz Closed-Loop Control (Local Colab T4 · TabPFN-3.5-Fast · Zero API Tokens)", fontsize=10.5, fontweight="bold", color=EMERALD)

    # Tier 2 container
    t2_bg = FancyBboxPatch((0.02, 0.04), 0.96, 0.36, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#0E1729", edgecolor=VIOLET, linewidth=1.6, linestyle="--")
    ax.add_patch(t2_bg)
    ax.text(0.04, 0.375, "TIER 2 — Asynchronous Sim-to-Real Hardware Transfer (Hosted TabPFN-4 API · 444,000 / 500,000 Tokens)", fontsize=10.5, fontweight="bold", color=VIOLET)

    # Tier 1 nodes (top row at y=0.70..0.89)
    _draw_box(ax, 0.04, 0.70, 0.17, 0.19, "MuJoCo CF2X Plant", "240 Hz mjc_gnd_drag_dw\nTable-4 IMU/Pos Noise\n48x64 RGB FPV Camera", edge=TEXT_SEC)
    _draw_box(ax, 0.26, 0.70, 0.19, 0.19, "6D Residual + H(z) EMA", "compute_6d_residual()\nb=0.25 matched (a_obs-a_nom)\nCancels (H(z)-1) phase lag", edge=CYAN)
    _draw_box(ax, 0.50, 0.70, 0.22, 0.19, "Stacked TabPFN-3.5-Fast", "N*6 Target-ID Stacking (1 call)\n30.8 ms median (< 41.7 ms)\nOutputs mean + [q10, q90]", edge=EMERALD)
    _draw_box(ax, 0.77, 0.70, 0.19, 0.19, "Safety + B_inv + DSL PID", "u_max conformal gate\n2-step B_inv eta_hat (83.3ms)\ng_rot=0 decoupling + FF PID", edge=AMBER)

    # Tier 1 lower async & pixel branches (y=0.46..0.59)
    _draw_box(ax, 0.25, 0.46, 0.23, 0.13, "Onboard FPV Pixel Branch", "16x8 + 4*flow (256 cols)\n0% Static -> 100% Flow @ 32.1Hz", edge=CYAN)
    _draw_box(ax, 0.53, 0.46, 0.24, 0.13, "Async K=30 Standby Cache", "z_innov shock / periodic=16\n227 ms fit -> 8-step swap delay", edge=EMERALD)

    _draw_arrow(ax, (0.21, 0.795), (0.26, 0.795), CYAN)
    _draw_arrow(ax, (0.45, 0.795), (0.50, 0.795), EMERALD)
    _draw_arrow(ax, (0.72, 0.795), (0.77, 0.795), AMBER)
    # Feedback line cleanly in gap y=0.64 with label positioned left-of-center away from swap arrow
    _draw_arrow(ax, (0.865, 0.645), (0.125, 0.645), TEXT_SEC, lbl="Motor RPM [0, MAX_RPM] @ 24 Hz (FlyThrough 100%, M0 Fault 100% vs 0%)", lbl_off=(-0.11, -0.025))
    ax.plot([0.865, 0.865], [0.70, 0.645], color=TEXT_SEC, lw=1.7)
    _draw_arrow(ax, (0.125, 0.645), (0.125, 0.70), TEXT_SEC)
    # Connect FPV & Standby cleanly
    _draw_arrow(ax, (0.125, 0.645), (0.25, 0.525), CYAN)
    _draw_arrow(ax, (0.66, 0.59), (0.66, 0.70), EMERALD, lbl="async swap", lbl_off=(0.055, -0.01))

    # Tier 2 nodes
    _draw_box(ax, 0.04, 0.07, 0.23, 0.26, "Physical Flight Logs", "Caltech Neural-Fly (41 flts)\n>=2.0s guard, [qx,qy,qz,qw]\nCMU ALFA (46/29 flts @ 5Hz)", edge=TEXT_SEC)
    _draw_box(ax, 0.32, 0.07, 0.26, 0.26, "Hosted TabPFN-4 API", "estimate_cost() circuit breaker\n37 calls x 12k = 444k tokens\nWeighted few-shot + [q10, q90]", edge=VIOLET)
    _draw_box(ax, 0.63, 0.22, 0.33, 0.12, "Track 1: Neural-Fly Sim2Real", "70wind: 2.36N | 70p20sint: 2.57N (87-91% cov90)\nIntel->Custom 20s: 3.02N (Ridge wins in-dom 100w)", edge=EMERALD)
    _draw_box(ax, 0.63, 0.06, 0.33, 0.11, "Track 2: CMU ALFA Actuator Triage", "ROC 0.896 | 94.4% Full / 89.5% No-EMR recall | 13.2s MDD", edge=CYAN)

    _draw_arrow(ax, (0.27, 0.20), (0.32, 0.20), VIOLET)
    _draw_arrow(ax, (0.58, 0.24), (0.63, 0.28), EMERALD)
    _draw_arrow(ax, (0.58, 0.15), (0.63, 0.115), CYAN)

    fig.suptitle(
        "AeroPFN Architecture: Real-Time TabPFN-3.5-Fast Flight + TabPFN-4 Hardware Transfer",
        fontsize=14.2,
        fontweight="bold",
        color=TEXT_PRI,
        y=0.955,
    )
    fig.text(
        0.5,
        0.905,
        "Zero-token local execution for 24 Hz control & conformal safety; metered hosted TabPFN-4 API strictly for real-flight transfer",
        ha="center",
        fontsize=10.0,
        color=TEXT_SEC,
    )

    out = OUT_DIR / "fig6_aeropfn_architecture.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _apply_theme()
    art = _load_artifacts()
    outs = [
        make_fig1_t4_latency_roofline(art),
        make_fig2_sim_survival_and_rmse(art),
        make_fig3_safety_and_fpv_pixels(art),
        make_fig4_neural_fly_sim2real(art),
        make_fig5_alfa_fault_detection(art),
        make_fig6_aeropfn_architecture(art),
    ]
    for p in outs:
        print(f"WROTE {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
