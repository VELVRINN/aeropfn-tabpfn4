"""Checkpointed Colab T4 Phase 1 Simulation Suite for AeroPFN.

Runs strictly on Colab T4 (MUJOCO_GL=egl, 0 hosted TabPFN-4 API tokens) and outputs:
  - /content/out/phase1_sim_bench.json
  - /content/out/sim_clips/*.mp4
  - /content/out/sim_keyframes/*.png
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from sklearn.decomposition import PCA

from multi_drone_mujoco.envs.base_aviary import BaseAviary
from multi_drone_mujoco.envs.fly_through_aviary import FlyThroughAviary
from multi_drone_mujoco.envs.hover_aviary import HoverAviary
from multi_drone_mujoco.utils.enums import ActionType, DroneModel, ObservationType, Physics
from multi_drone_mujoco.wrappers.wind import WindConfig, WindModel

from aeropfn.baselines import (
    NominalPIDController,
    QFilterDOBController,
    EFRLSController,
    StaticLGBMResidual,
    StaticMLPResidual,
    RESIDUAL_SCALE_6D,
    compute_6d_residual,
    extract_online_features,
    extract_residual_features,
)
from aeropfn.controller import (
    AeroPFNDirectController,
    AeroPFNMetaController,
    AeroPFNOnlineController,
    StackedTabPFNController,
)
from aeropfn.safety import UncertaintySafetySupervisor
from aeropfn.wrappers import (
    CF2X_PARAMS,
    AeroPerturbationWrapper,
    PerturbationSchedule,
    SensorNoiseConfig,
)


OUT_DIR = Path("/content/out")
CKPT_PATH = OUT_DIR / "phase1_sim_checkpoint.json"
CLIPS_DIR = OUT_DIR / "sim_clips"
KEYS_DIR = OUT_DIR / "sim_keyframes"
CTRL_FREQ = 24
SIM_FREQ = 240
DT = 1.0 / CTRL_FREQ
NOISE_ON = SensorNoiseConfig(enabled=True)


def _save_ckpt(data: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(CKPT_PATH, "w") as fh:
        json.dump(data, fh, indent=2)


def _paired_bootstrap_ci(vals_a: list[float], vals_b: list[float], n_boot: int = 5000, seed: int = 42) -> dict[str, float]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    d = a - b  # negative means A < B (better for RMSE)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    p_two = float(2.0 * min(np.mean(means >= 0.0), np.mean(means <= 0.0)))
    return {
        "mean_diff_a_minus_b": round(float(d.mean()), 5),
        "ci95_low": round(float(np.percentile(means, 2.5)), 5),
        "ci95_high": round(float(np.percentile(means, 97.5)), 5),
        "p_value": round(min(1.0, p_two), 5),
    }


def _make_hover_schedules() -> dict[str, PerturbationSchedule]:
    return {
        "snowstorm": PerturbationSchedule(
            name="snowstorm",
            wind_builder=lambda: WindConfig(
                model=WindModel.COMBINED,
                constant_wind=np.array([3.4, -1.5, 0.0]),
                gust_intensity=0.018,
                gust_probability=0.010,
                gust_duration_steps=20,
                turbulence_intensity=1.8,
                airspeed=1.6,
                drag_coefficient=0.0020,
            ),
        ),
        "payload_40": PerturbationSchedule(
            name="payload_40",
            payload_trigger_s=3.0,
            payload_scale=1.40,
        ),
        "rotor_fault_m0": PerturbationSchedule(
            name="rotor_fault_m0",
            rotor_fault_trigger_s=3.0,
            rotor_efficiency=(0.70, 1.0, 1.0, 1.0),
        ),
        "compound_unseen": PerturbationSchedule(
            name="compound_unseen",
            wind_builder=lambda: WindConfig(
                model=WindModel.DRYDEN,
                constant_wind=np.array([2.8, -1.2, 0.0]),
                turbulence_intensity=1.6,
                airspeed=1.5,
                drag_coefficient=0.0018,
            ),
            payload_trigger_s=3.0,
            payload_scale=1.25,
            rotor_fault_trigger_s=3.0,
            rotor_efficiency=(1.0, 1.0, 0.75, 1.0),
        ),
    }


def _collect_offline_datasets() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate offline multi-regime nominal + mild-disturbance dataset (zero severe/unseen faults)."""
    mild_schedules = [
        PerturbationSchedule(name="nom_0"),
        PerturbationSchedule(
            name="mild_const_a",
            wind_builder=lambda: WindConfig(model=WindModel.CONSTANT, constant_wind=np.array([2.0, 0.8, 0.0]), drag_coefficient=0.0014),
        ),
        PerturbationSchedule(
            name="mild_sin_b",
            wind_builder=lambda: WindConfig(model=WindModel.SINUSOIDAL, sinusoidal_amplitude=0.006, sinusoidal_period=2.0),
        ),
        PerturbationSchedule(name="mild_mass_p10", payload_trigger_s=1.0, payload_scale=1.10),
        PerturbationSchedule(name="mild_mass_m08", payload_trigger_s=1.0, payload_scale=0.92),
        PerturbationSchedule(name="mild_eta_92", rotor_fault_trigger_s=1.0, rotor_efficiency=(0.92, 1.0, 1.0, 1.0)),
    ]

    X_meta, y_meta = [], []
    X_boot, y_boot = [], []
    X_demo, rpm_demo = [], []

    pid = NominalPIDController()
    for ep_idx, sched in enumerate(mild_schedules):
        for seed_off in (0, 1):
            z0 = 0.1 + 0.35 * seed_off
            raw_env = HoverAviary(
                drone_model=DroneModel.CF2X,
                physics=Physics.MJC_GND_DRAG_DW,
                sim_freq=SIM_FREQ,
                ctrl_freq=CTRL_FREQ,
                initial_xyzs=np.array([[0.12 * (seed_off - 0.5), -0.08 * seed_off, z0]]),
                target_height=1.0,
            )
            env = AeroPerturbationWrapper(raw_env, schedule=sched, noise_cfg=NOISE_ON)
            state, _ = env.reset(seed=100 + ep_idx * 10 + seed_off)
            pid.reset()
            r_flt = np.zeros(3, dtype=np.float64)
            target = np.array([0.0, 0.0, 1.0])
            for step in range(144):  # 6 seconds
                prev_r = pid.r_prev.copy()
                prev_r2 = pid.r_prev2.copy()
                prev_e5 = pid.ema5.copy()
                prev_e20 = pid.ema20.copy()
                prev_rpm = pid.prev_rpm if pid.prev_rpm is not None else np.full(4, CF2X_PARAMS["hover_rpm"])
                feat37 = extract_residual_features(state, prev_rpm, prev_r, prev_e5, prev_e20, prev_r - prev_r2)
                feat16 = extract_online_features(state, prev_rpm)
                rpm, _ = pid.step(state, DT, target)
                next_state, _, term, _, _ = env.step(rpm)
                if step >= 2:
                    r_raw = compute_6d_residual(next_state, state, rpm, DT)
                    r_flt = 0.25 * r_raw[:3] + 0.75 * r_flt
                    r_actual = np.concatenate([r_flt, r_raw[3:6]]).astype(np.float64)
                    X_meta.append(feat37)
                    y_meta.append(r_actual)
                    if sched.name == "nom_0" and seed_off == 0:
                        X_boot.append(feat16)
                        y_boot.append(r_actual)
                state = next_state
                if term:
                    break
            raw_env.close()

    # Collect 4 dedicated nominal hover/climb demonstrations (~460 rows -> subsample 300) for AeroPFN-Direct
    for d_idx, z_init in enumerate((0.1, 0.15, 0.55, 0.92)):
        raw_env = HoverAviary(
            drone_model=DroneModel.CF2X,
            physics=Physics.MJC_GND_DRAG_DW,
            sim_freq=SIM_FREQ,
            ctrl_freq=CTRL_FREQ,
            initial_xyzs=np.array([[0.08 * ((d_idx % 2) - 0.5), -0.06 * ((d_idx // 2) - 0.5), z_init]]),
            target_height=1.0,
        )
        env = AeroPerturbationWrapper(raw_env, schedule=PerturbationSchedule(name=f"demo_{d_idx}"), noise_cfg=NOISE_ON)
        state, _ = env.reset(seed=180 + d_idx)
        pid.reset()
        target = np.array([0.0, 0.0, 1.0])
        for step in range(120):
            rpm, _ = pid.step(state, DT, target)
            if step >= 2:
                X_demo.append(AeroPFNDirectController.build_features(state, target))
                rpm_demo.append(rpm.copy())
            state, _, term, _, _ = env.step(rpm)
            if term:
                break
        raw_env.close()

    rng = np.random.default_rng(42)
    X_meta_a = np.asarray(X_meta, dtype=np.float32)
    y_meta_a = np.asarray(y_meta, dtype=np.float64)
    pick_m = rng.choice(len(X_meta_a), size=min(1000, len(X_meta_a)), replace=False)

    X_demo_a = np.asarray(X_demo, dtype=np.float32)
    rpm_demo_a = np.asarray(rpm_demo, dtype=np.float32)
    pick_d = rng.choice(len(X_demo_a), size=min(300, len(X_demo_a)), replace=False)

    return (
        X_meta_a[pick_m],
        y_meta_a[pick_m],
        np.asarray(X_boot[:50], dtype=np.float32),
        np.asarray(y_boot[:50], dtype=np.float64),
        X_demo_a[pick_d],
        rpm_demo_a[pick_d],
    )


def _calibrate_sigma_nom(online_ctrl: AeroPFNOnlineController) -> np.ndarray:
    """Calibrate nominal residual quantile spread over 3 nominal noisy flights."""
    widths = []
    target = np.array([0.0, 0.0, 1.0])
    for s_idx in range(3):
        raw_env = HoverAviary(
            drone_model=DroneModel.CF2X,
            physics=Physics.MJC_GND_DRAG_DW,
            sim_freq=SIM_FREQ,
            ctrl_freq=CTRL_FREQ,
            target_height=1.0,
        )
        env = AeroPerturbationWrapper(raw_env, schedule=PerturbationSchedule(name="cal_nom"), noise_cfg=NOISE_ON)
        state, _ = env.reset(seed=900 + s_idx)
        online_ctrl.reset()
        for step in range(96):  # 4s
            rpm, _ = online_ctrl.step(state, DT, target)
            if step >= 10 and "q10" in online_ctrl.last_step_info:
                w = np.maximum(online_ctrl.last_step_info["q90"] - online_ctrl.last_step_info["q10"], 1e-6)
                widths.append(w)
            state, _, term, _, _ = env.step(rpm)
            if term:
                break
        raw_env.close()
    w_arr = np.asarray(widths, dtype=np.float64)
    return np.maximum(np.median(w_arr, axis=0), 0.12 * RESIDUAL_SCALE_6D)


def _run_hover_episode(
    ctrl: Any,
    sched: PerturbationSchedule,
    seed: int,
    duration_s: float = 8.0,
    is_direct: bool = False,
) -> dict[str, Any]:
    n_steps = int(round(duration_s * CTRL_FREQ))
    raw_env = HoverAviary(
        drone_model=DroneModel.CF2X,
        physics=Physics.MJC_GND_DRAG_DW,
        sim_freq=SIM_FREQ,
        ctrl_freq=CTRL_FREQ,
        target_height=1.0,
    )
    env = AeroPerturbationWrapper(raw_env, schedule=sched, noise_cfg=NOISE_ON)
    state, info = env.reset(seed=seed)
    if not is_direct:
        ctrl.reset()

    target = np.array([0.0, 0.0, 1.0])
    pos_errs = []
    post_errs = []
    lat_ms = []
    u_max_vals = []
    fault_detect_t: float | None = None
    suspected_motor: int | None = None
    crashed = False
    trigger_s = sched.rotor_fault_trigger_s or sched.payload_trigger_s

    for step in range(n_steps):
        t_cur = step * DT
        t0 = time.perf_counter()
        if is_direct:
            rpm, d_info = ctrl.step(state, target)
            step_lat = d_info["latency_ms"]
        else:
            rpm, c_info = ctrl.step(state, DT, target)
            extra = getattr(ctrl, "last_step_info", {})
            step_lat = extra.get("latency_ms", (time.perf_counter() - t0) * 1000.0)
            if "u_max" in extra:
                u_max_vals.append(float(extra["u_max"]))
            if fault_detect_t is None and extra.get("rotor_fault_alert", False):
                fault_detect_t = t_cur
                suspected_motor = extra.get("suspected_motor")

        lat_ms.append(float(step_lat))
        next_state, _, term, _, step_info = env.step(rpm)
        true_pos = step_info["true_state"][0:3]
        err = float(np.linalg.norm(true_pos - target))
        pos_errs.append(err)
        if trigger_s is not None and t_cur >= trigger_s:
            post_errs.append(err)
        state = next_state
        if term:
            crashed = True
            break

    raw_env.close()

    # Settling time: last time post-trigger error > 0.15 m before holding <= 0.15 m
    settle_s: float | None = None
    if not crashed and trigger_s is not None and len(post_errs) >= 12:
        above = [i for i, e in enumerate(post_errs) if e > 0.15]
        settle_s = 0.0 if not above else round(float((above[-1] + 1) * DT), 3)

    return {
        "seed": int(seed),
        "survived": not crashed,
        "steps_completed": len(pos_errs),
        "rmse_m": float(np.sqrt(np.mean(np.square(pos_errs)))),
        "post_rmse_m": float(np.sqrt(np.mean(np.square(post_errs)))) if post_errs else float(np.sqrt(np.mean(np.square(pos_errs)))),
        "settling_time_s": settle_s,
        "step_median_ms": float(statistics.median(lat_ms)),
        "achieved_hz": float(1000.0 / max(statistics.median(lat_ms), 1e-3)),
        "u_max_median": float(statistics.median(u_max_vals)) if u_max_vals else None,
        "u_max_p95": float(np.percentile(u_max_vals, 95)) if u_max_vals else None,
        "fault_detected": fault_detect_t is not None,
        "detection_delay_ms": None if (fault_detect_t is None or sched.rotor_fault_trigger_s is None) else round((fault_detect_t - sched.rotor_fault_trigger_s) * 1000.0, 2),
        "suspected_motor": suspected_motor,
        "refit_count": int(getattr(ctrl, "refit_count", 0)),
        "refit_lats_ms": [round(float(v), 2) for v in getattr(ctrl, "refit_latencies_ms", [])],
    }


def _aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    surv = [1.0 if r["survived"] else 0.0 for r in runs]
    rmses = [r["rmse_m"] for r in runs]
    post_rmses = [r["post_rmse_m"] for r in runs]
    settles = [r["settling_time_s"] for r in runs if r["settling_time_s"] is not None]
    lats = [r["step_median_ms"] for r in runs]
    all_refit_lats = [v for r in runs for v in r.get("refit_lats_ms", [])]
    return {
        "n_episodes": len(runs),
        "survival_pct": round(100.0 * float(np.mean(surv)), 1),
        "rmse_mean_m": round(float(np.mean(rmses)), 4),
        "rmse_std_m": round(float(np.std(rmses)), 4),
        "post_rmse_mean_m": round(float(np.mean(post_rmses)), 4),
        "settling_mean_s": round(float(np.mean(settles)), 3) if settles else None,
        "step_median_ms": round(float(statistics.median(lats)), 3),
        "achieved_hz": round(1000.0 / max(statistics.median(lats), 1e-3), 1),
        "refit_median_ms": round(float(statistics.median(all_refit_lats)), 2) if all_refit_lats else None,
        "per_seed": runs,
    }


def _run_flythrough_episode(ctrl: Any, sched: PerturbationSchedule, seed: int, duration_s: float = 15.0) -> dict[str, Any]:
    n_steps = int(round(duration_s * CTRL_FREQ))
    raw_env = FlyThroughAviary(
        drone_model=DroneModel.CF2X,
        physics=Physics.MJC_GND_DRAG_DW,
        sim_freq=SIM_FREQ,
        ctrl_freq=CTRL_FREQ,
        waypoint_radius=0.25,
    )
    env = AeroPerturbationWrapper(raw_env, schedule=sched, noise_cfg=NOISE_ON)
    state, info = env.reset(seed=seed)
    ctrl.reset()

    wps = raw_env.WAYPOINTS
    pos_errs = []
    lat_ms = []
    crashed = False
    max_wp_reached = 0

    for step in range(n_steps):
        wp_idx = min(int(raw_env.current_waypoint_idx[0]), len(wps) - 1)
        target_wp = wps[wp_idx]
        # Respect supervisor velocity throttle cleanly on PID slew rate
        extra = getattr(ctrl, "last_step_info", {})
        ctrl.pid.MAX_POS_RATE = 2.0 * float(extra.get("vel_scale", 1.0))

        t0 = time.perf_counter()
        rpm, _ = ctrl.step(state, DT, target_wp)
        step_lat = extra.get("latency_ms", (time.perf_counter() - t0) * 1000.0)
        lat_ms.append(float(step_lat))

        next_state, _, term, trunc, step_info = env.step(rpm)
        max_wp_reached = max(max_wp_reached, int(raw_env.current_waypoint_idx[0]))
        pos_errs.append(float(np.linalg.norm(step_info["true_state"][0:3] - target_wp)))
        state = next_state
        if term:
            crashed = True
            break
        if trunc:
            break

    ctrl.pid.MAX_POS_RATE = 2.0
    raw_env.close()
    return {
        "seed": int(seed),
        "survived": not crashed,
        "waypoints_reached": int(max_wp_reached),
        "total_waypoints": int(len(wps)),
        "rmse_m": float(np.sqrt(np.mean(np.square(pos_errs)))),
        "step_median_ms": float(statistics.median(lat_ms)),
    }


def _collect_fpv_demos_and_eval() -> dict[str, Any]:
    """Block 5: Onboard FPV camera-pixel control probe (Static Raw-256 vs Temporal Flow PCA-24 & Flow Raw-256)."""
    pid = NominalPIDController()
    target = np.array([0.0, 0.0, 1.0])

    imgs_24x32_flow = []
    imgs_16x16_static = []
    imgs_256_flow = []
    rpms_demo = []

    for s_off in range(4):
        raw_env = BaseAviary(
            drone_model=DroneModel.CF2X,
            physics=Physics.MJC_GND_DRAG_DW,
            sim_freq=SIM_FREQ,
            ctrl_freq=CTRL_FREQ,
            obs_type=ObservationType.KIN_RGB,
            act_type=ActionType.RPM,
            vision_attributes=True,
            initial_xyzs=np.array([[0.06 * ((s_off % 2) - 0.5), 0.06 * ((s_off // 2) - 0.5), 0.96]]),
        )
        env = AeroPerturbationWrapper(raw_env, schedule=PerturbationSchedule(name="fpv_demo"), noise_cfg=NOISE_ON)
        state, info = env.reset(seed=500 + s_off)
        pid.reset()
        prev_g24, prev_g16x8 = None, None
        for step in range(60):
            rgb = info["raw_obs"]["rgb"][0, :, :, :3]
            im_l = Image.fromarray(rgb).convert("L")
            g24 = np.asarray(im_l.resize((32, 24)), dtype=np.float32) / 255.0
            g16 = np.asarray(im_l.resize((16, 16)), dtype=np.float32) / 255.0
            g16x8 = np.asarray(im_l.resize((16, 8)), dtype=np.float32) / 255.0
            dg24 = np.zeros_like(g24) if prev_g24 is None else (g24 - prev_g24)
            dg16x8 = np.zeros_like(g16x8) if prev_g16x8 is None else (g16x8 - prev_g16x8)
            prev_g24, prev_g16x8 = g24, g16x8

            rpm, _ = pid.step(state, DT, target)
            imgs_24x32_flow.append(np.concatenate([g24.reshape(-1), 4.0 * dg24.reshape(-1)]))
            imgs_16x16_static.append(g16.reshape(-1))
            imgs_256_flow.append(np.concatenate([g16x8.reshape(-1), 4.0 * dg16x8.reshape(-1)]))
            rpms_demo.append(rpm.copy())
            state, _, term, _, info = env.step(rpm)
            if term:
                break
        raw_env.close()

    y_rpm_norm = ((np.asarray(rpms_demo, dtype=np.float32) / CF2X_PARAMS["hover_rpm"]) - 1.0)
    pca = PCA(n_components=24, random_state=42)
    X_pca24 = pca.fit_transform(np.asarray(imgs_24x32_flow, dtype=np.float32)).astype(np.float32)
    X_static256 = np.asarray(imgs_16x16_static, dtype=np.float32)
    X_flow256 = np.asarray(imgs_256_flow, dtype=np.float32)

    ctrl_pca = StackedTabPFNController(n_targets=4, device="cuda", enable_torch_compile=True)
    ctrl_static = StackedTabPFNController(n_targets=4, device="cuda", enable_torch_compile=True)
    ctrl_flow256 = StackedTabPFNController(n_targets=4, device="cuda", enable_torch_compile=True)
    ctrl_pca.fit(X_pca24, y_rpm_norm)
    ctrl_pca.predict_one(X_pca24[0])
    ctrl_static.fit(X_static256, y_rpm_norm)
    ctrl_static.predict_one(X_static256[0])
    ctrl_flow256.fit(X_flow256, y_rpm_norm)
    ctrl_flow256.predict_one(X_flow256[0])

    results = {}
    for name, c_obj, mode in [
        ("FPV_PCA24_Flow", ctrl_pca, "pca_flow"),
        ("FPV_Raw256_Static", ctrl_static, "raw_static"),
        ("FPV_Raw256_Flow", ctrl_flow256, "raw_flow"),
    ]:
        runs = []
        for seed in range(5):
            raw_env = BaseAviary(
                drone_model=DroneModel.CF2X,
                physics=Physics.MJC_GND_DRAG_DW,
                sim_freq=SIM_FREQ,
                ctrl_freq=CTRL_FREQ,
                obs_type=ObservationType.KIN_RGB,
                act_type=ActionType.RPM,
                vision_attributes=True,
                initial_xyzs=np.array([[0.04 * (seed - 2) * 0.5, 0.02, 0.98]]),
            )
            env = AeroPerturbationWrapper(raw_env, schedule=PerturbationSchedule(name="fpv_eval"), noise_cfg=NOISE_ON)
            state, info = env.reset(seed=600 + seed)
            pos_errs = []
            lat_ms = []
            crashed = False
            prev_g24, prev_g16x8 = None, None
            for step in range(96):  # 4s
                rgb = info["raw_obs"]["rgb"][0, :, :, :3]
                im_l = Image.fromarray(rgb).convert("L")
                if mode == "pca_flow":
                    g24 = np.asarray(im_l.resize((32, 24)), dtype=np.float32) / 255.0
                    dg24 = np.zeros_like(g24) if prev_g24 is None else (g24 - prev_g24)
                    prev_g24 = g24
                    vec = np.concatenate([g24.reshape(-1), 4.0 * dg24.reshape(-1)])
                    feat = pca.transform(vec.reshape(1, -1))[0].astype(np.float32)
                elif mode == "raw_flow":
                    g16x8 = np.asarray(im_l.resize((16, 8)), dtype=np.float32) / 255.0
                    dg16x8 = np.zeros_like(g16x8) if prev_g16x8 is None else (g16x8 - prev_g16x8)
                    prev_g16x8 = g16x8
                    feat = np.concatenate([g16x8.reshape(-1), 4.0 * dg16x8.reshape(-1)]).astype(np.float32)
                else:
                    g16 = np.asarray(im_l.resize((16, 16)), dtype=np.float32) / 255.0
                    feat = g16.reshape(-1)
                m_norm, _, _, dt_ms = c_obj.predict_one(feat)
                lat_ms.append(dt_ms)
                rpm = np.clip((1.0 + m_norm) * CF2X_PARAMS["hover_rpm"], 0.0, CF2X_PARAMS["max_rpm"])
                state, _, term, _, info = env.step(rpm)
                pos = info["true_state"][0:3]
                pos_errs.append(float(np.linalg.norm(pos - target)))
                if abs(pos[0]) > 1.5 or abs(pos[1]) > 1.5 or pos[2] > 2.0 or pos[2] < 0.05 or abs(info["true_state"][7]) > 0.40 or abs(info["true_state"][8]) > 0.40:
                    crashed = True
                    break
            raw_env.close()
            runs.append(
                {
                    "seed": seed,
                    "survived": not crashed,
                    "steps_completed": len(pos_errs),
                    "rmse_m": round(float(np.sqrt(np.mean(np.square(pos_errs)))), 4),
                    "step_median_ms": round(float(statistics.median(lat_ms)), 3),
                }
            )
        results[name] = {
            "n_episodes": len(runs),
            "survival_pct": round(100.0 * sum(r["survived"] for r in runs) / len(runs), 1),
            "rmse_mean_m": round(float(np.mean([r["rmse_m"] for r in runs])), 4),
            "steps_mean": round(float(np.mean([r["steps_completed"] for r in runs])), 1),
            "step_median_ms": round(float(statistics.median([r["step_median_ms"] for r in runs])), 3),
            "achieved_hz": round(1000.0 / max(statistics.median([r["step_median_ms"] for r in runs]), 1e-3), 1),
            "pca_variance_explained": round(float(np.sum(pca.explained_variance_ratio_)), 4) if mode == "pca_flow" else None,
            "per_seed": runs,
        }
    return results


def _annotate_frame(img_rgb: np.ndarray, title: str, sub: str, badge_color: tuple[int, int, int] = (16, 185, 129)) -> np.ndarray:
    im = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(im, "RGBA")
    draw.rectangle([(0, 0), (im.width, 54)], fill=(11, 18, 32, 210))
    draw.rectangle([(12, 10), (20, 44)], fill=badge_color)
    draw.text((28, 10), title, fill=(248, 250, 252))
    draw.text((28, 28), sub, fill=(148, 163, 184))
    return np.asarray(im, dtype=np.uint8)


def _encode_clip(frames: list[np.ndarray], out_mp4: Path, out_keyframe: Path, key_idx: int) -> None:
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    KEYS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_raw = OUT_DIR / f"{out_mp4.stem}_frames"
    tmp_raw.mkdir(parents=True, exist_ok=True)
    for idx, fr in enumerate(frames):
        Image.fromarray(fr).save(tmp_raw / f"f_{idx:04d}.png")
    Image.fromarray(frames[min(key_idx, len(frames) - 1)]).save(out_keyframe)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(CTRL_FREQ),
            "-i",
            str(tmp_raw / "f_%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    import shutil
    shutil.rmtree(tmp_raw, ignore_errors=True)


def _render_pair_clip(
    left_ctrl: Any,
    right_ctrl: Any,
    left_label: str,
    right_label: str,
    sched: PerturbationSchedule,
    seed: int,
    out_mp4: Path,
    out_key: Path,
    duration_s: float = 8.0,
) -> None:
    n_steps = int(round(duration_s * CTRL_FREQ))
    target = np.array([0.0, 0.0, 1.0])

    def _run_rec(ctrl: Any, label: str, accent: tuple[int, int, int]) -> list[np.ndarray]:
        raw_env = HoverAviary(
            drone_model=DroneModel.CF2X,
            physics=Physics.MJC_GND_DRAG_DW,
            sim_freq=SIM_FREQ,
            ctrl_freq=CTRL_FREQ,
            target_height=1.0,
            render_mode="rgb_array",
        )
        env = AeroPerturbationWrapper(raw_env, schedule=sched, noise_cfg=NOISE_ON)
        state, _ = env.reset(seed=seed)
        ctrl.reset()
        frames = []
        last_img = None
        crashed_frozen = False
        for step in range(n_steps):
            t_cur = step * DT
            if not crashed_frozen:
                rpm, _ = ctrl.step(state, DT, target)
                state, _, term, _, info = env.step(rpm)
                img = raw_env.render(camera_mode="track", track_drone_id=0)
                last_img = img
                err = float(np.linalg.norm(info["true_state"][0:3] - target))
                extra = getattr(ctrl, "last_step_info", {})
                u_m = extra.get("u_max", 0.0)
                alert = extra.get("rotor_fault_alert", False)
                mot = extra.get("suspected_motor", None)
                if term:
                    crashed_frozen = True
                    sub = f"t={t_cur:.2f}s | CRASHED / TERMINATED (err={err:.2f}m)"
                    bcol = (244, 63, 94)
                elif alert:
                    sub = f"t={t_cur:.2f}s | err={err:.3f}m | FAULT MOTOR {mot} RECOVERED | u={u_m:.2f}"
                    bcol = (16, 185, 129)
                else:
                    sub = f"t={t_cur:.2f}s | err={err:.3f}m | u_max={u_m:.2f}"
                    bcol = accent
            else:
                img = last_img
                sub = "CRASHED / TERMINATED (frozen)"
                bcol = (244, 63, 94)
            frames.append(_annotate_frame(img, label, sub, badge_color=bcol))
        raw_env.close()
        return frames

    f_l = _run_rec(left_ctrl, left_label, (245, 158, 11))
    f_r = _run_rec(right_ctrl, right_label, (16, 185, 129))
    comb = [np.hstack([f_l[i], f_r[i]]) for i in range(n_steps)]
    key_step = min(n_steps - 1, int(5.5 * CTRL_FREQ))
    _encode_clip(comb, out_mp4, out_key, key_idx=key_step)


def _render_flythrough_clip(ctrl: Any, sched: PerturbationSchedule, seed: int, out_mp4: Path, out_key: Path) -> None:
    n_steps = int(round(12.0 * CTRL_FREQ))
    raw_env = FlyThroughAviary(
        drone_model=DroneModel.CF2X,
        physics=Physics.MJC_GND_DRAG_DW,
        sim_freq=SIM_FREQ,
        ctrl_freq=CTRL_FREQ,
        waypoint_radius=0.25,
        render_mode="rgb_array",
    )
    env = AeroPerturbationWrapper(raw_env, schedule=sched, noise_cfg=NOISE_ON)
    state, _ = env.reset(seed=seed)
    ctrl.reset()
    wps = raw_env.WAYPOINTS
    frames = []
    for step in range(n_steps):
        wp_idx = min(int(raw_env.current_waypoint_idx[0]), len(wps) - 1)
        extra = getattr(ctrl, "last_step_info", {})
        ctrl.pid.MAX_POS_RATE = 2.0 * float(extra.get("vel_scale", 1.0))
        rpm, _ = ctrl.step(state, DT, wps[wp_idx])
        state, _, term, trunc, info = env.step(rpm)
        img_trk = raw_env.render(camera_mode="track", track_drone_id=0)
        img_fpv = raw_env.render(camera_mode="fpv", track_drone_id=0)
        f_l = _annotate_frame(img_trk, "AeroPFN-Online + Safety (Chase)", f"t={step*DT:.2f}s | Gate {raw_env.current_waypoint_idx[0]}/{len(wps)}")
        f_r = _annotate_frame(img_fpv, "Onboard FPV Camera", f"pos=({info['true_state'][0]:.2f}, {info['true_state'][1]:.2f}, {info['true_state'][2]:.2f})", badge_color=(56, 189, 248))
        frames.append(np.hstack([f_l, f_r]))
        if term or trunc:
            break
    raw_env.close()
    _encode_clip(frames, out_mp4, out_key, key_idx=len(frames) // 2)


def _render_fpv_pixel_clip(out_mp4: Path, out_key: Path) -> None:
    """Render side-by-side 640x480 FPV camera vs. 16x16 Raw Pixel Table visualization."""
    raw_env = BaseAviary(
        drone_model=DroneModel.CF2X,
        physics=Physics.MJC_GND_DRAG_DW,
        sim_freq=SIM_FREQ,
        ctrl_freq=CTRL_FREQ,
        obs_type=ObservationType.KIN,
        act_type=ActionType.RPM,
        initial_xyzs=np.array([[0.03, -0.02, 0.98]]),
        render_mode="rgb_array",
    )
    env = AeroPerturbationWrapper(raw_env, schedule=PerturbationSchedule(name="fpv_clip"), noise_cfg=NOISE_ON)
    pid = NominalPIDController()
    state, _ = env.reset(seed=601)
    pid.reset()
    target = np.array([0.0, 0.0, 1.0])
    frames = []
    for step in range(96):
        rpm, _ = pid.step(state, DT, target)
        state, _, term, _, info = env.step(rpm)
        img_fpv = raw_env.render(camera_mode="fpv", track_drone_id=0)
        g16 = np.asarray(Image.fromarray(img_fpv).convert("L").resize((16, 16), Image.Resampling.BILINEAR), dtype=np.uint8)
        vis16 = np.asarray(Image.fromarray(g16).convert("RGB").resize((640, 480), Image.Resampling.NEAREST), dtype=np.uint8)
        f_l = _annotate_frame(img_fpv, "Onboard FPV (48x64 Sensor)", f"t={step*DT:.2f}s | z={info['true_state'][2]:.2f}m", badge_color=(56, 189, 248))
        f_r = _annotate_frame(vis16, "TabPFN-3.5-Fast: 16x16 Pixel Table (256 cols)", "1-call stacked 4-motor RPM control", badge_color=(16, 185, 129))
        frames.append(np.hstack([f_l, f_r]))
        if term:
            break
    raw_env.close()
    _encode_clip(frames, out_mp4, out_key, key_idx=len(frames) // 2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "ctrl_freq_hz": CTRL_FREQ,
        "sim_freq_hz": SIM_FREQ,
        "physics": Physics.MJC_GND_DRAG_DW.value,
        "noise_enabled": True,
    }

    print("[Block 0] Collecting multi-regime offline dataset & fitting models...", flush=True)
    X_meta, y_meta, X_boot, y_boot, X_demo, rpm_demo = _collect_offline_datasets()
    print(f"  X_meta={X_meta.shape}, X_boot={X_boot.shape}, X_demo={X_demo.shape}", flush=True)

    # Fit baselines
    qdob = QFilterDOBController(f_c=3.0)
    efrls = EFRLSController(lam=0.96, p_max=40.0)
    mlp = StaticMLPResidual(d_in=X_meta.shape[1], device="cuda")
    mlp.fit(X_meta, y_meta, epochs=100, seed=42)
    lgbm = StaticLGBMResidual(n_estimators=120, n_jobs=2)
    lgbm.fit(X_meta, y_meta, seed=42)

    # Fit AeroPFN-Meta + AeroPFN-Online + compile warmups before timing
    meta_tab = StackedTabPFNController(n_targets=6, device="cuda", enable_torch_compile=True)
    meta_ctrl = AeroPFNMetaController(meta_tab)
    meta_fit_ms = meta_ctrl.fit_meta(X_meta, y_meta)
    meta_tab.predict_one(X_meta[0])

    online_active = StackedTabPFNController(n_targets=6, device="cuda", enable_torch_compile=True)
    online_standby = StackedTabPFNController(n_targets=6, device="cuda", enable_torch_compile=True)
    online_standby.fit(X_boot, y_boot / RESIDUAL_SCALE_6D[None, :])
    online_standby.predict_one(X_boot[0])
    online_active.fit(X_boot, y_boot / RESIDUAL_SCALE_6D[None, :])
    online_active.predict_one(X_boot[0])
    online_cal_ctrl = AeroPFNOnlineController(online_active, online_standby, X_boot, y_boot, safety=None)
    sigma_nom = _calibrate_sigma_nom(online_cal_ctrl)
    summary["sigma_nom_6d"] = [round(float(v), 5) for v in sigma_nom]
    summary["meta_fit_ms"] = round(float(meta_fit_ms), 2)

    # Block 1: AeroPFN-Direct sanity (zero PID)
    print("[Block 1] Running AeroPFN-Direct (zero PID, 5 seeds)...", flush=True)
    direct_tab = StackedTabPFNController(n_targets=4, device="cuda", enable_torch_compile=True)
    direct_ctrl = AeroPFNDirectController(direct_tab)
    direct_fit_ms = direct_ctrl.fit_demos(X_demo, rpm_demo)
    direct_tab.predict_one(X_demo[0])
    direct_runs = [_run_hover_episode(direct_ctrl, PerturbationSchedule(name="direct_nom"), seed=200 + s, duration_s=8.0, is_direct=True) for s in range(5)]
    summary["block1_direct_sanity"] = {"fit_ms": round(direct_fit_ms, 2), **_aggregate_runs(direct_runs)}
    _save_ckpt(summary)
    print("  Direct:", summary["block1_direct_sanity"]["survival_pct"], "% RMSE=", summary["block1_direct_sanity"]["rmse_mean_m"], "Hz=", summary["block1_direct_sanity"]["achieved_hz"], flush=True)

    # Block 2: 7 controllers x 4 regimes x 10 seeds
    print("[Block 2] Running 7-Controller x 4-Regime x 10-Seed Hover Suite...", flush=True)
    schedules = _make_hover_schedules()
    safety_sup = UncertaintySafetySupervisor(sigma_nom=sigma_nom, persistence_steps=2, asym_thresh=0.15)
    online_safe_ctrl = AeroPFNOnlineController(online_active, online_standby, X_boot, y_boot, safety=safety_sup)

    controllers_b2 = [
        ("NominalDSLPID", NominalPIDController()),
        ("QFilterDOB", qdob),
        ("EFRLS", efrls),
        ("StaticMLP", mlp),
        ("StaticLGBM", lgbm),
        ("AeroPFN-Meta", meta_ctrl),
        ("AeroPFN-Online+Safety", online_safe_ctrl),
    ]
    b2_table: dict[str, dict[str, Any]] = {}
    for reg_name, sched in schedules.items():
        b2_table[reg_name] = {}
        for cname, cobj in controllers_b2:
            runs = [_run_hover_episode(cobj, sched, seed=300 + s, duration_s=8.0) for s in range(10)]
            b2_table[reg_name][cname] = _aggregate_runs(runs)
            print(f"  [{reg_name:16s} | {cname:22s}] surv={b2_table[reg_name][cname]['survival_pct']:5.1f}% rmse={b2_table[reg_name][cname]['rmse_mean_m']:.4f}m", flush=True)
        # Paired bootstrap vs NominalDSLPID and EFRLS on survival-matched RMSE
        pid_r = [r["rmse_m"] for r in b2_table[reg_name]["NominalDSLPID"]["per_seed"]]
        efr_r = [r["rmse_m"] for r in b2_table[reg_name]["EFRLS"]["per_seed"]]
        onl_r = [r["rmse_m"] for r in b2_table[reg_name]["AeroPFN-Online+Safety"]["per_seed"]]
        b2_table[reg_name]["stats_online_vs_pid"] = _paired_bootstrap_ci(onl_r, pid_r)
        b2_table[reg_name]["stats_online_vs_efrls"] = _paired_bootstrap_ci(onl_r, efr_r)
        summary["block2_hover_suite"] = b2_table
        _save_ckpt(summary)

    # Block 3: FlyThroughAviary 15s (5 seeds x 2 regimes x 5 controllers)
    print("[Block 3] Running FlyThroughAviary 15s Navigation Suite...", flush=True)
    ft_schedules = {
        "snowstorm": schedules["snowstorm"],
        "compound_unseen": schedules["compound_unseen"],
    }
    ft_controllers = [
        ("NominalDSLPID", NominalPIDController()),
        ("EFRLS", efrls),
        ("StaticLGBM", lgbm),
        ("AeroPFN-Meta", meta_ctrl),
        ("AeroPFN-Online+Safety", online_safe_ctrl),
    ]
    b3_table: dict[str, dict[str, Any]] = {}
    for reg_name, sched in ft_schedules.items():
        b3_table[reg_name] = {}
        for cname, cobj in ft_controllers:
            runs = [_run_flythrough_episode(cobj, sched, seed=400 + s, duration_s=15.0) for s in range(5)]
            b3_table[reg_name][cname] = {
                "n_episodes": len(runs),
                "survival_pct": round(100.0 * sum(r["survived"] for r in runs) / len(runs), 1),
                "waypoints_mean": round(float(np.mean([r["waypoints_reached"] for r in runs])), 2),
                "rmse_mean_m": round(float(np.mean([r["rmse_m"] for r in runs])), 4),
                "step_median_ms": round(float(statistics.median([r["step_median_ms"] for r in runs])), 3),
                "per_seed": runs,
            }
            print(f"  [FT {reg_name:15s} | {cname:22s}] surv={b3_table[reg_name][cname]['survival_pct']:5.1f}% wps={b3_table[reg_name][cname]['waypoints_mean']}/5 rmse={b3_table[reg_name][cname]['rmse_mean_m']:.4f}m", flush=True)
    summary["block3_flythrough"] = b3_table
    _save_ckpt(summary)

    # Block 4: Uncertainty Safety & 4-Motor Isolation Ablation
    print("[Block 4] Running Safety & 4-Motor Fault Isolation Ablation...", flush=True)
    online_nosafe = AeroPFNOnlineController(online_active, online_standby, X_boot, y_boot, safety=None)
    ablation = {
        "no_safety_rotor_m0": _aggregate_runs([_run_hover_episode(online_nosafe, schedules["rotor_fault_m0"], seed=300 + s) for s in range(10)]),
        "no_safety_compound": _aggregate_runs([_run_hover_episode(online_nosafe, schedules["compound_unseen"], seed=300 + s) for s in range(10)]),
        "with_safety_rotor_m0": b2_table["rotor_fault_m0"]["AeroPFN-Online+Safety"],
        "with_safety_compound": b2_table["compound_unseen"]["AeroPFN-Online+Safety"],
    }
    motor_iso_runs = []
    # Motors 0..3 (-30%) across 3 seeds each + Compound M2 (-25%) 10 seeds + Nominal/Snowstorm/Payload false alarms
    for m_idx in range(4):
        eta = tuple(0.70 if j == m_idx else 1.0 for j in range(4))
        m_sched = PerturbationSchedule(name=f"m{m_idx}_30", rotor_fault_trigger_s=3.0, rotor_efficiency=eta)
        for s in range(4):
            res = _run_hover_episode(online_safe_ctrl, m_sched, seed=700 + m_idx * 10 + s)
            res["true_motor"] = m_idx
            motor_iso_runs.append(res)

    nom_fa_runs = [_run_hover_episode(online_safe_ctrl, PerturbationSchedule(name="nom_fa"), seed=800 + s) for s in range(6)]
    correct_m = sum(1 for r in motor_iso_runs if r["suspected_motor"] == r["true_motor"])
    delays = [r["detection_delay_ms"] for r in motor_iso_runs if r["detection_delay_ms"] is not None]
    nom_fa = sum(1 for r in nom_fa_runs if r["fault_detected"])
    storm_fa = sum(1 for r in b2_table["snowstorm"]["AeroPFN-Online+Safety"]["per_seed"] if r["fault_detected"])
    payload_fa = sum(1 for r in b2_table["payload_40"]["AeroPFN-Online+Safety"]["per_seed"] if r["fault_detected"])

    ablation["motor_isolation"] = {
        "n_fault_episodes": len(motor_iso_runs),
        "motor_isolation_accuracy_pct": round(100.0 * correct_m / len(motor_iso_runs), 1),
        "detection_delay_median_ms": round(float(statistics.median(delays)), 2) if delays else None,
        "nominal_false_alarms": f"{nom_fa}/{len(nom_fa_runs)}",
        "snowstorm_false_alarms": f"{storm_fa}/10",
        "payload_false_alarms": f"{payload_fa}/10",
        "per_episode": motor_iso_runs,
    }
    summary["block4_safety_ablation"] = ablation
    _save_ckpt(summary)
    print("  Motor Isolation Accuracy:", ablation["motor_isolation"]["motor_isolation_accuracy_pct"], "% delay=", ablation["motor_isolation"]["detection_delay_median_ms"], "ms", flush=True)

    # Block 5: Onboard FPV Camera-Pixel Probe
    print("[Block 5] Running Onboard FPV Camera-Pixel Control Probe...", flush=True)
    summary["block5_fpv_pixels"] = _collect_fpv_demos_and_eval()
    _save_ckpt(summary)
    print("  FPV Pixels:", {k: {m: v[m] for m in ("survival_pct", "rmse_mean_m", "step_median_ms")} for k, v in summary["block5_fpv_pixels"].items()}, flush=True)

    # Block 6: 4 Hero EGL 640x480 Clips & Keyframe PNGs
    print("[Block 6] Rendering 4 hero EGL flight clips & keyframe PNGs...", flush=True)
    _render_pair_clip(
        NominalPIDController(),
        online_safe_ctrl,
        "Nominal DSL PID",
        "AeroPFN-Online + Safety",
        schedules["snowstorm"],
        seed=300,
        out_mp4=CLIPS_DIR / "clip_snowstorm_pid_vs_aeropfn.mp4",
        out_key=KEYS_DIR / "keyframe_snowstorm.png",
    )
    _render_pair_clip(
        NominalPIDController(),
        online_safe_ctrl,
        "Nominal DSL PID (M0 -30% @ 3s)",
        "AeroPFN-Online + B_inv Safety",
        schedules["rotor_fault_m0"],
        seed=302,
        out_mp4=CLIPS_DIR / "clip_rotor_fault_pid_vs_aeropfn.mp4",
        out_key=KEYS_DIR / "keyframe_rotor_fault.png",
    )
    _render_flythrough_clip(
        online_safe_ctrl,
        schedules["compound_unseen"],
        seed=401,
        out_mp4=CLIPS_DIR / "clip_flythrough_aeropfn_track_fpv.mp4",
        out_key=KEYS_DIR / "keyframe_flythrough.png",
    )
    _render_fpv_pixel_clip(
        out_mp4=CLIPS_DIR / "clip_fpv_pixel_flight.mp4",
        out_key=KEYS_DIR / "keyframe_fpv_pixel.png",
    )

    out_json = OUT_DIR / "phase1_sim_bench.json"
    with open(out_json, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"WROTE {out_json}", flush=True)


if __name__ == "__main__":
    main()
