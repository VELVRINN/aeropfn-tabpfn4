"""Phase 0 Colab T4 Verification: MuJoCo-drones-gym physics/EGL + TabPFN-3.5-Fast roofline.

Runs strictly inside Colab T4 (MUJOCO_GL=egl) and writes:
  - /content/phase0_t4_probe.json
  - /content/smoke_track.png
  - /content/smoke_fpv.png
"""

from __future__ import annotations

import inspect
import json
import os
import statistics
import time
from typing import Any

import mujoco
import numpy as np
import torch
from PIL import Image


def _inspect_mujoco_drones() -> dict[str, Any]:
    from multi_drone_mujoco.control.dsl_pid_control import DSLPIDControl
    from multi_drone_mujoco.control.pid_control import PIDControl
    from multi_drone_mujoco.envs.base_aviary import BaseAviary
    from multi_drone_mujoco.envs.fly_through_aviary import FlyThroughAviary
    from multi_drone_mujoco.envs.hover_aviary import HoverAviary
    from multi_drone_mujoco.utils.enums import ActionType, DroneModel, ObservationType, Physics
    from multi_drone_mujoco.wrappers.wind import WindConfig, WindModel

    apis = {
        "WindConfig_annotations": {k: str(v) for k, v in WindConfig.__annotations__.items()},
        "WindModel_values": [m.value for m in WindModel],
        "BaseAviary_init": str(inspect.signature(BaseAviary.__init__)),
        "HoverAviary_init": str(inspect.signature(HoverAviary.__init__)),
        "FlyThroughAviary_init": str(inspect.signature(FlyThroughAviary.__init__)),
        "DSLPIDControl_init": str(inspect.signature(DSLPIDControl.__init__)),
        "DSLPIDControl_computeControl": str(inspect.signature(DSLPIDControl.computeControl)),
    }

    # Verify thrust balance on HoverAviary & CF2X mixer signs
    env_h = HoverAviary(drone_model=DroneModel.CF2X, physics=Physics.MJC, sim_freq=240, ctrl_freq=48)
    env_h.reset(seed=42)
    hover_balance_err = float(abs(4.0 * env_h.KF * (env_h.HOVER_RPM ** 2) - env_h.M * env_h.G))
    assert hover_balance_err < 1e-4, f"Hover thrust balance mismatch: {hover_balance_err}"

    # Verify state-preserving mj_setConst() (+40% mass mid-flight -> qpos diff < 1e-9)
    ctrl = DSLPIDControl(env_h)
    rpm_hover = np.full((1, 4), env_h.HOVER_RPM, dtype=np.float32)
    for _ in range(25):
        # Normalized [-1, 1] action for HoverAviary(ActionType.RPM): 0.0 -> HOVER_RPM
        env_h.step(np.zeros((1, 4), dtype=np.float32))
    qpos_before = env_h.data.qpos.copy()
    body_id = mujoco.mj_name2id(env_h.model, mujoco.mjtObj.mjOBJ_BODY, "drone0")
    orig_mass = float(env_h.model.body_mass[body_id])
    env_h.model.body_mass[body_id] = orig_mass * 1.40
    mujoco.mj_setConst(env_h.model, env_h.data)
    qpos_diff = float(np.max(np.abs(env_h.data.qpos - qpos_before)))
    assert qpos_diff < 1e-9, f"mj_setConst teleported qpos by {qpos_diff}"
    env_h.close()

    # Verify headless EGL 480x640 rendering on BaseAviary(KIN, vision_attributes=True, render_mode="rgb_array")
    env_vis = BaseAviary(
        num_drones=1,
        drone_model=DroneModel.CF2X,
        physics=Physics.MJC,
        sim_freq=240,
        ctrl_freq=48,
        obs_type=ObservationType.KIN,
        act_type=ActionType.RPM,
        vision_attributes=True,
        initial_xyzs=np.array([[0.0, 0.0, 0.5]]),
        render_mode="rgb_array",
    )
    ctrl_vis = DSLPIDControl(env_vis)
    env_vis.reset(seed=42)
    target = np.array([0.0, 0.0, 1.0])
    for _ in range(48):
        rpm, _, _ = ctrl_vis.computeControl(
            env_vis.CTRL_TIMESTEP, env_vis.pos[0], env_vis.quat[0], env_vis.vel[0], env_vis.ang_v[0], target
        )
        env_vis.step(rpm.flatten())

    img_track = env_vis.render(camera_mode="track")
    img_fpv = env_vis.render(camera_mode="fpv")

    assert isinstance(img_track, np.ndarray) and img_track.ndim == 3 and img_track.shape[2] == 3
    assert float(img_track.std()) > 1.0, "Empty track render"
    assert isinstance(img_fpv, np.ndarray) and img_fpv.ndim == 3 and img_fpv.shape[2] == 3
    assert float(img_fpv.std()) > 1.0, "Empty fpv render"

    Image.fromarray(img_track).save("/content/smoke_track.png")
    Image.fromarray(img_fpv).save("/content/smoke_fpv.png")
    env_vis.close()

    # Also verify ObservationType.KIN_RGB returns valid onboard obs["rgb"] tensor
    env_rgb = BaseAviary(
        num_drones=1,
        drone_model=DroneModel.CF2X,
        physics=Physics.MJC,
        sim_freq=240,
        ctrl_freq=48,
        obs_type=ObservationType.KIN_RGB,
        act_type=ActionType.RPM,
        vision_attributes=True,
        initial_xyzs=np.array([[0.0, 0.0, 0.5]]),
        render_mode="rgb_array",
    )
    obs_rgb_dict, _ = env_rgb.reset(seed=42)
    obs_rgb = obs_rgb_dict["rgb"]
    assert isinstance(obs_rgb, np.ndarray) and obs_rgb.ndim == 4 and obs_rgb.shape[0] == 1 and obs_rgb.shape[3] in (3, 4)
    assert float(obs_rgb.std()) > 1.0, "Empty obs['rgb']"
    env_rgb.close()

    # Record exact CF2X torque mixer source from pid_control & base_aviary
    pid_mixer_src = inspect.getsource(PIDControl._thrustTorquesToRPM)
    phy_src = inspect.getsource(BaseAviary._physics)

    return {
        "apis": apis,
        "physics_assertions": {
            "cf2x_mass_kg": float(orig_mass),
            "cf2x_kf": float(env_h.KF),
            "cf2x_km": float(env_h.KM),
            "cf2x_arm_l": float(env_h.L),
            "cf2x_hover_rpm": float(env_h.HOVER_RPM),
            "hover_thrust_balance_abs_err": hover_balance_err,
            "hover_balance_passed": hover_balance_err < 1e-4,
            "payload_mass_plus40_qpos_max_diff": qpos_diff,
            "payload_setconst_passed": qpos_diff < 1e-9,
        },
        "egl_smoke_render": {
            "track_shape": list(img_track.shape),
            "track_std": round(float(img_track.std()), 3),
            "fpv_render_shape": list(img_fpv.shape),
            "fpv_render_std": round(float(img_fpv.std()), 3),
            "obs_rgb_shape": list(obs_rgb.shape),
            "obs_rgb_std": round(float(obs_rgb.std()), 3),
        },
        "cf2x_mixer_source": pid_mixer_src,
        "base_aviary_physics_source": phy_src,
    }


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _bench_stacked_step(
    n_rows: int,
    *,
    p_feat: int = 16,
    enable_torch_compile: bool = False,
    n_warmup: int = 4,
    n_iters: int = 20,
) -> dict[str, Any]:
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    rng = np.random.default_rng(100 + n_rows)
    X_tr = rng.normal(size=(n_rows, p_feat + 1)).astype(np.float32)
    X_tr[:, -1] = np.arange(n_rows) % 6  # target_dim_id 0..5
    y_tr = rng.normal(size=n_rows).astype(np.float32)
    X_step = rng.normal(size=(6, p_feat + 1)).astype(np.float32)
    X_step[:, -1] = np.arange(6, dtype=np.float32)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    reg = TabPFNRegressor.create_default_for_version(
        ModelVersion.V3_5_FAST,
        device="cuda" if torch.cuda.is_available() else "cpu",
        n_estimators=1,
        fit_mode="fit_with_cache",
        inference_precision="autocast",
        kv_cache_precision="int8",
        memory_saving_mode=False,
        enable_torch_compile=enable_torch_compile,
    )
    reg.fit(X_tr, y_tr)
    _sync()
    fit_ms = (time.perf_counter() - t0) * 1000.0

    # Check output_type="main" + quantiles=[0.1, 0.5, 0.9]
    latencies_ms: list[float] = []
    out_shape_note = None
    for i in range(n_warmup + n_iters):
        _sync()
        ts = time.perf_counter()
        out = reg.predict(X_step, output_type="main", quantiles=[0.1, 0.5, 0.9])
        _sync()
        dt_ms = (time.perf_counter() - ts) * 1000.0
        if out_shape_note is None:
            if isinstance(out, dict):
                out_shape_note = {k: list(np.asarray(v).shape) for k, v in out.items() if k in {"mean", "median", "quantiles"}}
            else:
                out_shape_note = str(type(out))
        if i >= n_warmup:
            latencies_ms.append(dt_ms)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    )
    lat_sorted = sorted(latencies_ms)
    p95_idx = min(len(lat_sorted) - 1, int(round(0.95 * (len(lat_sorted) - 1))))
    return {
        "n_rows": n_rows,
        "enable_torch_compile": enable_torch_compile,
        "fit_ms": round(fit_ms, 2),
        "step_median_ms": round(float(statistics.median(lat_sorted)), 3),
        "step_p95_ms": round(float(lat_sorted[p95_idx]), 3),
        "step_min_ms": round(float(lat_sorted[0]), 3),
        "peak_vram_mb": peak_vram_mb,
        "output_type_main_shapes": out_shape_note,
    }


def _bench_refit_mode(n_rows: int, fit_mode: str, *, p_feat: int = 16, n_repeats: int = 5) -> dict[str, Any]:
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    rng = np.random.default_rng(300 + n_rows)
    X_tr = rng.normal(size=(n_rows, p_feat + 1)).astype(np.float32)
    X_tr[:, -1] = np.arange(n_rows) % 6
    y_tr = rng.normal(size=n_rows).astype(np.float32)
    X_step = rng.normal(size=(6, p_feat + 1)).astype(np.float32)
    X_step[:, -1] = np.arange(6, dtype=np.float32)

    reg = TabPFNRegressor.create_default_for_version(
        ModelVersion.V3_5_FAST,
        device="cuda" if torch.cuda.is_available() else "cpu",
        n_estimators=1,
        fit_mode=fit_mode,
        inference_precision="autocast",
        kv_cache_precision="int8" if fit_mode == "fit_with_cache" else None,
        memory_saving_mode=False,
    )
    # 1 warmup fit+predict before timing
    reg.fit(X_tr, y_tr)
    reg.predict(X_step, output_type="main", quantiles=[0.1, 0.5, 0.9])
    _sync()

    fit_times, step_times = [], []
    for _ in range(n_repeats):
        _sync()
        t0 = time.perf_counter()
        reg.fit(X_tr, y_tr)
        _sync()
        fit_times.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        reg.predict(X_step, output_type="main", quantiles=[0.1, 0.5, 0.9])
        _sync()
        step_times.append((time.perf_counter() - t1) * 1000.0)

    return {
        "n_rows": n_rows,
        "k_timesteps": n_rows // 6,
        "fit_mode": fit_mode,
        "refit_median_ms": round(float(statistics.median(fit_times)), 2),
        "step_median_ms": round(float(statistics.median(step_times)), 2),
    }


def _bench_native_multitarget(n_timesteps: int, *, p_feat: int = 16, n_warmup: int = 3, n_iters: int = 10) -> dict[str, Any]:
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    rng = np.random.default_rng(500 + n_timesteps)
    X_tr = rng.normal(size=(n_timesteps, p_feat)).astype(np.float32)
    y_tr = rng.normal(size=(n_timesteps, 6)).astype(np.float32)
    X_step = rng.normal(size=(1, p_feat)).astype(np.float32)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    reg = TabPFNRegressor.create_default_for_version(
        ModelVersion.V3_5_FAST,
        device="cuda" if torch.cuda.is_available() else "cpu",
        n_estimators=1,
        fit_mode="fit_with_cache",
        inference_precision="autocast",
        kv_cache_precision="int8",
        memory_saving_mode=False,
    )
    reg.fit(X_tr, y_tr)
    _sync()
    fit_ms = (time.perf_counter() - t0) * 1000.0

    latencies: list[float] = []
    for i in range(n_warmup + n_iters):
        _sync()
        ts = time.perf_counter()
        reg.predict(X_step, output_type="main", quantiles=[0.1, 0.5, 0.9])
        _sync()
        dt_ms = (time.perf_counter() - ts) * 1000.0
        if i >= n_warmup:
            latencies.append(dt_ms)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    )
    lat_s = sorted(latencies)
    return {
        "n_timesteps": n_timesteps,
        "stacked_equiv_rows": n_timesteps * 6,
        "fit_ms": round(fit_ms, 2),
        "step_median_ms": round(float(statistics.median(lat_s)), 3),
        "step_p95_ms": round(float(lat_s[min(len(lat_s) - 1, int(round(0.95 * (len(lat_s) - 1))))]), 3),
        "peak_vram_mb": peak_vram_mb,
    }


def main() -> None:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"GPU: {gpu_name} | torch: {torch.__version__} | mujoco: {mujoco.__version__}", flush=True)

    print("Running MuJoCo-drones-gym API + Physics + EGL checks...", flush=True)
    mj_info = _inspect_mujoco_drones()
    print(
        f"Physics checks PASSED: hover_err={mj_info['physics_assertions']['hover_thrust_balance_abs_err']:.2e}, "
        f"setConst_qpos_diff={mj_info['physics_assertions']['payload_mass_plus40_qpos_max_diff']:.2e}",
        flush=True,
    )

    import tabpfn

    tabpfn_ver = getattr(tabpfn, "__version__", "unknown")
    print(f"Running TabPFN-3.5-Fast ({tabpfn_ver}) T4 Roofline...", flush=True)

    stacked_nocomp = []
    stacked_compile = []
    refit_rows = []
    native_mt = []
    gated_hf_err = None

    try:
        for n in [180, 360, 1_000, 6_000, 12_000]:
            res_nc = _bench_stacked_step(n, enable_torch_compile=False)
            stacked_nocomp.append(res_nc)
            print(f"  [Stacked compile=False N={n}] median={res_nc['step_median_ms']:.2f}ms p95={res_nc['step_p95_ms']:.2f}ms vram={res_nc['peak_vram_mb']:.1f}MB", flush=True)

        for n in [180, 360, 1_000, 6_000, 12_000]:
            try:
                res_tc = _bench_stacked_step(n, enable_torch_compile=True)
                stacked_compile.append(res_tc)
                print(f"  [Stacked compile=True  N={n}] median={res_tc['step_median_ms']:.2f}ms p95={res_tc['step_p95_ms']:.2f}ms vram={res_tc['peak_vram_mb']:.1f}MB", flush=True)
            except Exception as exc_c:
                stacked_compile.append({"n_rows": n, "error": f"{type(exc_c).__name__}: {exc_c}"})
                print(f"  [Stacked compile=True N={n}] ERR: {exc_c}", flush=True)

        for n in [180, 300]:
            for fm in ["fit_with_cache", "fit_preprocessors"]:
                rf = _bench_refit_mode(n, fm)
                refit_rows.append(rf)
                print(f"  [Refit K={n//6} N={n} mode={fm}] refit={rf['refit_median_ms']:.2f}ms step={rf['step_median_ms']:.2f}ms", flush=True)

        for n_ts in [180, 1_000]:
            nm = _bench_native_multitarget(n_ts)
            native_mt.append(nm)
            print(f"  [Native MultiTarget N={n_ts} D=6] step_median={nm['step_median_ms']:.2f}ms vram={nm['peak_vram_mb']:.1f}MB", flush=True)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        if any(tok in msg.lower() for tok in ("gated", "401", "403", "huggingface", "token")):
            gated_hf_err = msg
        else:
            raise

    out = {
        "hardware": {
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "mujoco_version": mujoco.__version__,
            "tabpfn_version": tabpfn_ver,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        },
        "mujoco_drones": mj_info,
        "gated_hf_token_required": gated_hf_err is not None,
        "gated_hf_error": gated_hf_err,
        "tabpfn_roofline": {
            "stacked_compile_false": stacked_nocomp,
            "stacked_compile_true": stacked_compile,
            "refit_latency": refit_rows,
            "native_multitarget": native_mt,
        },
    }
    with open("/content/phase0_t4_probe.json", "w") as f:
        json.dump(out, f, indent=2)
    print("WROTE /content/phase0_t4_probe.json", flush=True)


if __name__ == "__main__":
    main()
