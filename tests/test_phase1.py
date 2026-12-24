"""Phase 1 unit tests: CF2X residual dynamics, baseline controllers, safety/B_inv isolator, and stacking."""

from __future__ import annotations

import time

import numpy as np

from aeropfn.baselines import (
    CF2X_MIXER_B,
    CF2X_MIXER_B_INV,
    RESIDUAL_SCALE_6D,
    EFRLSController,
    NominalDSLPID,
    QFilterDOBController,
    StaticLGBMResidual,
    compute_6d_residual,
    extract_online_features,
    extract_residual_features,
    quat_wxyz_to_rpy,
)
from aeropfn.controller import stack_multidim_context, stack_single_query
from aeropfn.safety import UncertaintySafetySupervisor
from aeropfn.wrappers import (
    CF2X_PARAMS,
    SensorNoiseConfig,
    add_sensor_noise,
    quat_xyzw_to_wxyz,
)


def test_cf2x_mixer_signs_and_residual_recovery() -> None:
    # Verify exact MuJoCo-drones-gym CF2X mixer signs
    assert np.all(CF2X_MIXER_B[0, :] > 0)  # T: [+, +, +, +]
    assert list(np.sign(CF2X_MIXER_B[1, :])) == [1.0, 1.0, -1.0, -1.0]   # tx: [+, +, -, -]
    assert list(np.sign(CF2X_MIXER_B[2, :])) == [-1.0, 1.0, 1.0, -1.0]  # ty: [-, +, +, -]
    assert list(np.sign(CF2X_MIXER_B[3, :])) == [-1.0, 1.0, -1.0, 1.0]  # tz: [-, +, -, +]
    assert np.allclose(CF2X_MIXER_B @ CF2X_MIXER_B_INV, np.eye(4), atol=1e-12)

    dt = 1.0 / 24.0
    hover_rpm = np.full(4, CF2X_PARAMS["hover_rpm"], dtype=np.float64)
    state_prev = np.zeros(20, dtype=np.float64)
    state_prev[3] = 1.0  # quat [w,x,y,z] identity
    state_prev[2] = 1.0
    state_t = state_prev.copy()

    # Exact zero residual at noiseless hover
    r_nom = compute_6d_residual(state_t, state_prev, hover_rpm, dt)
    assert np.allclose(r_nom, 0.0, atol=1e-11)

    # Inject +2.5 m/s^2 world-X wind acceleration over dt
    state_wind = state_prev.copy()
    state_wind[10] = 2.5 * dt
    r_wind = compute_6d_residual(state_wind, state_prev, hover_rpm, dt)
    assert np.allclose(r_wind[:3], [2.5, 0.0, 0.0], atol=1e-10)
    assert np.allclose(r_wind[3:6], 0.0, atol=1e-12)


def test_safety_b_inv_exact_motor_fault_isolation_all_four_motors() -> None:
    dt = 1.0 / 24.0
    kf = CF2X_PARAMS["kf"]
    m = CF2X_PARAMS["mass_kg"]
    J = np.diag([CF2X_PARAMS["ixx"], CF2X_PARAMS["iyy"], CF2X_PARAMS["izz"]])
    hover_rpm = np.full(4, CF2X_PARAMS["hover_rpm"], dtype=np.float64)
    # Warm up SciPy Rotation / BLAS dispatch once before strict <2 ms micro-latency assertions
    _warm_sup = UncertaintySafetySupervisor(persistence_steps=3)
    _warm_s = np.zeros(20, dtype=np.float64)
    _warm_s[3] = 1.0
    _warm_sup.evaluate(_warm_s, hover_rpm, np.zeros(6), np.zeros(6), -RESIDUAL_SCALE_6D, RESIDUAL_SCALE_6D)

    for fault_idx in range(4):
        sup = UncertaintySafetySupervisor(persistence_steps=3)
        state_prev = np.zeros(20, dtype=np.float64)
        state_prev[3] = 1.0
        eta = np.ones(4, dtype=np.float64)
        eta[fault_idx] = 0.70  # -30% thrust loss on motor fault_idx
        f_nom = kf * (hover_rpm ** 2)
        f_actual = eta * f_nom
        wrench_actual = CF2X_MIXER_B @ f_actual
        a_actual_w = np.array([0.0, 0.0, wrench_actual[0] / m - CF2X_PARAMS["gravity"]])
        alpha_actual_b = np.linalg.solve(J, wrench_actual[1:4])

        state_t = state_prev.copy()
        state_t[10:13] = a_actual_w * dt
        state_t[13:16] = alpha_actual_b * dt
        r_obs = compute_6d_residual(state_t, state_prev, hover_rpm, dt)

        q10 = r_obs - 0.1 * RESIDUAL_SCALE_6D
        q90 = r_obs + 0.1 * RESIDUAL_SCALE_6D
        for step in range(3):
            rep = sup.evaluate(state_t, hover_rpm, r_obs, r_obs, q10, q90)
            assert rep.eval_latency_ms < 2.0
        assert rep.rotor_fault_alert is True, f"Motor {fault_idx} fault was not raised"
        assert rep.suspected_motor == fault_idx, f"Expected motor {fault_idx}, got {rep.suspected_motor}"

    # Verify snowstorm & payload do NOT trigger single-motor fault alerts
    sup_clean = UncertaintySafetySupervisor(persistence_steps=3)
    state_t = np.zeros(20, dtype=np.float64)
    state_t[3] = 1.0
    r_wind = np.array([3.0, -2.5, -3.5, 0.0, 0.0, 0.0])  # strong wind + payload sag, zero differential torque
    for _ in range(10):
        rep = sup_clean.evaluate(state_t, hover_rpm, r_wind, r_wind, r_wind - 0.2, r_wind + 0.2)
    assert rep.rotor_fault_alert is False
    assert rep.suspected_motor is None

    # Verify high uncertainty smoothly gates gamma_res and vel_scale
    rep_unc = sup_clean.evaluate(
        state_t,
        hover_rpm,
        np.zeros(6),
        np.zeros(6),
        -5.0 * RESIDUAL_SCALE_6D,
        +5.0 * RESIDUAL_SCALE_6D,
    )
    assert rep_unc.u_max > sup_clean.u_gate
    assert rep_unc.gamma_res < 0.35
    assert rep_unc.vel_scale < 0.70


def test_nominal_pid_feedforward_qfilter_efrls_and_lgbm() -> None:
    dt = 1.0 / 24.0
    pid = NominalDSLPID()
    state = np.zeros(20, dtype=np.float64)
    state[3] = 1.0
    state[2] = 1.0
    target = np.array([0.0, 0.0, 1.0])

    # Verify feedforward compensation is NOT silently ignored (unlike upstream DSLPIDControl)
    rpm_nom, _, _ = pid.compute_control(dt, state[0:3], state[3:7], state[10:13], state[13:16], target)
    pid.reset()
    rpm_ff, _, _ = pid.compute_control(
        dt,
        state[0:3],
        state[3:7],
        state[10:13],
        state[13:16],
        target,
        residual_6d=np.array([0.0, 0.0, -3.0, 0.0, 0.0, 0.0]),  # downward sag -> thrust must rise
    )
    assert float(rpm_ff.mean()) > float(rpm_nom.mean()) + 500.0

    # Q-Filter step response & EF-RLS trace clamp anti-windup test
    qdob = QFilterDOBController(f_c=3.0)
    efrls = EFRLSController(lam=0.96, p_max=40.0)
    for _ in range(150):
        # Constant hover feature causes nullspace P blowup without trace clamping
        efrls.step(state, dt, target)
    assert float(np.trace(efrls.P)) <= efrls.p_max + 1e-9

    rpm_q, info_q = qdob.step(state, dt, target)
    assert rpm_q.shape == (4,) and info_q["r_obs"].shape == (6,)

    # Sensor noise quaternion-RPY consistency & feature dimensions
    rng = np.random.default_rng(7)
    noisy = add_sensor_noise(state, rng, SensorNoiseConfig(enabled=True))
    rpy_roundtrip = quat_wxyz_to_rpy(noisy[3:7])
    assert np.allclose(rpy_roundtrip, noisy[7:10], atol=1e-10)

    f37 = extract_residual_features(noisy, rpm_nom, np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6))
    f16 = extract_online_features(noisy, rpm_nom)
    assert f37.shape == (37,) and f16.shape == (16,)

    # Quick StaticLGBMResidual CPU smoke fit (25 rows, n_jobs=1)
    X_syn = rng.normal(size=(25, 37)).astype(np.float32)
    y_syn = rng.normal(size=(25, 6)).astype(np.float32) * 0.2
    lgbm = StaticLGBMResidual(n_estimators=10, n_jobs=1)
    lgbm.fit(X_syn, y_syn, seed=0)
    r_lgbm, g_l, g_r = lgbm.predict_residual(state, np.zeros(6), dt)
    assert r_lgbm.shape == (6,) and g_l > 0.0 and g_r > 0.0


def test_stacked_tabpfn_packing_and_quat_helper() -> None:
    X = np.arange(30, dtype=np.float32).reshape(5, 6)
    y = np.arange(20, dtype=np.float32).reshape(5, 4)
    Xs, ys = stack_multidim_context(X, y)
    assert Xs.shape == (20, 7)
    assert ys.shape == (20,)
    assert list(Xs[:4, -1]) == [0.0, 1.0, 2.0, 3.0]
    Xq = stack_single_query(np.ones(6, dtype=np.float32), n_targets=4)
    assert Xq.shape == (4, 7)
    assert np.all(Xq[:, -1] == np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32))
    assert np.allclose(quat_xyzw_to_wxyz(np.array([0.0, 0.0, 0.0, 1.0])), np.array([1.0, 0.0, 0.0, 0.0]))


class _StubTabPFN:
    """Zero-prior offline stub matching StackedTabPFNController interface for pure-NumPy 6DoF tests."""

    def fit(self, X: np.ndarray, Y: np.ndarray) -> float:
        return 0.5

    def predict_one(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        z = np.zeros(6, dtype=np.float64)
        return z, np.full(6, -0.15, dtype=np.float64), np.full(6, 0.15, dtype=np.float64), 0.1


def _step_6dof_plant(
    true_state: np.ndarray,
    rpm_cmd: np.ndarray,
    dt: float,
    mass_scale: float = 1.0,
    eta: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
) -> tuple[np.ndarray, bool]:
    from scipy.spatial.transform import Rotation

    substeps = 10
    sub_dt = dt / substeps
    m = CF2X_PARAMS["mass_kg"] * mass_scale
    g = CF2X_PARAMS["gravity"]
    J = np.diag([CF2X_PARAMS["ixx"], CF2X_PARAMS["iyy"], CF2X_PARAMS["izz"]]) * mass_scale
    J_inv = np.linalg.inv(J)

    pos = true_state[0:3].copy()
    quat_wxyz = true_state[3:7].copy()
    vel = true_state[10:13].copy()
    ang_vel = true_state[13:16].copy()

    rpm_eff = np.clip(rpm_cmd, 0.0, CF2X_PARAMS["max_rpm"]) * np.sqrt(np.asarray(eta, dtype=np.float64))
    f_motors = CF2X_PARAMS["kf"] * (rpm_eff ** 2)
    wrench = CF2X_MIXER_B @ f_motors
    R = Rotation.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix()

    for _ in range(substeps):
        f_world = R @ np.array([0.0, 0.0, wrench[0]])
        acc = f_world / m - np.array([0.0, 0.0, g])
        alpha = J_inv @ (wrench[1:4] - np.cross(ang_vel, J @ ang_vel))
        vel = vel + acc * sub_dt
        pos = pos + vel * sub_dt
        ang_vel = ang_vel + alpha * sub_dt
        R = R @ Rotation.from_rotvec(ang_vel * sub_dt).as_matrix()

    q_xyzw = Rotation.from_matrix(R).as_quat()
    nxt = np.zeros(20, dtype=np.float64)
    nxt[0:3] = pos
    nxt[3:7] = quat_xyzw_to_wxyz(q_xyzw)
    nxt[7:10] = quat_wxyz_to_rpy(nxt[3:7])
    nxt[10:13] = vel
    nxt[13:16] = ang_vel
    nxt[16:20] = rpm_cmd
    crashed = bool(abs(pos[0]) > 1.5 or abs(pos[1]) > 1.5 or pos[2] > 2.0 or pos[2] < 0.05 or abs(nxt[7]) > 0.40 or abs(nxt[8]) > 0.40)
    return nxt, crashed


def _rollout_192_noisy_6dof(ctrl: object, seed: int, payload_scale: float = 1.0, eta: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)) -> tuple[bool, float, int | None, int | None]:
    dt = 1.0 / 24.0
    rng = np.random.default_rng(seed)
    true_state = np.zeros(20, dtype=np.float64)
    true_state[2] = 1.0
    true_state[3] = 1.0
    true_state[16:20] = CF2X_PARAMS["hover_rpm"]
    obs = add_sensor_noise(true_state, rng, SensorNoiseConfig(enabled=True))
    ctrl.reset()
    target = np.array([0.0, 0.0, 1.0])
    errs = []
    det_step: int | None = None
    det_motor: int | None = None
    for step in range(192):
        ms = payload_scale if step >= 72 else 1.0
        et = eta if step >= 72 else (1.0, 1.0, 1.0, 1.0)
        rpm, _ = ctrl.step(obs, dt, target)
        extra = getattr(ctrl, "last_step_info", {})
        if det_step is None and extra.get("rotor_fault_alert", False):
            det_step = step - 72
            det_motor = extra.get("suspected_motor")
        true_state, crashed = _step_6dof_plant(true_state, rpm, dt, mass_scale=ms, eta=et)
        obs = add_sensor_noise(true_state, rng, SensorNoiseConfig(enabled=True))
        errs.append(float(np.linalg.norm(true_state[0:3] - target)))
        if crashed:
            return False, float(np.sqrt(np.mean(np.square(errs)))), det_step, det_motor
    return True, float(np.sqrt(np.mean(np.square(errs)))), det_step, det_motor


def test_noisy_6dof_192_step_stability_and_b_inv_recovery() -> None:
    from aeropfn.baselines import NominalPIDController
    from aeropfn.controller import AeroPFNOnlineController

    # 1. QFilterDOB and EFRLS remain stable across 192 Table-4 noisy steps under +40% payload jump
    qdob = QFilterDOBController(f_c=3.0)
    efrls = EFRLSController(lam=0.96, p_max=40.0)
    q_res = [_rollout_192_noisy_6dof(qdob, seed=s, payload_scale=1.40) for s in (10, 12, 13)]
    e_res = [_rollout_192_noisy_6dof(efrls, seed=s, payload_scale=1.40) for s in (10, 12, 13)]
    assert sum(int(r[0]) for r in q_res) >= 2 and all(r[1] < 0.85 for r in q_res if r[0])
    assert all(r[0] and r[1] < 0.85 for r in e_res)

    # 2. On -30% Motor-0 fault at t=3.0s (step 72), NominalPID crashes while B_inv eta_hat + g_rot=0 recovers
    surv_pid, _, _, _ = _rollout_192_noisy_6dof(NominalPIDController(), seed=12, eta=(0.70, 1.0, 1.0, 1.0))
    assert surv_pid is False

    sup = UncertaintySafetySupervisor(persistence_steps=2, asym_thresh=0.15)
    X_boot = np.zeros((30, 16), dtype=np.float32)
    y_boot = np.zeros((30, 6), dtype=np.float64)
    online = AeroPFNOnlineController(_StubTabPFN(), _StubTabPFN(), X_boot, y_boot, safety=sup)
    surv_onl, rmse_onl, det_delay_steps, det_mot = _rollout_192_noisy_6dof(online, seed=12, eta=(0.70, 1.0, 1.0, 1.0))
    assert surv_onl is True and rmse_onl < 0.80
    assert det_mot == 0
    assert det_delay_steps is not None and 1 <= det_delay_steps <= 4
    # Once rotor_fault_alert is active, predict_residual must decouple g_rot -> 0.0
    _, _, g_rot_after = online.predict_residual(np.array([0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 14468, 14468, 14468, 14468], dtype=np.float64), np.zeros(6), 1.0 / 24.0)
    assert g_rot_after == 0.0


def test_phase1_replay_artifacts_and_ledger() -> None:
    import json
    from pathlib import Path
    from PIL import Image

    root = Path(__file__).resolve().parents[1]
    sim_path = root / "results/eval/phase1_sim_bench.json"
    real_path = root / "results/eval/phase1_real_uav.json"
    ledger_path = root / "results/eval/token_ledger.jsonl"

    assert sim_path.exists() and real_path.exists() and ledger_path.exists()

    sim = json.loads(sim_path.read_text())
    assert sim["ctrl_freq_hz"] == 24 and sim["sim_freq_hz"] == 240 and sim["noise_enabled"] is True
    for key in ("block1_direct_sanity", "block2_hover_suite", "block3_flythrough", "block4_safety_ablation", "block5_fpv_pixels"):
        assert key in sim
    assert sim["block1_direct_sanity"]["survival_pct"] == 100.0
    assert sim["block2_hover_suite"]["rotor_fault_m0"]["AeroPFN-Online+Safety"]["survival_pct"] == 100.0
    assert sim["block2_hover_suite"]["rotor_fault_m0"]["NominalDSLPID"]["survival_pct"] == 0.0
    assert sim["block4_safety_ablation"]["motor_isolation"]["motor_isolation_accuracy_pct"] == 100.0
    assert sim["block5_fpv_pixels"]["FPV_Raw256_Flow"]["survival_pct"] == 100.0
    assert sim["block5_fpv_pixels"]["FPV_Raw256_Static"]["survival_pct"] == 0.0

    real = json.loads(real_path.read_text())
    tb = real["token_budget"]
    assert tb["hard_cap"] == 500000
    assert tb["session_actual_delta"] <= tb["hard_cap"]
    assert tb["end_used_credits"] - tb["start_used_credits"] == tb["session_actual_delta"] == 444000
    assert {"70wind", "70p20sint", "100wind"}.issubset(real["track1_neural_fly"]["regimes"].keys())
    assert {"models_0shot", "models_20shot_target_day"}.issubset(real["track2_cmu_alfa"].keys())

    ledger_rows = [json.loads(line) for line in ledger_path.read_text().splitlines() if line.strip()]
    assert len(ledger_rows) == 37
    assert sum(int(r["actual_delta"]) for r in ledger_rows) == 444000

    for kf in (
        "keyframe_snowstorm.png",
        "keyframe_rotor_fault.png",
        "keyframe_flythrough.png",
        "keyframe_fpv_pixel.png",
    ):
        kf_raw = root / "results/eval/sim_keyframes" / kf
        kf_path = kf_raw if kf_raw.exists() else (root / "assets/keyframes" / kf)
        assert kf_path.exists() and kf_path.stat().st_size > 1000
        with Image.open(kf_path) as im:
            assert im.size == (1280, 480)

    for clip in (
        "clip_snowstorm_pid_vs_aeropfn.mp4",
        "clip_rotor_fault_pid_vs_aeropfn.mp4",
        "clip_flythrough_aeropfn_track_fpv.mp4",
        "clip_fpv_pixel_flight.mp4",
    ):
        clip_raw = root / "exports/sim_clips" / clip
        clip_path = clip_raw if clip_raw.exists() else (root / "assets/clips" / clip)
        assert clip_path.exists() and clip_path.stat().st_size > 10_000


