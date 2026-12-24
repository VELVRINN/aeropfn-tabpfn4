"""CF2X physics residual calculator and baseline adaptive/learned UAV controllers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from aeropfn.wrappers import CF2X_PARAMS, quat_wxyz_to_xyzw


def build_cf2x_mixer(params: dict[str, Any] = CF2X_PARAMS) -> tuple[np.ndarray, np.ndarray]:
    """Return verified CF2X allocation matrix B and inverse B_inv.

    Maps motor thrust vector f = kf * rpm^2 (shape (4,)) to generalized wrench
    w = [T_total, tau_x, tau_y, tau_z]^T with exact MuJoCo-drones-gym signs:
      T   : [+, +, +, +]
      tx  : [+, +, -, -] * (L / sqrt(2))
      ty  : [-, +, +, -] * (L / sqrt(2))
      tz  : [-, +, -, +] * (km / kf)
    """
    s2 = math.sqrt(2.0)
    arm = float(params["arm_l"])
    kf = float(params["kf"])
    km = float(params["km"])
    km_kf = km / kf

    B = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [arm / s2, arm / s2, -arm / s2, -arm / s2],
            [-arm / s2, arm / s2, arm / s2, -arm / s2],
            [-km_kf, km_kf, -km_kf, km_kf],
        ],
        dtype=np.float64,
    )
    return B, np.linalg.inv(B)


CF2X_MIXER_B, CF2X_MIXER_B_INV = build_cf2x_mixer(CF2X_PARAMS)


def get_residual_scale_6d(params: dict[str, Any] = CF2X_PARAMS) -> np.ndarray:
    """Balanced physical normalization [m/s^2 (3), N*m (3)] across stacked 6D channels."""
    g = float(params["gravity"])
    mg = float(params["mass_kg"]) * g
    arm = float(params["arm_l"])
    km_kf = float(params["km"]) / float(params["kf"])
    return np.array(
        [
            g,
            g,
            g,
            0.25 * arm * mg,
            0.25 * arm * mg,
            0.25 * km_kf * mg,
        ],
        dtype=np.float64,
    )


RESIDUAL_SCALE_6D = get_residual_scale_6d(CF2X_PARAMS)


def quat_wxyz_to_matrix(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert MuJoCo [w, x, y, z] quaternion to 3x3 body->world rotation matrix."""
    return Rotation.from_quat(quat_wxyz_to_xyzw(q_wxyz)).as_matrix()


def quat_wxyz_to_rpy(q_wxyz: np.ndarray) -> np.ndarray:
    """Exact match to BaseAviary._quatToRPY for [w, x, y, z] quaternion."""
    w, x, y, z = [float(v) for v in q_wxyz]
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw], dtype=np.float64)


def compute_6d_residual(
    state_t: np.ndarray,
    state_prev: np.ndarray,
    rpm_prev: np.ndarray,
    dt: float,
    env_params: dict[str, Any] = CF2X_PARAMS,
) -> np.ndarray:
    """Compute physical 6D dynamic residual [a_dist_world (m/s^2), tau_dist_body (N*m)].

    Uses MuJoCo freejoint conventions:
      - state[3:7]   = quat [w, x, y, z]
      - state[10:13] = linear velocity in WORLD frame (m/s)
      - state[13:16] = angular velocity in BODY frame (rad/s)
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")

    m = float(env_params["mass_kg"])
    g = float(env_params["gravity"])
    kf = float(env_params["kf"])
    J = np.diag([float(env_params["ixx"]), float(env_params["iyy"]), float(env_params["izz"])])
    B, _ = build_cf2x_mixer(env_params)

    q_prev = np.asarray(state_prev[3:7], dtype=np.float64)
    q_t = np.asarray(state_t[3:7], dtype=np.float64)
    if float(np.dot(q_prev, q_t)) < 0.0:
        q_t = -q_t
    q_mid = q_prev + q_t
    norm_q = float(np.linalg.norm(q_mid))
    q_mid = q_t if norm_q < 1e-12 else (q_mid / norm_q)
    R_mid = quat_wxyz_to_matrix(q_mid)

    f_m = kf * (np.asarray(rpm_prev, dtype=np.float64) ** 2)
    wrench_nom = B @ f_m
    T_nom = float(wrench_nom[0])
    tau_nom = wrench_nom[1:4]

    vel_prev = np.asarray(state_prev[10:13], dtype=np.float64)
    vel_t = np.asarray(state_t[10:13], dtype=np.float64)
    a_obs_w = (vel_t - vel_prev) / float(dt)
    a_nom_w = (R_mid @ np.array([0.0, 0.0, T_nom], dtype=np.float64)) / m - np.array([0.0, 0.0, g], dtype=np.float64)
    r_lin_w = a_obs_w - a_nom_w

    ang_prev = np.asarray(state_prev[13:16], dtype=np.float64)
    ang_t = np.asarray(state_t[13:16], dtype=np.float64)
    alpha_obs_b = (ang_t - ang_prev) / float(dt)
    omega_mid = 0.5 * (ang_prev + ang_t)
    # Euler rigid body: J * alpha + w x (J w) = tau_nom + tau_dist
    tau_res_b = J @ alpha_obs_b + np.cross(omega_mid, J @ omega_mid) - tau_nom

    return np.concatenate([r_lin_w, tau_res_b]).astype(np.float64)


def extract_residual_features(
    state20: np.ndarray,
    rpm_prev: np.ndarray,
    r_prev: np.ndarray,
    ema5: np.ndarray,
    ema20: np.ndarray,
    delta_r: np.ndarray,
    env_params: dict[str, Any] = CF2X_PARAMS,
) -> np.ndarray:
    """Build 37 causal features (instantaneous physics + trailing residual EMAs) without future leakage."""
    R_bw = quat_wxyz_to_matrix(state20[3:7])
    vel_w = np.asarray(state20[10:13], dtype=np.float64)
    ang_b = np.asarray(state20[13:16], dtype=np.float64)
    r_tilt = R_bw[:, 2]  # world thrust direction cosines
    rpm_norm = np.asarray(rpm_prev, dtype=np.float64) / float(env_params["hover_rpm"])
    scale = get_residual_scale_6d(env_params)

    return np.concatenate(
        [
            vel_w,
            r_tilt,
            ang_b,
            rpm_norm,
            np.asarray(r_prev, dtype=np.float64) / scale,
            np.asarray(ema5, dtype=np.float64) / scale,
            np.asarray(ema20, dtype=np.float64) / scale,
            np.asarray(delta_r, dtype=np.float64) / scale,
        ]
    ).astype(np.float32)


def extract_online_features(
    state20: np.ndarray,
    rpm_prev: np.ndarray,
    env_params: dict[str, Any] = CF2X_PARAMS,
) -> np.ndarray:
    """Build 16 purely physical state+actuator features for AeroPFN-Online rolling adaptation."""
    R_bw = quat_wxyz_to_matrix(state20[3:7])
    vel_w = np.asarray(state20[10:13], dtype=np.float64)
    vel_b = R_bw.T @ vel_w
    ang_b = np.asarray(state20[13:16], dtype=np.float64)
    r_tilt = R_bw[:, 2]
    rpm_norm = np.asarray(rpm_prev, dtype=np.float64) / float(env_params["hover_rpm"])
    return np.concatenate([vel_w, vel_b, r_tilt, ang_b, rpm_norm]).astype(np.float32)


class NominalDSLPID:
    """Pure-NumPy DSL-tuned CF2X cascaded PID supporting genuine feedforward acceleration & torque cancellation.

    Unlike upstream ``DSLPIDControl.computeControl`` (which accepts ``target_acc`` in its
    signature but silently drops it when calling ``super().computeControl``), this class
    cleanly injects feedforward acceleration and torque compensation before thrust/attitude
    inversion and CF2X motor mixing.
    """

    def __init__(self, params: dict[str, Any] = CF2X_PARAMS) -> None:
        self.params = dict(params)
        self.GRAVITY = float(params["gravity"])
        self.MASS = float(params["mass_kg"])
        self.KF = float(params["kf"])
        self.KM = float(params["km"])
        self.L = float(params["arm_l"])
        self.HOVER_RPM = float(params["hover_rpm"])
        self.MAX_RPM = float(params["max_rpm"])
        self.B, _ = build_cf2x_mixer(params)

        self.P_COEFF_FOR = np.array([0.5, 0.5, 1.2], dtype=np.float64)
        self.I_COEFF_FOR = np.array([0.02, 0.02, 0.02], dtype=np.float64)
        self.D_COEFF_FOR = np.array([1.0, 1.0, 2.2], dtype=np.float64)

        self.P_COEFF_TOR = np.array([0.003, 0.003, 0.0015], dtype=np.float64)
        self.I_COEFF_TOR = np.array([0.0, 0.0, 0.0002], dtype=np.float64)
        self.D_COEFF_TOR = np.array([0.0008, 0.0008, 0.0003], dtype=np.float64)

        self.MAX_POS_RATE = 2.0
        self.MAX_YAW_RATE = math.pi
        self.INTEGRAL_POS_LIMIT = 1.0
        self.INTEGRAL_RPY_LIMIT = 0.3

        self.reset()

    def reset(self) -> None:
        self.integral_pos_e = np.zeros(3, dtype=np.float64)
        self.integral_rpy_e = np.zeros(3, dtype=np.float64)
        self.last_pos_e = np.zeros(3, dtype=np.float64)
        self.last_rpy_e = np.zeros(3, dtype=np.float64)
        self._prev_target_pos: np.ndarray | None = None
        self._prev_target_yaw: float | None = None

    def _thrust_torques_to_rpm(self, thrust: float, torques: np.ndarray) -> np.ndarray:
        s2 = math.sqrt(2.0)
        km_kf = self.KM / self.KF
        max_torque_xy = (self.L / s2) * self.KF * (self.MAX_RPM ** 2) * 0.3
        max_torque_z = km_kf * self.KF * (self.MAX_RPM ** 2) * 0.3
        torques_c = np.array(
            [
                np.clip(torques[0], -max_torque_xy, max_torque_xy),
                np.clip(torques[1], -max_torque_xy, max_torque_xy),
                np.clip(torques[2], -max_torque_z, max_torque_z),
            ],
            dtype=np.float64,
        )
        b = np.array([thrust, torques_c[0], torques_c[1], torques_c[2]], dtype=np.float64)
        motor_forces = np.linalg.solve(self.B, b)
        motor_forces = np.clip(motor_forces, 0.0, self.KF * (self.MAX_RPM ** 2))
        rpm = np.sqrt(motor_forces / self.KF)
        return np.clip(rpm, 0.0, self.MAX_RPM)

    def compute_control(
        self,
        control_timestep: float,
        cur_pos: np.ndarray,
        cur_quat: np.ndarray,
        cur_vel: np.ndarray,
        cur_ang_vel: np.ndarray,
        target_pos: np.ndarray,
        target_rpy: np.ndarray | None = None,
        target_vel: np.ndarray | None = None,
        target_acc_ff: np.ndarray | None = None,
        residual_6d: np.ndarray | None = None,
        gamma_lin: float = 1.0,
        gamma_rot: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        t_pos = np.asarray(target_pos, dtype=np.float64).copy()
        t_rpy = np.zeros(3, dtype=np.float64) if target_rpy is None else np.asarray(target_rpy, dtype=np.float64).copy()
        t_vel = np.zeros(3, dtype=np.float64) if target_vel is None else np.asarray(target_vel, dtype=np.float64)
        t_acc = np.zeros(3, dtype=np.float64) if target_acc_ff is None else np.asarray(target_acc_ff, dtype=np.float64)

        if self._prev_target_pos is not None:
            delta_pos = t_pos - self._prev_target_pos
            max_delta = self.MAX_POS_RATE * control_timestep
            nrm = float(np.linalg.norm(delta_pos))
            if nrm > max_delta and nrm > 1e-12:
                t_pos = self._prev_target_pos + (delta_pos / nrm) * max_delta

        if self._prev_target_yaw is not None:
            dy = (t_rpy[2] - self._prev_target_yaw + math.pi) % (2.0 * math.pi) - math.pi
            max_dy = self.MAX_YAW_RATE * control_timestep
            if abs(dy) > max_dy:
                t_rpy[2] = self._prev_target_yaw + math.copysign(max_dy, dy)

        self._prev_target_pos = t_pos.copy()
        self._prev_target_yaw = float(t_rpy[2])

        pos_e = t_pos - np.asarray(cur_pos, dtype=np.float64)
        vel_e = t_vel - np.asarray(cur_vel, dtype=np.float64)
        self.integral_pos_e = np.clip(
            self.integral_pos_e + pos_e * control_timestep,
            -self.INTEGRAL_POS_LIMIT,
            self.INTEGRAL_POS_LIMIT,
        )

        # Feedforward linear residual cancellation + gravity compensation
        r_lin_ff = np.zeros(3, dtype=np.float64)
        r_rot_ff = np.zeros(3, dtype=np.float64)
        if residual_6d is not None:
            r_clip = np.asarray(residual_6d, dtype=np.float64)
            r_lin_ff = np.clip(-float(gamma_lin) * r_clip[:3], -1.2 * self.GRAVITY, 1.2 * self.GRAVITY)
            r_rot_ff = -float(gamma_rot) * r_clip[3:6]

        desired_acc = (
            self.P_COEFF_FOR * pos_e
            + self.I_COEFF_FOR * self.integral_pos_e
            + self.D_COEFF_FOR * vel_e
            + t_acc
            + r_lin_ff
        )
        desired_acc[2] += self.GRAVITY
        if desired_acc[2] < 0.0:
            desired_acc[2] = 0.0
        acc_norm = float(np.linalg.norm(desired_acc))
        thrust = self.MASS * acc_norm

        z_axis = desired_acc / acc_norm if acc_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        target_yaw = float(t_rpy[2])
        x_c = np.array([math.cos(target_yaw), math.sin(target_yaw), 0.0], dtype=np.float64)
        y_axis = np.cross(z_axis, x_c)
        y_norm = float(np.linalg.norm(y_axis))
        y_axis = (y_axis / y_norm) if y_norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_axis = np.cross(y_axis, z_axis)

        target_roll = math.asin(max(-1.0, min(1.0, float(y_axis[2]))))
        target_pitch = math.atan2(float(-x_axis[2]), float(z_axis[2]))

        cur_rpy = quat_wxyz_to_rpy(cur_quat)
        rpy_e = np.array(
            [
                target_roll - cur_rpy[0],
                target_pitch - cur_rpy[1],
                ((target_yaw - cur_rpy[2] + math.pi) % (2.0 * math.pi)) - math.pi,
            ],
            dtype=np.float64,
        )
        self.integral_rpy_e = np.clip(
            self.integral_rpy_e + rpy_e * control_timestep,
            -self.INTEGRAL_RPY_LIMIT,
            self.INTEGRAL_RPY_LIMIT,
        )
        d_rpy_e = (rpy_e - self.last_rpy_e) / control_timestep if control_timestep > 0.0 else np.zeros(3)
        target_torques = (
            self.P_COEFF_TOR * rpy_e
            + self.I_COEFF_TOR * self.integral_rpy_e
            + self.D_COEFF_TOR * d_rpy_e
            + r_rot_ff
        )

        self.last_pos_e = pos_e
        self.last_rpy_e = rpy_e
        rpm = self._thrust_torques_to_rpm(thrust, target_torques)
        return rpm, pos_e, float(rpy_e[2])


class _BaseAdaptiveController:
    """Common closed-loop state tracker computing smoothed & raw 6D residuals and trailing EMAs."""

    def __init__(self, params: dict[str, Any] = CF2X_PARAMS, vel_ema_beta: float = 0.25) -> None:
        self.params = dict(params)
        self.vel_ema_beta = float(vel_ema_beta)
        self.pid = NominalDSLPID(params)
        self.reset()

    def reset(self) -> None:
        self.pid.reset()
        self.prev_state: np.ndarray | None = None
        self.prev_rpm: np.ndarray | None = None
        self._r_lin_flt = np.zeros(3, dtype=np.float64)
        self.r_prev = np.zeros(6, dtype=np.float64)
        self.r_prev_raw = np.zeros(6, dtype=np.float64)
        self.r_prev2 = np.zeros(6, dtype=np.float64)
        self.ema5 = np.zeros(6, dtype=np.float64)
        self.ema20 = np.zeros(6, dtype=np.float64)
        self.step_count = 0

    def _update_residual_state(self, state20: np.ndarray, dt: float) -> np.ndarray:
        if self.prev_state is None or self.prev_rpm is None or self.step_count < 2:
            r_now = np.zeros(6, dtype=np.float64)
            r_raw = np.zeros(6, dtype=np.float64)
            self._r_lin_flt = np.zeros(3, dtype=np.float64)
        else:
            r_raw = compute_6d_residual(state20, self.prev_state, self.prev_rpm, dt, self.params)
            sup = getattr(self, "safety", None)
            if sup is not None and getattr(sup, "rotor_fault_alert", False):
                rpm_eff = self.prev_rpm * np.sqrt(np.maximum(sup.eta_hat, 0.45))
                r_raw_eff = compute_6d_residual(state20, self.prev_state, rpm_eff, dt, self.params)
            else:
                r_raw_eff = r_raw
            # Filter (a_obs - a_nom) identically so (H(z)-1)*a_nom cancels cleanly to zero in maneuvers
            b = self.vel_ema_beta
            self._r_lin_flt = b * r_raw_eff[:3] + (1.0 - b) * self._r_lin_flt
            r_now = np.concatenate([self._r_lin_flt, r_raw[3:6]]).astype(np.float64)

        self.r_prev2 = self.r_prev.copy()
        self.r_prev = r_now
        self.r_prev_raw = r_raw
        a5 = 2.0 / 6.0
        a20 = 2.0 / 21.0
        self.ema5 = (1.0 - a5) * self.ema5 + a5 * r_now
        self.ema20 = (1.0 - a20) * self.ema20 + a20 * r_now
        return r_now

    def predict_residual(self, state20: np.ndarray, r_obs: np.ndarray, dt: float) -> tuple[np.ndarray, float, float]:
        raise NotImplementedError

    def step(
        self,
        state20: np.ndarray,
        dt: float,
        target_pos: np.ndarray,
        target_rpy: np.ndarray | None = None,
        target_vel: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        r_obs = self._update_residual_state(state20, dt)
        r_hat, gamma_lin, gamma_rot = self.predict_residual(state20, r_obs, dt)
        # Skip residual injection on first 2 steps while velocity filter initializes
        if self.step_count < 2:
            r_hat_eff = np.zeros(6, dtype=np.float64)
            g_lin_eff, g_rot_eff = 0.0, 0.0
        else:
            r_hat_eff = r_hat
            g_lin_eff, g_rot_eff = gamma_lin, gamma_rot

        rpm, pos_e, yaw_e = self.pid.compute_control(
            control_timestep=dt,
            cur_pos=state20[0:3],
            cur_quat=state20[3:7],
            cur_vel=state20[10:13],
            cur_ang_vel=state20[13:16],
            target_pos=target_pos,
            target_rpy=target_rpy,
            target_vel=target_vel,
            residual_6d=r_hat_eff,
            gamma_lin=g_lin_eff,
            gamma_rot=g_rot_eff,
        )
        # Apply active B_inv rotor-efficiency reallocation if safety supervisor isolated a faulty motor
        sup = getattr(self, "safety", None)
        if sup is not None and getattr(sup, "rotor_fault_alert", False):
            rpm = np.clip(rpm / np.sqrt(np.maximum(sup.eta_hat, 0.45)), 0.0, self.pid.MAX_RPM)

        self.prev_state = np.asarray(state20, dtype=np.float64).copy()
        self.prev_rpm = rpm.copy()
        self.step_count += 1
        return rpm, {"r_obs": r_obs, "r_obs_raw": self.r_prev_raw, "r_hat": r_hat, "pos_e": pos_e, "yaw_e": yaw_e}


class NominalPIDController(_BaseAdaptiveController):
    """Nominal DSL PID baseline with zero disturbance feedback."""

    def predict_residual(self, state20: np.ndarray, r_obs: np.ndarray, dt: float) -> tuple[np.ndarray, float, float]:
        return np.zeros(6, dtype=np.float64), 0.0, 0.0


class QFilterDOBController(_BaseAdaptiveController):
    """Discrete low-pass Disturbance Observer (f_c = 3.0 Hz)."""

    def __init__(self, f_c: float = 3.0, gamma_lin: float = 0.90, gamma_rot: float = 0.35, params: dict[str, Any] = CF2X_PARAMS) -> None:
        self.f_c = float(f_c)
        self.gamma_lin = float(gamma_lin)
        self.gamma_rot = float(gamma_rot)
        super().__init__(params)

    def reset(self) -> None:
        super().reset()
        self.d_hat = np.zeros(6, dtype=np.float64)

    def predict_residual(self, state20: np.ndarray, r_obs: np.ndarray, dt: float) -> tuple[np.ndarray, float, float]:
        if self.step_count >= 2:
            alpha = 1.0 - math.exp(-2.0 * math.pi * self.f_c * float(dt))
            self.d_hat = (1.0 - alpha) * self.d_hat + alpha * r_obs
        return self.d_hat.copy(), self.gamma_lin, self.gamma_rot


class EFRLSController(_BaseAdaptiveController):
    """Exponentially-Forgetting RLS with 11-feature physics regressor & covariance trace clamp.

    Regressor: phi = [1, v_body (3), ||v|| * v_body (3), F_0..F_3 / F_hover (4)] -> 11 dims.
    Covariance clamp: if tr(P) > P_max, rescale P <- (P_max / tr(P)) * P to stop hover windup.
    """

    def __init__(
        self,
        lam: float = 0.96,
        p_init: float = 2.0,
        p_max: float = 40.0,
        gamma_lin: float = 0.90,
        gamma_rot: float = 0.35,
        params: dict[str, Any] = CF2X_PARAMS,
    ) -> None:
        self.lam = float(lam)
        self.p_init = float(p_init)
        self.p_max = float(p_max)
        self.gamma_lin = float(gamma_lin)
        self.gamma_rot = float(gamma_rot)
        super().__init__(params)

    def reset(self) -> None:
        super().reset()
        self.W = np.zeros((6, 11), dtype=np.float64)
        self.P = np.eye(11, dtype=np.float64) * self.p_init
        self._last_phi: np.ndarray | None = None

    def _build_phi(self, state20: np.ndarray, rpm_vec: np.ndarray) -> np.ndarray:
        R_bw = quat_wxyz_to_matrix(state20[3:7])
        vel_w = np.asarray(state20[10:13], dtype=np.float64)
        v_b = R_bw.T @ vel_w
        spd = float(np.linalg.norm(v_b))
        f_hov = 0.25 * float(self.params["mass_kg"]) * float(self.params["gravity"])
        f_norm = (float(self.params["kf"]) * (np.asarray(rpm_vec, dtype=np.float64) ** 2)) / max(f_hov, 1e-9)
        return np.concatenate([np.array([1.0]), v_b, spd * v_b, f_norm]).astype(np.float64)

    def predict_residual(self, state20: np.ndarray, r_obs: np.ndarray, dt: float) -> tuple[np.ndarray, float, float]:
        if self.step_count >= 2 and self.prev_rpm is not None and self._last_phi is not None:
            phi = self._last_phi
            p_phi = self.P @ phi
            denom = self.lam + float(phi @ p_phi)
            k_gain = p_phi / max(denom, 1e-9)
            err = r_obs - (self.W @ phi)
            self.W = self.W + np.outer(err, k_gain)
            p_new = (self.P - np.outer(k_gain, p_phi)) / self.lam
            p_new = 0.5 * (p_new + p_new.T)
            tr = float(np.trace(p_new))
            if tr > self.p_max:
                p_new *= self.p_max / tr
            self.P = p_new

        rpm_cur = self.prev_rpm if self.prev_rpm is not None else np.full(4, float(self.params["hover_rpm"]))
        phi_now = self._build_phi(state20, rpm_cur)
        self._last_phi = phi_now
        r_hat = self.W @ phi_now
        return r_hat, self.gamma_lin, self.gamma_rot


class StaticMLPResidual(_BaseAdaptiveController):
    """Offline PyTorch MLP baseline: d_s -> 128 -> 128 -> 6 (SiLU + LayerNorm)."""

    def __init__(
        self,
        d_in: int = 37,
        hidden: int = 128,
        gamma_lin: float = 0.90,
        gamma_rot: float = 0.35,
        device: str = "cpu",
        params: dict[str, Any] = CF2X_PARAMS,
    ) -> None:
        self.d_in = int(d_in)
        self.hidden = int(hidden)
        self.gamma_lin = float(gamma_lin)
        self.gamma_rot = float(gamma_rot)
        self.device_str = device
        self._net: Any = None
        self._x_mean = np.zeros(self.d_in, dtype=np.float32)
        self._x_std = np.ones(self.d_in, dtype=np.float32)
        self._scale = get_residual_scale_6d(params)
        super().__init__(params)

    def fit(self, X_train: np.ndarray, y_train_phys: np.ndarray, epochs: int = 80, lr: float = 2e-3, seed: int = 42) -> None:
        import torch
        import torch.nn as nn

        torch.manual_seed(seed)
        X = np.asarray(X_train, dtype=np.float32)
        Y = np.asarray(y_train_phys, dtype=np.float64) / self._scale[None, :]
        self._x_mean = X.mean(axis=0)
        self._x_std = np.maximum(X.std(axis=0), 1e-4)
        Xn = (X - self._x_mean) / self._x_std

        dev = torch.device(self.device_str)
        net = nn.Sequential(
            nn.Linear(self.d_in, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.LayerNorm(self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, 6),
        ).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.SmoothL1Loss()

        xt = torch.from_numpy(Xn).to(dev)
        yt = torch.from_numpy(Y.astype(np.float32)).to(dev)
        net.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = loss_fn(net(xt), yt)
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        self._net = net

    def predict_residual(self, state20: np.ndarray, r_obs: np.ndarray, dt: float) -> tuple[np.ndarray, float, float]:
        if self._net is None:
            return np.zeros(6, dtype=np.float64), 0.0, 0.0
        import torch

        rpm_cur = self.prev_rpm if self.prev_rpm is not None else np.full(4, float(self.params["hover_rpm"]))
        feat = extract_residual_features(
            state20, rpm_cur, self.r_prev, self.ema5, self.ema20, self.r_prev - self.r_prev2, self.params
        )
        fn = (feat - self._x_mean) / self._x_std
        with torch.no_grad():
            xt = torch.from_numpy(fn[None, :]).to(self.device_str)
            y_norm = self._net(xt).squeeze(0).detach().cpu().numpy().astype(np.float64)
        return y_norm * self._scale, self.gamma_lin, self.gamma_rot


class StaticLGBMResidual(_BaseAdaptiveController):
    """Offline MultiOutputRegressor(LGBMRegressor) residual baseline."""

    def __init__(
        self,
        n_estimators: int = 120,
        gamma_lin: float = 0.90,
        gamma_rot: float = 0.35,
        n_jobs: int = 1,
        params: dict[str, Any] = CF2X_PARAMS,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.gamma_lin = float(gamma_lin)
        self.gamma_rot = float(gamma_rot)
        self.n_jobs = int(n_jobs)
        self._model: Any = None
        self._scale = get_residual_scale_6d(params)
        super().__init__(params)

    def fit(self, X_train: np.ndarray, y_train_phys: np.ndarray, seed: int = 42) -> None:
        from lightgbm import LGBMRegressor
        from sklearn.multioutput import MultiOutputRegressor

        Y = np.asarray(y_train_phys, dtype=np.float64) / self._scale[None, :]
        base = LGBMRegressor(
            n_estimators=self.n_estimators,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=self.n_jobs,
            verbose=-1,
        )
        self._model = MultiOutputRegressor(base)
        self._model.fit(np.asarray(X_train, dtype=np.float32), Y)

    def predict_residual(self, state20: np.ndarray, r_obs: np.ndarray, dt: float) -> tuple[np.ndarray, float, float]:
        if self._model is None:
            return np.zeros(6, dtype=np.float64), 0.0, 0.0
        rpm_cur = self.prev_rpm if self.prev_rpm is not None else np.full(4, float(self.params["hover_rpm"]))
        feat = extract_residual_features(
            state20, rpm_cur, self.r_prev, self.ema5, self.ema20, self.r_prev - self.r_prev2, self.params
        )
        y_norm = self._model.predict(feat[None, :])[0].astype(np.float64)
        return y_norm * self._scale, self.gamma_lin, self.gamma_rot
