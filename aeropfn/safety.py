"""Uncertainty-aware safety gating and sub-millisecond CF2X rotor fault isolation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np

from aeropfn.baselines import CF2X_MIXER_B_INV, RESIDUAL_SCALE_6D, build_cf2x_mixer, quat_wxyz_to_matrix
from aeropfn.wrappers import CF2X_PARAMS


@dataclass(frozen=True)
class SafetyReport:
    u_max: float
    z_innov: float
    gamma_res: float
    vel_scale: float
    asym_deficit: float
    rotor_fault_alert: bool
    suspected_motor: int | None
    motor_deficits_n: tuple[float, float, float, float]
    eta_hat: tuple[float, float, float, float]
    eval_latency_ms: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "u_max": float(self.u_max),
            "z_innov": float(self.z_innov),
            "gamma_res": float(self.gamma_res),
            "vel_scale": float(self.vel_scale),
            "asym_deficit": float(self.asym_deficit),
            "rotor_fault_alert": bool(self.rotor_fault_alert),
            "suspected_motor": self.suspected_motor,
            "motor_deficits_n": [float(v) for v in self.motor_deficits_n],
            "eta_hat": [float(v) for v in self.eta_hat],
            "eval_latency_ms": float(self.eval_latency_ms),
        }


class UncertaintySafetySupervisor:
    """Calibrated conformal-interval safety supervisor & B_inv per-motor fault isolator.

    Uses verified CF2X mixer B_inv signs:
      T   : [+, +, +, +]
      tx  : [+, +, -, -]
      ty  : [-, +, +, -]
      tz  : [-, +, -, +]
    """

    def __init__(
        self,
        sigma_nom: np.ndarray | None = None,
        u_gate: float = 3.0,
        gamma_min: float = 0.25,
        asym_thresh: float = 0.15,
        persistence_steps: int = 2,
        params: dict[str, Any] = CF2X_PARAMS,
    ) -> None:
        self.params = dict(params)
        _, self.B_inv = build_cf2x_mixer(params)
        if sigma_nom is None:
            self.sigma_nom = RESIDUAL_SCALE_6D * 0.15
        else:
            self.sigma_nom = np.maximum(np.asarray(sigma_nom, dtype=np.float64), 1e-9)
        self.u_gate = float(u_gate)
        self.gamma_min = float(gamma_min)
        self.asym_thresh = float(asym_thresh)
        self.persistence_steps = int(persistence_steps)
        self.reset()

    def reset(self) -> None:
        self._motor_streak = 0
        self._last_candidate: int | None = None
        self.rotor_fault_alert = False
        self.suspected_motor: int | None = None
        self.eta_hat = np.ones(4, dtype=np.float64)

    def isolate_motor_once(
        self,
        state20: np.ndarray,
        rpm_prev: np.ndarray,
        residual_6d: np.ndarray,
    ) -> tuple[int, float, np.ndarray, np.ndarray]:
        """Project body-frame thrust & torque residual via B_inv into 4 individual motor deficits (N)."""
        R_bw = quat_wxyz_to_matrix(state20[3:7])
        r_lin_w = np.asarray(residual_6d[:3], dtype=np.float64)
        tau_b = np.asarray(residual_6d[3:6], dtype=np.float64)
        r_lin_b = R_bw.T @ r_lin_w
        delta_T_b = float(self.params["mass_kg"]) * float(r_lin_b[2])
        delta_wrench = np.array([delta_T_b, tau_b[0], tau_b[1], tau_b[2]], dtype=np.float64)
        df = self.B_inv @ delta_wrench  # (4,) N

        f_nom = float(self.params["kf"]) * (np.asarray(rpm_prev, dtype=np.float64) ** 2)
        f_mean = max(float(np.mean(f_nom)), 0.25 * float(self.params["mass_kg"]) * float(self.params["gravity"]))
        asym_deficit = float((np.median(df) - np.min(df)) / f_mean)
        cand = int(np.argmin(df))
        return cand, asym_deficit, df, f_nom

    def evaluate(
        self,
        state20: np.ndarray,
        rpm_prev: np.ndarray,
        r_obs: np.ndarray,
        r_hat: np.ndarray,
        q10: np.ndarray,
        q90: np.ndarray,
        r_obs_raw: np.ndarray | None = None,
    ) -> SafetyReport:
        t0 = time.perf_counter()
        width = np.maximum(np.asarray(q90, dtype=np.float64) - np.asarray(q10, dtype=np.float64), 0.0)
        u_max = float(np.max(width / self.sigma_nom))

        z_scale = np.maximum(width / 2.56, 0.5 * self.sigma_nom)
        z_innov = float(np.max(np.abs(np.asarray(r_obs, dtype=np.float64) - np.asarray(r_hat, dtype=np.float64)) / z_scale))

        # Wait until persistence filter decides rotor_fault_alert; once B_inv decouples g_rot=0, gate g_lin on linear uncertainty
        r_for_iso = r_obs if r_obs_raw is None else r_obs_raw
        cand, asym_def, df, f_sent = self.isolate_motor_once(state20, rpm_prev, r_for_iso)
        if asym_def >= self.asym_thresh:
            if self._last_candidate is None or cand == self._last_candidate:
                self._motor_streak += 1
            else:
                self._motor_streak = 1
            self._last_candidate = cand
        else:
            self._motor_streak = max(0, self._motor_streak - 1)
            if self._motor_streak == 0:
                self._last_candidate = None

        if not self.rotor_fault_alert and self._motor_streak >= self.persistence_steps:
            self.rotor_fault_alert = True
            self.suspected_motor = cand

        u_gate_eff = float(np.max(width[:3] / self.sigma_nom[:3])) if self.rotor_fault_alert else u_max
        excess = u_gate_eff - self.u_gate
        gate = 1.0 / (1.0 + math.exp(min(30.0, max(-30.0, 1.5 * excess))))
        gamma_res = float(self.gamma_min + (1.0 - self.gamma_min) * gate)
        vel_scale = float(np.clip(1.0 / (1.0 + 0.15 * max(0.0, excess)), 0.45, 1.0))

        # Track isolated faulty motor multiplicative thrust factor eta_hat = 1 + df / f_sent
        if self.rotor_fault_alert and self.suspected_motor is not None:
            mi = self.suspected_motor
            if asym_def >= 0.08 and cand == mi:
                eta_est = float(np.clip(1.0 + df[mi] / max(f_sent[mi], 1e-6), 0.45, 1.0))
                self.eta_hat[mi] = eta_est if self.eta_hat[mi] > 0.999 else (0.35 * self.eta_hat[mi] + 0.65 * eta_est)
            vel_scale = min(vel_scale, 0.70)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return SafetyReport(
            u_max=u_max,
            z_innov=z_innov,
            gamma_res=gamma_res,
            vel_scale=vel_scale,
            asym_deficit=asym_def,
            rotor_fault_alert=self.rotor_fault_alert,
            suspected_motor=self.suspected_motor,
            motor_deficits_n=(float(df[0]), float(df[1]), float(df[2]), float(df[3])),
            eta_hat=(float(self.eta_hat[0]), float(self.eta_hat[1]), float(self.eta_hat[2]), float(self.eta_hat[3])),
            eval_latency_ms=dt_ms,
        )
