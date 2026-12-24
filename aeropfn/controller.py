"""AeroPFN real-time stacked TabPFN-3.5-Fast controllers (Direct, Meta, Online)."""

from __future__ import annotations

from collections import deque
import time
from typing import Any

import numpy as np

from aeropfn.baselines import (
    NominalDSLPID,
    _BaseAdaptiveController,
    extract_online_features,
    extract_residual_features,
    get_residual_scale_6d,
)
from aeropfn.safety import UncertaintySafetySupervisor
from aeropfn.wrappers import CF2X_PARAMS


def stack_multidim_context(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack (N, D_f) features and (N, D_t) targets into 1-call stacked (N*D_t, D_f+1) arrays."""
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.float32)
    if y_arr.ndim == 1:
        y_arr = y_arr[:, None]
    n_rows, d_t = y_arr.shape
    X_rep = np.repeat(X_arr, d_t, axis=0)
    dim_col = np.tile(np.arange(d_t, dtype=np.float32), n_rows)[:, None]
    X_stacked = np.hstack([X_rep, dim_col]).astype(np.float32)
    y_stacked = y_arr.reshape(-1).astype(np.float32)
    return X_stacked, y_stacked


def stack_single_query(x_feat: np.ndarray, n_targets: int) -> np.ndarray:
    """Replicate a single feature vector (D_f,) across n_targets for 1 GPU call."""
    x_arr = np.asarray(x_feat, dtype=np.float32).reshape(1, -1)
    X_q = np.repeat(x_arr, n_targets, axis=0)
    dim_col = np.arange(n_targets, dtype=np.float32)[:, None]
    return np.hstack([X_q, dim_col]).astype(np.float32)


class StackedTabPFNController:
    """Low-latency GPU TabPFN-3.5-Fast wrapper predicting multi-target mean + quantiles in ONE call."""

    def __init__(
        self,
        n_targets: int = 6,
        device: str = "cuda",
        fit_mode: str = "fit_with_cache",
        enable_torch_compile: bool = True,
        quantiles: tuple[float, float, float] = (0.1, 0.5, 0.9),
        shared_models: Any | None = None,
    ) -> None:
        self.n_targets = int(n_targets)
        self.device = device
        self.fit_mode = fit_mode
        self.enable_torch_compile = bool(enable_torch_compile)
        self.quantiles = list(quantiles)
        self._shared_models = shared_models
        self._reg: Any = None

    def _build_regressor(self) -> Any:
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion

        kwargs: dict[str, Any] = {
            "device": self.device,
            "n_estimators": 1,
            "fit_mode": self.fit_mode,
            "inference_precision": "autocast",
            "kv_cache_precision": "int8" if self.fit_mode == "fit_with_cache" else None,
            "memory_saving_mode": False,
            "enable_torch_compile": self.enable_torch_compile,
        }
        reg = TabPFNRegressor.create_default_for_version(ModelVersion.V3_5_FAST, **kwargs)
        if self._shared_models is not None and hasattr(reg, "models_"):
            reg.models_ = self._shared_models
        return reg

    def get_shared_models(self) -> Any:
        if self._reg is not None and hasattr(self._reg, "models_"):
            return self._reg.models_
        return self._shared_models

    def fit(self, X: np.ndarray, y: np.ndarray) -> float:
        """Fit stacked KV cache on (N, D_f), (N, D_t); returns elapsed fit milliseconds."""
        if self._reg is None:
            self._reg = self._build_regressor()
        X_s, y_s = stack_multidim_context(X, y)
        t0 = time.perf_counter()
        self._reg.fit(X_s, y_s)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if hasattr(self._reg, "models_"):
            self._shared_models = self._reg.models_
        return dt_ms

    def predict_one(self, x_feat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return (mean, q10, q90, latency_ms) in one GPU call for n_targets outputs."""
        if self._reg is None:
            raise RuntimeError("StackedTabPFNController must be fitted before predict_one()")
        X_q = stack_single_query(x_feat, self.n_targets)
        t0 = time.perf_counter()
        out = self._reg.predict(X_q, output_type="main", quantiles=self.quantiles)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        mean = np.asarray(out["mean"], dtype=np.float64)
        qs = np.asarray(out["quantiles"], dtype=np.float64)
        return mean, qs[0], qs[-1], dt_ms


class AeroPFNDirectController:
    """Pure end-to-end TabPFN behavioral-cloning flight controller (zero PID)."""

    def __init__(
        self,
        tabpfn_wrapper: StackedTabPFNController,
        params: dict[str, Any] = CF2X_PARAMS,
    ) -> None:
        self.tabpfn = tabpfn_wrapper
        self.params = dict(params)
        self.hover_rpm = float(params["hover_rpm"])
        self.max_rpm = float(params["max_rpm"])

    @staticmethod
    def build_features(state20: np.ndarray, target_pos: np.ndarray, target_yaw: float = 0.0) -> np.ndarray:
        pos_e = np.asarray(target_pos, dtype=np.float64) - np.asarray(state20[0:3], dtype=np.float64)
        rpy = np.asarray(state20[7:10], dtype=np.float64).copy()
        rpy[2] = ((target_yaw - rpy[2] + np.pi) % (2.0 * np.pi)) - np.pi
        vel = np.asarray(state20[10:13], dtype=np.float64)
        ang_v = np.asarray(state20[13:16], dtype=np.float64)
        return np.concatenate([pos_e, rpy, vel, ang_v]).astype(np.float32)

    def fit_demos(self, X_demo: np.ndarray, rpm_demo: np.ndarray) -> float:
        y_norm = (np.asarray(rpm_demo, dtype=np.float32) / self.hover_rpm) - 1.0
        return self.tabpfn.fit(X_demo, y_norm)

    def step(self, state20: np.ndarray, target_pos: np.ndarray, target_yaw: float = 0.0) -> tuple[np.ndarray, dict[str, Any]]:
        feat = self.build_features(state20, target_pos, target_yaw)
        mean_norm, q10, q90, lat_ms = self.tabpfn.predict_one(feat)
        rpm = np.clip((1.0 + mean_norm) * self.hover_rpm, 0.0, self.max_rpm)
        return rpm, {"latency_ms": lat_ms, "spread": float(np.max(q90 - q10))}


class AeroPFNMetaController(_BaseAdaptiveController):
    """Static KV-cached multi-regime TabPFN-3.5-Fast residual controller (zero mid-flight refit)."""

    def __init__(
        self,
        tabpfn_wrapper: StackedTabPFNController,
        gamma_lin: float = 0.90,
        gamma_rot: float = 0.35,
        safety: UncertaintySafetySupervisor | None = None,
        params: dict[str, Any] = CF2X_PARAMS,
    ) -> None:
        self.tabpfn = tabpfn_wrapper
        self.gamma_lin = float(gamma_lin)
        self.gamma_rot = float(gamma_rot)
        self.safety = safety
        self._scale = get_residual_scale_6d(params)
        self.last_step_info: dict[str, Any] = {}
        super().__init__(params)

    def fit_meta(self, X_meta: np.ndarray, y_meta_phys: np.ndarray) -> float:
        Y_norm = np.asarray(y_meta_phys, dtype=np.float64) / self._scale[None, :]
        return self.tabpfn.fit(X_meta, Y_norm)

    def reset(self) -> None:
        super().reset()
        if self.safety is not None:
            self.safety.reset()
        self.last_step_info = {}

    def predict_residual(self, state20: np.ndarray, r_obs: np.ndarray, dt: float) -> tuple[np.ndarray, float, float]:
        rpm_cur = self.prev_rpm if self.prev_rpm is not None else np.full(4, float(self.params["hover_rpm"]))
        feat = extract_residual_features(
            state20, rpm_cur, self.r_prev, self.ema5, self.ema20, self.r_prev - self.r_prev2, self.params
        )
        m_n, q10_n, q90_n, lat_ms = self.tabpfn.predict_one(feat)
        r_hat = m_n * self._scale
        q10 = q10_n * self._scale
        q90 = q90_n * self._scale

        g_lin, g_rot = self.gamma_lin, self.gamma_rot
        safety_status = {}
        if self.safety is not None and self.step_count >= 2:
            rep = self.safety.evaluate(state20, rpm_cur, r_obs, r_hat, q10, q90, r_obs_raw=self.r_prev_raw)
            g_lin *= rep.gamma_res
            g_rot = 0.0 if rep.rotor_fault_alert else (g_rot * rep.gamma_res)
            safety_status = rep.as_dict()

        self.last_step_info = {"latency_ms": lat_ms, "q10": q10, "q90": q90, **safety_status}
        return r_hat, g_lin, g_rot


class AeroPFNOnlineController(_BaseAdaptiveController):
    """Rolling fixed-shape K=50 (N=300 stacked) TabPFN-3.5-Fast adapter with honest 10-step refit delay."""

    def __init__(
        self,
        active_tabpfn: StackedTabPFNController,
        standby_tabpfn: StackedTabPFNController,
        X_bootstrap: np.ndarray,
        y_bootstrap_phys: np.ndarray,
        buffer_k: int = 30,
        refit_delay_steps: int = 8,
        periodic_refit_steps: int = 16,
        z_innov_thresh: float = 3.5,
        gamma_lin: float = 0.90,
        gamma_rot: float = 0.35,
        safety: UncertaintySafetySupervisor | None = None,
        params: dict[str, Any] = CF2X_PARAMS,
    ) -> None:
        self.active_tabpfn = active_tabpfn
        self.standby_tabpfn = standby_tabpfn
        self.X_boot = np.asarray(X_bootstrap[-buffer_k:], dtype=np.float32).copy()
        self._scale = get_residual_scale_6d(params)
        self.Y_boot_norm = (np.asarray(y_bootstrap_phys[-buffer_k:], dtype=np.float64) / self._scale[None, :]).astype(np.float32)
        if len(self.X_boot) < buffer_k:
            raise ValueError(f"Bootstrap buffer must have >= {buffer_k} rows, got {len(self.X_boot)}")
        self.buffer_k = int(buffer_k)
        self.refit_delay_steps = int(refit_delay_steps)
        self.periodic_refit_steps = int(periodic_refit_steps)
        self.z_innov_thresh = float(z_innov_thresh)
        self.gamma_lin = float(gamma_lin)
        self.gamma_rot = float(gamma_rot)
        self.safety = safety
        self.last_step_info: dict[str, Any] = {}
        super().__init__(params)

    def reset(self) -> None:
        super().reset()
        if self.safety is not None:
            self.safety.reset()
        self.buf_X: deque[np.ndarray] = deque(list(self.X_boot), maxlen=self.buffer_k)
        self.buf_Y: deque[np.ndarray] = deque(list(self.Y_boot_norm), maxlen=self.buffer_k)
        self._last_feat: np.ndarray | None = None
        self._last_r_hat: np.ndarray | None = None
        self._last_q10: np.ndarray | None = None
        self._last_q90: np.ndarray | None = None
        self._pending_swap_step: int | None = None
        self._steps_since_refit = 0
        self._post_shock_followups = 0
        self.refit_count = 0
        self.refit_latencies_ms: list[float] = []
        self.active_tabpfn.fit(np.stack(self.buf_X), np.stack(self.buf_Y))
        self.last_step_info = {}

    def predict_residual(self, state20: np.ndarray, r_obs: np.ndarray, dt: float) -> tuple[np.ndarray, float, float]:
        # Push completed transition (feat_{t-1} -> r_obs_t) into fixed K=50 rolling window
        if self._last_feat is not None and self.step_count > 0:
            self.buf_X.append(self._last_feat)
            self.buf_Y.append((r_obs / self._scale).astype(np.float32))

        # Apply delayed pending KV-cache controller swap once 10 control steps (417 ms) have elapsed
        if self._pending_swap_step is not None and self.step_count >= self._pending_swap_step:
            self.active_tabpfn, self.standby_tabpfn = self.standby_tabpfn, self.active_tabpfn
            self._pending_swap_step = None
            self._steps_since_refit = 0

        rpm_cur = self.prev_rpm if self.prev_rpm is not None else np.full(4, float(self.params["hover_rpm"]))
        feat_now = extract_online_features(state20, rpm_cur, self.params)
        self._last_feat = feat_now

        m_n, q10_n, q90_n, lat_ms = self.active_tabpfn.predict_one(feat_now)
        r_hat = m_n * self._scale
        q10 = q10_n * self._scale
        q90 = q90_n * self._scale

        z_innov = 0.0
        g_lin, g_rot = self.gamma_lin, self.gamma_rot
        safety_status: dict[str, Any] = {}
        if self.safety is not None and self.step_count >= 2:
            r_pred_prev = r_hat if self._last_r_hat is None else self._last_r_hat
            q10_prev = q10 if self._last_q10 is None else self._last_q10
            q90_prev = q90 if self._last_q90 is None else self._last_q90
            rep = self.safety.evaluate(state20, rpm_cur, r_obs, r_pred_prev, q10_prev, q90_prev, r_obs_raw=self.r_prev_raw)
            z_innov = rep.z_innov
            g_lin *= rep.gamma_res
            g_rot = 0.0 if rep.rotor_fault_alert else (g_rot * rep.gamma_res)
            safety_status = rep.as_dict()
        elif self.step_count > 0 and self._last_r_hat is not None:
            spread = np.maximum(0.5 * (self._last_q90 - self._last_q10), 0.1 * self._scale)
            z_innov = float(np.max(np.abs(r_obs - self._last_r_hat) / spread))

        self._steps_since_refit += 1
        shock = z_innov > self.z_innov_thresh
        if shock:
            self._post_shock_followups = 2
        # Event-triggered, follow-up shock flush, or periodic async refit on fixed (K=30 -> N=180) buffer
        need_refit = shock or self._steps_since_refit >= self.periodic_refit_steps or (
            self._post_shock_followups > 0 and self._steps_since_refit >= 6
        )
        if (
            self.step_count >= 5
            and self._pending_swap_step is None
            and need_refit
        ):
            if self._post_shock_followups > 0 and not shock:
                self._post_shock_followups -= 1
            refit_ms = self.standby_tabpfn.fit(np.stack(self.buf_X), np.stack(self.buf_Y))
            self.refit_latencies_ms.append(float(refit_ms))
            self.refit_count += 1
            self._pending_swap_step = self.step_count + self.refit_delay_steps

        self._last_r_hat = r_hat
        self._last_q10 = q10
        self._last_q90 = q90
        self.last_step_info = {
            "latency_ms": lat_ms,
            "refit_pending": self._pending_swap_step is not None,
            "refit_count": self.refit_count,
            "q10": q10,
            "q90": q90,
            "z_innov_step": z_innov,
            **safety_status,
        }
        return r_hat, g_lin, g_rot
