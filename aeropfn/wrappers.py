"""MuJoCo-drones-gym perturbation & sensor-noise environment wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.spatial.transform import Rotation


# Verified Crazyflie 2.X physical parameters matching phase0_t4_probe.json
CF2X_PARAMS: dict[str, Any] = {
    "mass_kg": 0.027,
    "gravity": 9.81,
    "kf": 3.16e-10,
    "km": 7.94e-12,
    "arm_l": 0.0397,
    "thrust2weight": 2.25,
    "ixx": 1.4e-5,
    "iyy": 1.4e-5,
    "izz": 2.17e-5,
}
CF2X_PARAMS["hover_rpm"] = float(
    np.sqrt((CF2X_PARAMS["mass_kg"] * CF2X_PARAMS["gravity"]) / (4.0 * CF2X_PARAMS["kf"]))
)
CF2X_PARAMS["max_rpm"] = float(
    np.sqrt(
        (CF2X_PARAMS["thrust2weight"] * CF2X_PARAMS["mass_kg"] * CF2X_PARAMS["gravity"])
        / (4.0 * CF2X_PARAMS["kf"])
    )
)


@dataclass(frozen=True)
class SensorNoiseConfig:
    """Realistic onboard IMU / state-estimator noise profile (Table 4)."""

    enabled: bool = True
    pos_std_m: float = 0.01          # 1 cm position noise
    vel_std_mps: float = 0.05        # 5 cm/s velocity noise
    rpy_std_rad: float = float(np.deg2rad(1.0))  # 1 deg attitude noise
    gyro_std_rps: float = 0.05       # 0.05 rad/s angular rate noise


@dataclass(frozen=True)
class PerturbationSchedule:
    """Time-scheduled physical perturbations (mass jump, rotor fault, wind)."""

    name: str = "nominal"
    wind_builder: Callable[[], Any] | None = None
    payload_trigger_s: float | None = None
    payload_scale: float = 1.0
    rotor_fault_trigger_s: float | None = None
    rotor_efficiency: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)


def quat_wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def quat_xyzw_to_wxyz(q_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(q_xyzw, dtype=np.float64)
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def add_sensor_noise(
    state20: np.ndarray,
    rng: np.random.Generator,
    cfg: SensorNoiseConfig = SensorNoiseConfig(),
) -> np.ndarray:
    """Inject Table-4 Gaussian sensor noise while preserving [w,x,y,z] & RPY consistency."""
    s = np.asarray(state20, dtype=np.float64).copy()
    if not cfg.enabled:
        return s

    s[0:3] += rng.normal(0.0, cfg.pos_std_m, size=3)
    rpy_noisy = s[7:10] + rng.normal(0.0, cfg.rpy_std_rad, size=3)
    s[7:10] = rpy_noisy
    q_xyzw = Rotation.from_euler("xyz", rpy_noisy).as_quat()
    s[3:7] = quat_xyzw_to_wxyz(q_xyzw)
    s[10:13] += rng.normal(0.0, cfg.vel_std_mps, size=3)
    s[13:16] += rng.normal(0.0, cfg.gyro_std_rps, size=3)
    return s


class AeroPerturbationWrapper:
    """Wraps MuJoCo-drones-gym with state-preserving payload steps, rotor faults, wind & noise.

    Notes
    -----
    - ``HoverAviary._preprocessAction`` normally clips RPMs to ``HOVER_RPM * (1 +/- 0.05)``
      (only +/-10% thrust), making +40% payload or -30% rotor faults physically impossible.
      When ``allow_full_rpm=True`` (default), we route raw commanded RPMs in ``[0, MAX_RPM]``
      through motor-efficiency scaling ``sqrt(eta_i)`` into MuJoCo while leaving ``env.M``
      untouched (zero ground-truth mass leakage).
    """

    def __init__(
        self,
        env: Any,
        schedule: PerturbationSchedule | None = None,
        noise_cfg: SensorNoiseConfig | None = None,
        allow_full_rpm: bool = True,
    ) -> None:
        self.env = env
        self.schedule = schedule or PerturbationSchedule()
        self.noise_cfg = noise_cfg or SensorNoiseConfig()
        self.allow_full_rpm = allow_full_rpm

        import mujoco

        self._mujoco = mujoco
        self._body_id = mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_BODY, "drone0")
        self._orig_mass = float(self.env.model.body_mass[self._body_id])
        self._orig_inertia = np.array(self.env.model.body_inertia[self._body_id], dtype=np.float64).copy()

        self._rng = np.random.default_rng(0)
        self._step_idx = 0
        self._payload_applied = False
        self._rotor_applied = False
        self._active_eta = np.ones(4, dtype=np.float64)
        self._active_mass_scale = 1.0
        self.last_cmd_rpm = np.full(4, float(self.env.HOVER_RPM), dtype=np.float64)

        if self.allow_full_rpm:
            self._install_full_rpm_hook()

    def _install_full_rpm_hook(self) -> None:
        wrapper = self

        def _full_rpm_preprocess(action: Any) -> np.ndarray:
            rpm_cmd = np.clip(np.asarray(action, dtype=np.float64).reshape(wrapper.env.NUM_DRONES, 4), 0.0, wrapper.env.MAX_RPM)
            wrapper.last_cmd_rpm = rpm_cmd[0].copy()
            rpm_eff = np.clip(rpm_cmd * np.sqrt(wrapper._active_eta)[None, :], 0.0, wrapper.env.MAX_RPM)
            return rpm_eff

        self.env._preprocessAction = _full_rpm_preprocess

    @property
    def dt(self) -> float:
        return 1.0 / float(self.env.CTRL_FREQ)

    def _restore_nominal_body(self) -> None:
        mj = self._mujoco
        self.env.model.body_mass[self._body_id] = self._orig_mass
        self.env.model.body_inertia[self._body_id] = self._orig_inertia.copy()
        mj.mj_setConst(self.env.model, self.env.data)

    def _apply_payload_scale(self, scale: float) -> None:
        """Mutate MuJoCo body mass/inertia in-flight without teleporting qpos or leaking to env.M."""
        mj = self._mujoco
        spec = mj.mjtState.mjSTATE_FULLPHYSICS
        state_buf = np.empty(mj.mj_stateSize(self.env.model, spec), dtype=np.float64)
        mj.mj_getState(self.env.model, self.env.data, state_buf, spec)
        self.env.model.body_mass[self._body_id] = self._orig_mass * float(scale)
        self.env.model.body_inertia[self._body_id] = self._orig_inertia * float(scale)
        mj.mj_setConst(self.env.model, self.env.data)
        mj.mj_setState(self.env.model, self.env.data, state_buf, spec)
        mj.mj_forward(self.env.model, self.env.data)

    def reset(self, seed: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
        self._rng = np.random.default_rng(10_000 + int(seed))
        self._step_idx = 0
        self._payload_applied = False
        self._rotor_applied = False
        self._active_eta = np.ones(4, dtype=np.float64)
        self._active_mass_scale = 1.0
        self.last_cmd_rpm = np.full(4, float(self.env.HOVER_RPM), dtype=np.float64)

        self._restore_nominal_body()
        obs, info = self.env.reset(seed=int(seed))

        if self.schedule.wind_builder is not None:
            wind_cfg = self.schedule.wind_builder()
            self.env.set_wind(wind_cfg)
            if getattr(self.env, "_wind_field", None) is not None:
                self.env._wind_field.reset(seed=20_000 + int(seed))
        else:
            from multi_drone_mujoco.wrappers.wind import WindConfig, WindModel

            self.env.set_wind(WindConfig(model=WindModel.NONE))

        true_state = self.env._getDroneStateVector(0).copy()
        noisy_state = add_sensor_noise(true_state, self._rng, self.noise_cfg)
        out_info = dict(info)
        out_info.update(
            {
                "raw_obs": obs,
                "true_state": true_state,
                "noisy_state": noisy_state,
                "t_sim_s": 0.0,
                "active_eta": self._active_eta.copy(),
                "active_mass_scale": self._active_mass_scale,
                "crashed": False,
            }
        )
        return noisy_state, out_info

    def step(self, rpm_cmd: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        t_sim_s = float(self._step_idx) * self.dt
        if (
            not self._payload_applied
            and self.schedule.payload_trigger_s is not None
            and t_sim_s >= float(self.schedule.payload_trigger_s) - 1e-9
        ):
            self._apply_payload_scale(self.schedule.payload_scale)
            self._active_mass_scale = float(self.schedule.payload_scale)
            self._payload_applied = True

        if (
            not self._rotor_applied
            and self.schedule.rotor_fault_trigger_s is not None
            and t_sim_s >= float(self.schedule.rotor_fault_trigger_s) - 1e-9
        ):
            self._active_eta = np.asarray(self.schedule.rotor_efficiency, dtype=np.float64).copy()
            self._rotor_applied = True

        obs, reward, terminated, truncated, info = self.env.step(np.asarray(rpm_cmd, dtype=np.float64))
        self._step_idx += 1

        true_state = self.env._getDroneStateVector(0).copy()
        noisy_state = add_sensor_noise(true_state, self._rng, self.noise_cfg)

        out_info = dict(info)
        out_info.update(
            {
                "raw_obs": obs,
                "true_state": true_state,
                "noisy_state": noisy_state,
                "t_sim_s": float(self._step_idx) * self.dt,
                "active_eta": self._active_eta.copy(),
                "active_mass_scale": self._active_mass_scale,
                "crashed": bool(terminated),
                "cmd_rpm": self.last_cmd_rpm.copy(),
            }
        )
        return noisy_state, float(reward), bool(terminated), bool(truncated), out_info
