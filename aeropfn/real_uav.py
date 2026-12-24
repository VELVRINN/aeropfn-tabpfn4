"""Real physical UAV telemetry loaders & zero-leakage splitters (Caltech Neural-Fly & CMU ALFA).

License note:
    Caltech Neural-Fly data (aerorobotics/neural-fly, commit 0ed5024) is strictly
    personal/educational use only. Raw CSVs must stay inside gitignored ``data/raw/``
    and must NEVER be committed, cached in tracked folders, or redistributed.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import glob
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


# Wind tunnel calibration from aerorobotics/neural-fly README.md
NEURAL_FLY_WIND_MPS: dict[str, float] = {
    "nowind": 0.0,
    "10wind": 1.3,
    "20wind": 2.5,
    "30wind": 3.7,
    "35wind": 4.2,
    "40wind": 4.9,
    "50wind": 6.1,
    "70wind": 8.5,
    "70p20sint": 8.5,  # 8.5 + 2.4 * sin(t) m/s dynamic gust
    "100wind": 12.1,
}

# Physical platform specs from O'Connell et al. (Science Robotics 2022) & training-and-validation.ipynb
NEURAL_FLY_VEHICLES: dict[str, dict[str, float]] = {
    "custom": {"mass_kg": 2.53, "hover_pwm": 910.0},
    "intel": {"mass_kg": 1.47, "hover_pwm": 1675.0},
}

ALFA_TRAIN_DATES = ("2018-07-18", "2018-07-30", "2018-09-11")
ALFA_TEST_DATES = ("2018-10-05", "2018-10-18")


@dataclass(frozen=True)
class NeuralFlyFlight:
    """Verified single Neural-Fly flight sequence in numeric arrays."""

    flight_id: str
    split_folder: str
    vehicle: str
    trajectory: str
    method: str
    condition: str
    wind_mps: float
    is_dynamic_gust: bool
    mass_kg: float
    t: np.ndarray
    sample_idx: np.ndarray
    X: np.ndarray
    y_fa: np.ndarray
    feature_names: tuple[str, ...]
    quat_xyzw_max_R_err: float
    quat_wxyz_max_R_err: float


def parse_neural_fly_filename(csv_path: str | Path) -> dict[str, str]:
    """Parse ``<vehicle>_<trajectory>_<method>_<condition>.csv`` metadata."""
    p = Path(csv_path)
    stem = p.stem
    parts = stem.split("_")
    if len(parts) < 4:
        raise ValueError(f"Unexpected Neural-Fly filename format: {p.name}")
    return {
        "flight_id": stem,
        "split_folder": p.parent.name,
        "vehicle": parts[0],
        "trajectory": parts[1],
        "method": parts[2],
        "condition": "_".join(parts[3:]),
    }


def _parse_vec_col(series: pd.Series) -> np.ndarray:
    return np.asarray([ast.literal_eval(v) if isinstance(v, str) else v for v in series], dtype=np.float64)


def verify_quaternion_order(q: np.ndarray, R: np.ndarray) -> tuple[float, float]:
    """Compare ``[x,y,z,w]`` vs ``[w,x,y,z]`` quaternion ordering against logged ``R``."""
    R_xyzw = Rotation.from_quat(q).as_matrix()
    R_wxyz = Rotation.from_quat(np.roll(q, -1, axis=1)).as_matrix()
    err_xyzw = float(np.max(np.abs(R_xyzw - R)))
    err_wxyz = float(np.max(np.abs(R_wxyz - R)))
    if err_xyzw >= 5e-3 or err_wxyz <= err_xyzw:
        raise ValueError(
            f"Quaternion order verification failed: err_xyzw={err_xyzw:.4e}, err_wxyz={err_wxyz:.4e}"
        )
    return err_xyzw, err_wxyz


def load_neural_fly_flight(
    csv_path: str | Path,
    scale_intel_pwm_to_custom: bool = True,
) -> NeuralFlyFlight:
    """Load and validate one Neural-Fly CSV with shared cross-vehicle causal features."""
    meta = parse_neural_fly_filename(csv_path)
    df = pd.read_csv(csv_path)

    t = df["t"].to_numpy(dtype=np.float64)
    v = _parse_vec_col(df["v"])
    q = _parse_vec_col(df["q"])
    R = _parse_vec_col(df["R"])
    pwm = _parse_vec_col(df["pwm"])
    fa = _parse_vec_col(df["fa"])

    err_xyzw, err_wxyz = verify_quaternion_order(q, R)

    veh = meta["vehicle"]
    if veh not in NEURAL_FLY_VEHICLES:
        raise ValueError(f"Unknown Neural-Fly vehicle '{veh}' in {csv_path}")
    cond = meta["condition"]
    if cond not in NEURAL_FLY_WIND_MPS:
        raise ValueError(f"Unknown Neural-Fly condition '{cond}' in {csv_path}")

    # Match utils.format_data convention: pwm / 1000 * hover_pwm_ratio
    hover_pwm_ratio = 1.0
    if scale_intel_pwm_to_custom and veh != "custom":
        hover_pwm_ratio = NEURAL_FLY_VEHICLES["custom"]["hover_pwm"] / NEURAL_FLY_VEHICLES[veh]["hover_pwm"]
    pwm_scaled = (pwm / 1000.0) * hover_pwm_ratio

    # Physical kinematics from R and v (strictly instantaneous, zero future lookahead)
    v_norm = np.linalg.norm(v, axis=1, keepdims=True)
    pwm_mean = np.mean(pwm_scaled, axis=1, keepdims=True)
    pwm_std = np.std(pwm_scaled, axis=1, keepdims=True)
    # R[:, 2, 2] = cos(tilt); R[:, 2, 0:2] = body-z tilt projections
    r_tilt = R[:, 2, :]

    X = np.hstack([v, q, pwm_scaled, v_norm, pwm_mean, pwm_std, r_tilt]).astype(np.float32)
    feature_names = (
        "vx",
        "vy",
        "vz",
        "qx",
        "qy",
        "qz",
        "qw",
        "pwm0_norm",
        "pwm1_norm",
        "pwm2_norm",
        "pwm3_norm",
        "speed_norm",
        "pwm_mean_norm",
        "pwm_std_norm",
        "R20",
        "R21",
        "R22",
    )

    return NeuralFlyFlight(
        flight_id=meta["flight_id"],
        split_folder=meta["split_folder"],
        vehicle=veh,
        trajectory=meta["trajectory"],
        method=meta["method"],
        condition=cond,
        wind_mps=NEURAL_FLY_WIND_MPS[cond],
        is_dynamic_gust=(cond == "70p20sint"),
        mass_kg=NEURAL_FLY_VEHICLES[veh]["mass_kg"],
        t=t,
        sample_idx=np.arange(len(df), dtype=np.int64),
        X=X,
        y_fa=fa.astype(np.float32),
        feature_names=feature_names,
        quat_xyzw_max_R_err=err_xyzw,
        quat_wxyz_max_R_err=err_wxyz,
    )


def assert_neural_fly_guard_band(
    t_train: np.ndarray,
    idx_train: np.ndarray,
    flight_train: np.ndarray,
    t_test: np.ndarray,
    idx_test: np.ndarray,
    flight_test: np.ndarray,
    min_guard_s: float = 2.0,
    min_guard_samples: int = 100,
) -> dict[str, Any]:
    """Verify every same-flight train/test pair obeys >= 2.0s AND >= 100-sample separation."""
    shared_flights = sorted(set(flight_train.tolist()) & set(flight_test.tolist()))
    min_time_gap = float("inf")
    min_idx_gap = 10**9

    for fl in shared_flights:
        tr_m = flight_train == fl
        te_m = flight_test == fl
        t_diff = np.abs(t_test[te_m][:, None] - t_train[tr_m][None, :])
        i_diff = np.abs(idx_test[te_m][:, None] - idx_train[tr_m][None, :])
        fl_t_gap = float(np.min(t_diff))
        fl_i_gap = int(np.min(i_diff))
        min_time_gap = min(min_time_gap, fl_t_gap)
        min_idx_gap = min(min_idx_gap, fl_i_gap)
        if fl_t_gap < min_guard_s - 1e-9 or fl_i_gap < min_guard_samples:
            raise AssertionError(
                f"Guard-band violation on {fl}: time_gap={fl_t_gap:.3f}s (<{min_guard_s}s), "
                f"sample_gap={fl_i_gap} (<{min_guard_samples})"
            )

    return {
        "shared_flights": shared_flights,
        "min_same_flight_time_gap_s": None if not shared_flights else round(min_time_gap, 4),
        "min_same_flight_sample_gap": None if not shared_flights else int(min_idx_gap),
        "guard_band_ok": True,
    }


def build_neural_fly_splits(
    raw_root: str | Path,
    base_rows_per_regime: int = 35,
    adapt_window_s: float = 10.0,
    guard_band_s: float = 2.0,
    guard_band_samples: int = 100,
) -> dict[str, Any]:
    """Construct deterministic, guard-band-verified Neural-Fly splits across vehicles and wind regimes."""
    raw_root = Path(raw_root)
    data_dir = raw_root / "data"
    if not data_dir.exists():
        raise FileNotFoundError(f"Neural-Fly data directory not found: {data_dir}")

    csv_paths = sorted(glob.glob(str(data_dir / "**" / "*.csv"), recursive=True))
    if not csv_paths:
        raise FileNotFoundError(f"No CSVs found under {data_dir}")

    flights = [load_neural_fly_flight(p) for p in csv_paths]

    # 1) 210-row low-wind base context from custom training/ (0 - 6.1 m/s, 6 files x 35 rows)
    train_flights = sorted(
        [f for f in flights if f.split_folder == "training"],
        key=lambda f: (f.wind_mps, f.flight_id),
    )
    base_X_list, base_y_list, base_t_list, base_idx_list, base_fl_list, base_wind_list = [], [], [], [], [], []
    for f in train_flights:
        # Uniform stride >= 100 samples (>= 2.0 s at 50 Hz) across the entire flight
        pick_idx = np.linspace(50, len(f.t) - 51, base_rows_per_regime, dtype=int)
        if np.min(np.diff(pick_idx)) < guard_band_samples:
            raise AssertionError(f"Stride < {guard_band_samples} in base sampling of {f.flight_id}")
        base_X_list.append(f.X[pick_idx])
        base_y_list.append(f.y_fa[pick_idx])
        base_t_list.append(f.t[pick_idx])
        base_idx_list.append(f.sample_idx[pick_idx])
        base_fl_list.append(np.array([f.flight_id] * len(pick_idx)))
        base_wind_list.append(np.full(len(pick_idx), f.wind_mps, dtype=np.float32))

    base_210 = {
        "X": np.vstack(base_X_list),
        "y": np.vstack(base_y_list),
        "t": np.concatenate(base_t_list),
        "sample_idx": np.concatenate(base_idx_list),
        "flight_id": np.concatenate(base_fl_list),
        "wind_mps": np.concatenate(base_wind_list),
        "regimes": [{"flight_id": f.flight_id, "condition": f.condition, "wind_mps": f.wind_mps, "n_picked": base_rows_per_regime} for f in train_flights],
    }

    # 2) Chronological per-flight adapt/guard/test splits on all 30 experiment flights
    exp_splits: dict[str, dict[str, Any]] = {}
    for f in [f for f in flights if f.split_folder == "experiment"]:
        t_rel = f.t - f.t[0]
        adapt_mask = t_rel <= adapt_window_s
        last_adapt_idx = int(np.where(adapt_mask)[0][-1])
        t_last_adapt = float(f.t[last_adapt_idx])
        test_mask = (f.t - t_last_adapt >= guard_band_s) & (f.sample_idx - last_adapt_idx >= guard_band_samples)
        if not np.any(adapt_mask) or not np.any(test_mask):
            raise AssertionError(f"Empty adapt/test split on {f.flight_id}")

        guard_audit = assert_neural_fly_guard_band(
            f.t[adapt_mask],
            f.sample_idx[adapt_mask],
            np.array([f.flight_id] * int(np.sum(adapt_mask))),
            f.t[test_mask],
            f.sample_idx[test_mask],
            np.array([f.flight_id] * int(np.sum(test_mask))),
            min_guard_s=guard_band_s,
            min_guard_samples=guard_band_samples,
        )
        exp_splits[f.flight_id] = {
            "flight": f,
            "adapt_idx": np.where(adapt_mask)[0],
            "test_idx": np.where(test_mask)[0],
            "guard_dropped_rows": int(len(f.t) - np.sum(adapt_mask) - np.sum(test_mask)),
            "guard_audit": guard_audit,
        }

    # 3) Intel transfer flights (1.47 kg, 100 Hz)
    intel_flights = sorted(
        [f for f in flights if f.split_folder == "training-transfer"],
        key=lambda f: (f.wind_mps, f.flight_id),
    )

    return {
        "flights": flights,
        "base_low_wind_210": base_210,
        "experiment_splits": exp_splits,
        "intel_transfer_flights": intel_flights,
    }


def _parse_alfa_flight_meta(flight_id: str, flight_dir: Path) -> dict[str, Any]:
    parts = flight_id.split("_")
    # Format: carbonZ_YYYY-MM-DD-HH-MM-SS_...
    flight_date = parts[1][:10]
    has_emr = (flight_dir / f"{flight_id}-emergency_responder-traj_file.csv").exists()
    fail_files = sorted(flight_dir.glob(f"{flight_id}-failure_status-*.csv"))
    is_no_gt = "no_ground_truth" in flight_id

    if is_no_gt:
        fault_category = "no_ground_truth"
    elif not fail_files:
        fault_category = "no_failure"
    elif len(fail_files) > 1:
        fault_category = "multi_surface"
    else:
        fault_category = fail_files[0].name.replace(f"{flight_id}-failure_status-", "").replace(".csv", "")

    return {
        "flight_id": flight_id,
        "flight_date": flight_date,
        "has_emergency_reaction": has_emr,
        "fault_ground_truth_known": not is_no_gt,
        "fault_category": fault_category,
        "fail_files": fail_files,
    }


def load_alfa_flight_5hz(flight_dir: str | Path, dt_s: float = 0.2) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Resample one ALFA flight onto a 5 Hz grid using STRICT backward-only ``merge_asof``."""
    fdir = Path(flight_dir)
    fid = fdir.name
    meta = _parse_alfa_flight_meta(fid, fdir)

    def _read_topic(suffix: str, cols: list[str], rename: dict[str, str]) -> pd.DataFrame:
        p = fdir / f"{fid}-{suffix}.csv"
        df = pd.read_csv(p, usecols=cols).rename(columns=rename)
        df["t_ns"] = df["t_ns"].astype(np.int64)
        df = df.sort_values("t_ns").drop_duplicates("t_ns", keep="last").reset_index(drop=True)
        return df

    roll = _read_topic("mavros-nav_info-roll", ["%time", "field.commanded", "field.measured"], {"%time": "t_ns", "field.commanded": "roll_cmd", "field.measured": "roll_meas"})
    pitch = _read_topic("mavros-nav_info-pitch", ["%time", "field.commanded", "field.measured"], {"%time": "t_ns", "field.commanded": "pitch_cmd", "field.measured": "pitch_meas"})
    yaw = _read_topic("mavros-nav_info-yaw", ["%time", "field.commanded", "field.measured"], {"%time": "t_ns", "field.commanded": "yaw_cmd", "field.measured": "yaw_meas"})
    aspd = _read_topic("mavros-nav_info-airspeed", ["%time", "field.commanded", "field.measured"], {"%time": "t_ns", "field.commanded": "aspd_cmd", "field.measured": "aspd_meas"})
    errors = _read_topic(
        "mavros-nav_info-errors",
        ["%time", "field.alt_error", "field.aspd_error", "field.xtrack_error"],
        {"%time": "t_ns", "field.alt_error": "alt_err", "field.aspd_error": "nav_aspd_err", "field.xtrack_error": "xtrack_err"},
    )
    nvel = _read_topic("mavros-nav_info-velocity", ["%time", "field.meas_x", "field.meas_y", "field.meas_z"], {"%time": "t_ns", "field.meas_x": "vel_x", "field.meas_y": "vel_y", "field.meas_z": "vel_z"})
    imu_raw = _read_topic(
        "mavros-imu-data_raw",
        [
            "%time",
            "field.angular_velocity.x",
            "field.angular_velocity.y",
            "field.angular_velocity.z",
            "field.linear_acceleration.x",
            "field.linear_acceleration.y",
            "field.linear_acceleration.z",
        ],
        {
            "%time": "t_ns",
            "field.angular_velocity.x": "gyro_x",
            "field.angular_velocity.y": "gyro_y",
            "field.angular_velocity.z": "gyro_z",
            "field.linear_acceleration.x": "acc_x",
            "field.linear_acceleration.y": "acc_y",
            "field.linear_acceleration.z": "acc_z",
        },
    )
    lp_vel = _read_topic(
        "mavros-local_position-velocity",
        ["%time", "field.twist.linear.x", "field.twist.linear.y", "field.twist.linear.z"],
        {"%time": "t_ns", "field.twist.linear.x": "lp_vx", "field.twist.linear.y": "lp_vy", "field.twist.linear.z": "lp_vz"},
    )
    wind = _read_topic(
        "mavros-wind_estimation",
        ["%time", "field.twist.linear.x", "field.twist.linear.y"],
        {"%time": "t_ns", "field.twist.linear.x": "wind_est_x", "field.twist.linear.y": "wind_est_y"},
    )
    hud = _read_topic(
        "mavros-vfr_hud",
        ["%time", "field.airspeed", "field.groundspeed", "field.throttle", "field.altitude", "field.climb"],
        {"%time": "t_ns", "field.airspeed": "hud_aspd", "field.groundspeed": "hud_gspd", "field.throttle": "hud_throttle", "field.altitude": "hud_alt", "field.climb": "hud_climb"},
    )

    topics = [roll, pitch, yaw, aspd, errors, nvel, imu_raw, lp_vel, wind, hud]
    t_start = max(int(df["t_ns"].iloc[0]) for df in topics)
    t_end = min(int(df["t_ns"].iloc[-1]) for df in topics)
    step_ns = int(round(dt_s * 1e9))
    grid = pd.DataFrame({"t_ns": np.arange(t_start, t_end + 1, step_ns, dtype=np.int64)})
    grid["t_rel_s"] = (grid["t_ns"] - t_start) / 1e9

    merged = grid.copy()
    max_backward_lag_s = 0.0
    for idx_t, tdf in enumerate(topics):
        tdf_copy = tdf.copy()
        src_col = f"_src_t_{idx_t}"
        tdf_copy[src_col] = tdf_copy["t_ns"]
        merged = pd.merge_asof(
            merged,
            tdf_copy,
            on="t_ns",
            direction="backward",
            allow_exact_matches=True,
        )
        # Strict causal assertion: matched source timestamp <= grid timestamp
        if np.any(merged[src_col] > merged["t_ns"]):
            raise AssertionError(f"Future-time leakage in backward merge_asof on {fid}")
        lag_s = float(np.max(merged["t_ns"] - merged[src_col]) / 1e9)
        max_backward_lag_s = max(max_backward_lag_s, lag_s)
        merged.drop(columns=[src_col], inplace=True)

    # Control residuals & kinematics (strictly instantaneous / backward)
    merged["roll_err"] = merged["roll_cmd"] - merged["roll_meas"]
    merged["pitch_err"] = merged["pitch_cmd"] - merged["pitch_meas"]
    merged["yaw_err"] = ((merged["yaw_cmd"] - merged["yaw_meas"] + 180.0) % 360.0) - 180.0
    merged["aspd_err"] = merged["aspd_cmd"] - merged["aspd_meas"]
    merged["vel_norm"] = np.sqrt(merged["vel_x"] ** 2 + merged["vel_y"] ** 2 + merged["vel_z"] ** 2)
    merged["gyro_norm"] = np.sqrt(merged["gyro_x"] ** 2 + merged["gyro_y"] ** 2 + merged["gyro_z"] ** 2)
    merged["acc_norm"] = np.sqrt(merged["acc_x"] ** 2 + merged["acc_y"] ** 2 + merged["acc_z"] ** 2)
    merged["wind_est_norm"] = np.sqrt(merged["wind_est_x"] ** 2 + merged["wind_est_y"] ** 2)

    # Strict 1.0s (5-step) backward-only rolling volatility (min_periods=1, never centered)
    for col in ("roll_err", "pitch_err", "gyro_norm", "acc_norm", "aspd_meas"):
        merged[f"{col}_roll1s_std"] = merged[col].rolling(window=5, min_periods=1).std().fillna(0.0)

    # Fault labeling: backward-only merge of earliest non-zero failure_status
    onset_ns: int | None = None
    for ff in meta["fail_files"]:
        fdf = pd.read_csv(ff)
        nz = fdf[fdf["field.data"] > 0]
        if len(nz):
            first_ns = int(nz["%time"].min())
            onset_ns = first_ns if onset_ns is None else min(onset_ns, first_ns)

    if not meta["fault_ground_truth_known"]:
        merged["y_fault"] = -1
    elif onset_ns is None:
        merged["y_fault"] = 0
    else:
        merged["y_fault"] = (merged["t_ns"] >= onset_ns).astype(np.int64)

    merged["flight_id"] = fid
    merged["flight_date"] = meta["flight_date"]
    merged["fault_category"] = meta["fault_category"]
    merged["has_emergency_reaction"] = bool(meta["has_emergency_reaction"])
    merged["fault_ground_truth_known"] = bool(meta["fault_ground_truth_known"])
    merged["is_no_emr_subset"] = bool(meta["fault_ground_truth_known"] and not meta["has_emergency_reaction"])

    flight_summary = {
        "flight_id": fid,
        "flight_date": meta["flight_date"],
        "n_rows_5hz": int(len(merged)),
        "duration_s": round(float((t_end - t_start) / 1e9), 2),
        "has_emergency_reaction": bool(meta["has_emergency_reaction"]),
        "fault_ground_truth_known": bool(meta["fault_ground_truth_known"]),
        "fault_category": meta["fault_category"],
        "fault_onset_rel_s": None if onset_ns is None else round(float((onset_ns - t_start) / 1e9), 2),
        "n_fault_rows": int((merged["y_fault"] == 1).sum()) if meta["fault_ground_truth_known"] else 0,
        "max_backward_lag_s": round(max_backward_lag_s, 3),
        "nan_count": int(merged.isna().sum().sum()),
    }
    return merged, flight_summary


def build_alfa_dataset(alfa_root: str | Path, dt_s: float = 0.2) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build synchronized 5 Hz ALFA telemetry across all 47 sequences with strict date splits."""
    proc_dir = Path(alfa_root) / "processed"
    if not proc_dir.exists():
        raise FileNotFoundError(f"ALFA processed dir not found: {proc_dir}")

    flight_dirs = sorted(d for d in proc_dir.iterdir() if d.is_dir())
    if len(flight_dirs) != 47:
        raise AssertionError(f"Expected 47 ALFA sequences, found {len(flight_dirs)}")

    frames = []
    summaries = []
    for fdir in flight_dirs:
        df, fsum = load_alfa_flight_5hz(fdir, dt_s=dt_s)
        frames.append(df)
        summaries.append(fsum)

    full_df = pd.concat(frames, ignore_index=True)

    # Strict date-grouped split assignment
    full_df["chrono_date_split"] = np.where(
        full_df["flight_date"].isin(ALFA_TRAIN_DATES),
        "train",
        np.where(full_df["flight_date"].isin(ALFA_TEST_DATES), "test", "unassigned"),
    )
    if (full_df["chrono_date_split"] == "unassigned").any():
        raise AssertionError("Found unassigned ALFA flight dates")

    dates_sorted = sorted(full_df["flight_date"].unique().tolist())
    date_to_fold = {d: i for i, d in enumerate(dates_sorted)}
    full_df["date_fold"] = full_df["flight_date"].map(date_to_fold)

    assert_alfa_date_disjoint(full_df)

    labeled = full_df[full_df["fault_ground_truth_known"]]
    no_emr_labeled = labeled[~labeled["has_emergency_reaction"]]

    manifest = {
        "n_sequences_total": len(summaries),
        "n_sequences_labeled": int(sum(1 for s in summaries if s["fault_ground_truth_known"])),
        "n_sequences_no_ground_truth": int(sum(1 for s in summaries if not s["fault_ground_truth_known"])),
        "n_sequences_no_emr_labeled": int(sum(1 for s in summaries if s["fault_ground_truth_known"] and not s["has_emergency_reaction"])),
        "n_sequences_with_emr": int(sum(1 for s in summaries if s["has_emergency_reaction"])),
        "grid_hz": round(1.0 / dt_s, 2),
        "dates": dates_sorted,
        "chrono_split": {
            "train_dates": list(ALFA_TRAIN_DATES),
            "test_dates": list(ALFA_TEST_DATES),
            "full_labeled_train_rows": int((labeled["chrono_date_split"] == "train").sum()),
            "full_labeled_test_rows": int((labeled["chrono_date_split"] == "test").sum()),
            "no_emr_train_rows": int((no_emr_labeled["chrono_date_split"] == "train").sum()),
            "no_emr_test_rows": int((no_emr_labeled["chrono_date_split"] == "test").sum()),
        },
        "full_labeled_rows": int(len(labeled)),
        "full_labeled_fault_rows": int((labeled["y_fault"] == 1).sum()),
        "no_emr_labeled_rows": int(len(no_emr_labeled)),
        "no_emr_fault_rows": int((no_emr_labeled["y_fault"] == 1).sum()),
        "total_nan_cells": int(full_df.isna().sum().sum()),
        "sequences": summaries,
    }
    return full_df, manifest


def assert_alfa_date_disjoint(alfa_df: pd.DataFrame) -> None:
    """Assert zero flight_id or flight_date overlap across ALFA train/test splits and folds."""
    tr = alfa_df[alfa_df["chrono_date_split"] == "train"]
    te = alfa_df[alfa_df["chrono_date_split"] == "test"]
    if not set(tr["flight_date"]).isdisjoint(set(te["flight_date"])):
        raise AssertionError("ALFA date leakage across chrono train/test split")
    if not set(tr["flight_id"]).isdisjoint(set(te["flight_id"])):
        raise AssertionError("ALFA flight_id leakage across chrono train/test split")

    for fold_id in sorted(alfa_df["date_fold"].unique()):
        f_tr = alfa_df[alfa_df["date_fold"] != fold_id]
        f_te = alfa_df[alfa_df["date_fold"] == fold_id]
        if not set(f_tr["flight_date"]).isdisjoint(set(f_te["flight_date"])):
            raise AssertionError(f"ALFA date leakage in date_fold={fold_id}")
        if not set(f_tr["flight_id"]).isdisjoint(set(f_te["flight_id"])):
            raise AssertionError(f"ALFA flight_id leakage in date_fold={fold_id}")
