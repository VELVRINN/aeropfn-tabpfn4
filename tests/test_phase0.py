"""Phase 0 verification suite: Colab T4 probe artifacts, real UAV manifest, leakage guards, and secrets/license hygiene."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import pytest

from aeropfn.real_uav import (
    NEURAL_FLY_VEHICLES,
    NEURAL_FLY_WIND_MPS,
    assert_alfa_date_disjoint,
    assert_neural_fly_guard_band,
    build_alfa_dataset,
    build_neural_fly_splits,
)


ROOT = Path(__file__).resolve().parents[1]
RAW_UAV_AVAILABLE = (ROOT / "data" / "raw" / "neural_fly").exists() and (ROOT / "data" / "raw" / "alfa").exists()


def test_real_uav_manifest_and_leakage_guards() -> None:
    manifest_p = ROOT / "results" / "data_manifest" / "real_uav_manifest.json"
    assert manifest_p.exists(), f"Missing {manifest_p}"
    manifest = json.loads(manifest_p.read_text())

    nf = manifest["neural_fly"]
    assert nf["commit"] == "0ed5024"
    assert nf["n_flights"] == 41
    assert nf["vehicles"] == NEURAL_FLY_VEHICLES
    assert nf["wind_regimes_mps"] == NEURAL_FLY_WIND_MPS
    assert nf["quaternion_verification"]["verified_order"] == "[qx, qy, qz, qw]"
    assert nf["quaternion_verification"]["max_xyzw_vs_R_abs_err"] < 5e-3
    assert nf["quaternion_verification"]["min_wxyz_vs_R_abs_err"] > 1.0
    assert nf["splits"]["base_low_wind_210"]["n_rows"] == 210
    assert nf["splits"]["n_experiment_flights"] == 30
    assert nf["splits"]["min_guard_band_time_s"] >= 2.0
    assert nf["splits"]["min_guard_band_samples"] >= 100

    alfa = manifest["cmu_alfa"]
    assert alfa["n_sequences_total"] == 47
    assert alfa["n_sequences_labeled"] == 46
    assert alfa["n_sequences_no_ground_truth"] == 1
    assert alfa["n_sequences_no_emr_labeled"] == 29
    assert alfa["n_sequences_with_emr"] == 17
    assert alfa["grid_hz"] == 5.0
    assert alfa["total_nan_cells"] == 0
    assert set(alfa["chrono_split"]["train_dates"]).isdisjoint(set(alfa["chrono_split"]["test_dates"]))


@pytest.mark.skipif(not RAW_UAV_AVAILABLE, reason="Run python -m src.fetch_real_uav_data to download local raw UAV logs")
def test_real_uav_loaders_live_guards() -> None:
    nf_dir = ROOT / "data" / "raw" / "neural_fly"
    alfa_dir = ROOT / "data" / "raw" / "alfa"
    assert nf_dir.exists() and alfa_dir.exists()

    splits = build_neural_fly_splits(nf_dir)
    assert len(splits["base_low_wind_210"]["X"]) == 210
    with pytest.raises(AssertionError):
        bad_t = np.array([0.0, 1.0])
        bad_idx = np.array([0, 50])
        bad_fl = np.array(["f0", "f0"])
        assert_neural_fly_guard_band(bad_t[:1], bad_idx[:1], bad_fl[:1], bad_t[1:], bad_idx[1:], bad_fl[1:])

    alfa_df, _ = build_alfa_dataset(alfa_dir, dt_s=0.2)
    assert_alfa_date_disjoint(alfa_df)
    assert int(alfa_df.isna().sum().sum()) == 0


def test_phase0_t4_probe_and_smoke_renders() -> None:
    probe_p = ROOT / "results" / "phase0_t4_probe.json"
    track_p = ROOT / "assets" / "smoke_track.png"
    fpv_p = ROOT / "assets" / "smoke_fpv.png"
    assert probe_p.exists(), f"Missing {probe_p} (run Colab probe first)"
    assert track_p.exists(), f"Missing {track_p}"
    assert fpv_p.exists(), f"Missing {fpv_p}"

    probe = json.loads(probe_p.read_text())
    assert probe["gated_hf_token_required"] is False
    phys = probe["mujoco_drones"]["physics_assertions"]
    assert phys["hover_thrust_balance_abs_err"] < 1e-4
    assert phys["payload_mass_plus40_qpos_max_diff"] < 1e-9

    egl = probe["mujoco_drones"]["egl_smoke_render"]
    assert egl["track_shape"] == [480, 640, 3]
    assert egl["fpv_render_shape"] == [480, 640, 3]
    assert egl["obs_rgb_shape"][0] == 1

    with Image.open(track_p) as im_t, Image.open(fpv_p) as im_f:
        assert im_t.size == (640, 480)
        assert im_f.size == (640, 480)

    roof = probe["tabpfn_roofline"]
    assert len(roof["stacked_compile_false"]) >= 5
    assert len(roof["refit_latency"]) >= 4
    assert len(roof["native_multitarget"]) >= 2


def test_license_and_secret_hygiene() -> None:
    # Ensure .gitignore protects raw datasets, neural-fly CSVs, and env files
    gi = (ROOT / ".gitignore").read_text()
    for pat in (".env", "data/raw/", "data/**/*.csv", "results/cache/"):
        assert pat in gi, f"Missing gitignore pattern: {pat}"

    if (ROOT / ".git").exists():
        tracked = subprocess.check_output(["git", "-C", str(ROOT), "ls-files"], text=True).splitlines()
        for rel in tracked:
            assert not rel.endswith(".env")
            assert not ("neural_fly" in rel and rel.endswith(".csv"))
