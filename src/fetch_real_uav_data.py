"""Fetch, validate, and lock the real UAV dataset manifest (Caltech Neural-Fly & CMU ALFA).

Runs strictly locally and spends ZERO TabPFN API tokens.
Outputs ONLY non-redistributable metadata/checksums/audit stats to:
    results/data_manifest/real_uav_manifest.json
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import urllib.request

import numpy as np

from aeropfn.real_uav import (
    NEURAL_FLY_VEHICLES,
    NEURAL_FLY_WIND_MPS,
    build_alfa_dataset,
    build_neural_fly_splits,
)


ROOT = Path(__file__).resolve().parents[1]
NF_REPO_URL = "https://github.com/aerorobotics/neural-fly.git"
NF_COMMIT = "0ed5024"
ALFA_ZIP_URL = "https://ndownloader.figshare.com/files/24095870"
ALFA_README_URL = "https://ndownloader.figshare.com/files/24098639"


def ensure_neural_fly(raw_dir: Path) -> str:
    """Clone aerorobotics/neural-fly pinned to commit 0ed5024 into gitignored data/raw."""
    if not (raw_dir / ".git").exists():
        raw_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", NF_REPO_URL, str(raw_dir)], check=True)
    subprocess.run(["git", "-C", str(raw_dir), "checkout", NF_COMMIT], check=True)
    head = subprocess.check_output(["git", "-C", str(raw_dir), "rev-parse", "--short", "HEAD"], text=True).strip()
    return head


def ensure_alfa(raw_dir: Path) -> None:
    """Download CMU ALFA processed.zip + README.txt and extract CSVs only."""
    import zipfile

    raw_dir.mkdir(parents=True, exist_ok=True)
    readme_p = raw_dir / "README.txt"
    zip_p = raw_dir / "processed.zip"
    if not readme_p.exists():
        urllib.request.urlretrieve(ALFA_README_URL, readme_p)
    if not zip_p.exists():
        urllib.request.urlretrieve(ALFA_ZIP_URL, zip_p)

    proc_dir = raw_dir / "processed"
    if not proc_dir.exists() or len(list(proc_dir.iterdir())) < 47:
        with zipfile.ZipFile(zip_p) as zf:
            for info in zf.infolist():
                if info.filename.lower().endswith(".csv") and not info.is_dir():
                    target = raw_dir / info.filename
                    if not target.exists():
                        zf.extract(info, raw_dir)


def main() -> None:
    nf_dir = ROOT / "data" / "raw" / "neural_fly"
    alfa_dir = ROOT / "data" / "raw" / "alfa"
    out_path = ROOT / "results" / "data_manifest" / "real_uav_manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    nf_head = ensure_neural_fly(nf_dir)
    ensure_alfa(alfa_dir)

    nf_splits = build_neural_fly_splits(nf_dir)
    flights = nf_splits["flights"]
    max_xyzw_err = max(f.quat_xyzw_max_R_err for f in flights)
    min_wxyz_err = min(f.quat_wxyz_max_R_err for f in flights)

    exp_splits = nf_splits["experiment_splits"]
    min_exp_guard_s = min(v["guard_audit"]["min_same_flight_time_gap_s"] for v in exp_splits.values())
    min_exp_guard_samples = min(v["guard_audit"]["min_same_flight_sample_gap"] for v in exp_splits.values())

    _, alfa_manifest = build_alfa_dataset(alfa_dir, dt_s=0.2)

    manifest = {
        "neural_fly": {
            "source_repo": NF_REPO_URL,
            "commit": nf_head,
            "license_notice": "Personal and educational use only; raw CSVs and caches strictly excluded from git.",
            "n_flights": len(flights),
            "total_rows": int(sum(len(f.t) for f in flights)),
            "vehicles": NEURAL_FLY_VEHICLES,
            "wind_regimes_mps": NEURAL_FLY_WIND_MPS,
            "quaternion_verification": {
                "verified_order": "[qx, qy, qz, qw]",
                "max_xyzw_vs_R_abs_err": float(f"{max_xyzw_err:.6e}"),
                "min_wxyz_vs_R_abs_err": float(f"{min_wxyz_err:.6f}"),
                "scipy_rotation_compatible": True,
            },
            "splits": {
                "base_low_wind_210": {
                    "n_rows": int(len(nf_splits["base_low_wind_210"]["X"])),
                    "n_features": int(nf_splits["base_low_wind_210"]["X"].shape[1]),
                    "n_targets": int(nf_splits["base_low_wind_210"]["y"].shape[1]),
                    "regimes": nf_splits["base_low_wind_210"]["regimes"],
                },
                "n_experiment_flights": len(exp_splits),
                "min_guard_band_time_s": round(float(min_exp_guard_s), 4),
                "min_guard_band_samples": int(min_exp_guard_samples),
                "n_intel_transfer_flights": len(nf_splits["intel_transfer_flights"]),
                "unseen_high_wind_conditions": ["70wind (8.5 m/s)", "70p20sint (8.5+2.4sin(t) m/s)", "100wind (12.1 m/s)"],
                "flight_summaries": [
                    {
                        "flight_id": f.flight_id,
                        "split_folder": f.split_folder,
                        "vehicle": f.vehicle,
                        "mass_kg": f.mass_kg,
                        "method": f.method,
                        "condition": f.condition,
                        "wind_mps": f.wind_mps,
                        "n_rows": int(len(f.t)),
                        "dt_median_s": round(float(np.median(np.diff(f.t))), 4),
                        "quat_xyzw_err": float(f"{f.quat_xyzw_max_R_err:.3e}"),
                    }
                    for f in flights
                ],
            },
        },
        "cmu_alfa": {
            "source_url": ALFA_ZIP_URL,
            "readme_url": ALFA_README_URL,
            "license": "CC0 (per ALFA README.txt)",
            "sync_method": "pd.merge_asof(..., direction='backward') on uniform 5 Hz grid (dt=0.2s)",
            **alfa_manifest,
        },
    }
    # np is needed inside main for dt_median_s -> import numpy locally or at top
    with open(out_path, "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"WROTE {out_path}")


if __name__ == "__main__":
    main()
