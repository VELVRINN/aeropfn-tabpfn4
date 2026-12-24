"""Real Physical UAV Hardware Benchmark via Hosted TabPFN-4 API (<= 500,000 tokens).

Evaluates strictly locally (OMP_NUM_THREADS=1) against frozen Phase 0 manifests:
  1. Track 1: Caltech Neural-Fly cross-wind aerodynamic residuals (0/20/50-shot + Intel->Custom transfer).
  2. Track 2: CMU AirLab ALFA physical actuator fault detection (5-Date GroupKFold 0-Shot + 20-Shot Target-Day Healthy Calibration, Full vs No-Emergency-Reaction).

Enforces:
  - Hard 500,000-token cumulative circuit breaker across all API calls.
  - Pre-call estimate_cost(..., model_version="v4", n_estimators=4) & live get_api_usage() delta logging
    to results/eval/token_ledger.jsonl.
  - Local SHA-256 response caching in gitignored results/cache/real_uav/ (re-runs cost 0 tokens).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aeropfn.real_uav import (
    NEURAL_FLY_VEHICLES,
    assert_alfa_date_disjoint,
    assert_neural_fly_guard_band,
    build_alfa_dataset,
    build_neural_fly_splits,
)


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "results" / "cache" / "real_uav"
LEDGER_PATH = ROOT / "results" / "eval" / "token_ledger.jsonl"
OUT_JSON = ROOT / "results" / "eval" / "phase1_real_uav.json"
TOKEN_CAP = 500_000


def _load_dotenv_token() -> str:
    if "TABPFN_TOKEN" in os.environ and os.environ["TABPFN_TOKEN"].strip():
        return os.environ["TABPFN_TOKEN"].strip()
    env_p = ROOT / ".env"
    if env_p.exists():
        for line in env_p.read_text().splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                if k.strip() == "TABPFN_TOKEN":
                    tok = v.strip()
                    os.environ["TABPFN_TOKEN"] = tok
                    return tok
    raise RuntimeError("TABPFN_TOKEN not found in env or .env")


def _parse_used_credits(usage_str: str) -> int:
    m = re.search(r"used\s+([0-9]+)\s+of", usage_str)
    if not m:
        raise RuntimeError(f"Could not parse get_api_usage() string: {usage_str}")
    return int(m.group(1))


def _array_digest(*arrays: np.ndarray | None, tag: str) -> str:
    h = hashlib.sha256(tag.encode("utf-8"))
    for a in arrays:
        if a is None:
            h.update(b"NONE")
        else:
            arr = np.ascontiguousarray(a)
            h.update(str(arr.shape).encode("utf-8"))
            h.update(arr.tobytes())
    return h.hexdigest()[:24]


class MeteredTabPFN4Client:
    """Circuit-breakered, cached wrapper around tabpfn_client v4_default (n_estimators=4)."""

    def __init__(self, token_cap: int = TOKEN_CAP) -> None:
        import tabpfn_client

        self.tc = tabpfn_client
        tok = _load_dotenv_token()
        self.tc.set_access_token(tok)
        self.token_cap = int(token_cap)
        self.start_used = _parse_used_credits(self.tc.get_api_usage())
        self.session_spent = 0
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)

    def remaining_budget(self) -> int:
        return self.token_cap - self.session_spent

    def _log_ledger(self, entry: dict[str, Any]) -> None:
        with open(LEDGER_PATH, "a") as fh:
            fh.write(json.dumps(entry) + "\n")

    def regress_quantiles(
        self,
        tag: str,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_te: np.ndarray,
        sample_weight: np.ndarray | None = None,
        quantiles: list[float] = [0.05, 0.50, 0.95],
    ) -> dict[str, np.ndarray]:
        key = _array_digest(X_tr.astype(np.float32), y_tr.astype(np.float32), X_te.astype(np.float32), sample_weight, tag=f"reg:{tag}:{quantiles}")
        cache_p = CACHE_DIR / f"{key}.npz"
        if cache_p.exists():
            z = np.load(cache_p)
            return {"q05": z["q05"], "q50": z["q50"], "q95": z["q95"]}

        est = self.tc.estimate_cost(X_tr, X_te, model_version="v4", n_estimators=4)
        est_tok = int(est.estimated_cost)
        if self.session_spent + est_tok > self.token_cap:
            raise RuntimeError(
                f"Circuit breaker triggered on {tag}: spent={self.session_spent} + est={est_tok} > cap={self.token_cap}"
            )

        used_before = _parse_used_credits(self.tc.get_api_usage())
        X_fit, y_fit, sw_note = X_tr, y_tr, "none"
        reg = self.tc.TabPFNRegressor(model_path="v4_default", n_estimators=4, thinking_mode=False)
        if sample_weight is not None:
            try:
                reg.fit(X_fit, y_fit, sample_weight=sample_weight)
                sw_note = "native_sample_weight"
            except Exception:
                # Deterministic integer multiplicity fallback if model rejects sample_weight
                reps = np.maximum(1, np.rint(sample_weight).astype(int))
                X_fit = np.repeat(X_tr, reps, axis=0)
                y_fit = np.repeat(y_tr, reps, axis=0)
                reg = self.tc.TabPFNRegressor(model_path="v4_default", n_estimators=4, thinking_mode=False)
                reg.fit(X_fit, y_fit)
                sw_note = "repeat_multiplicity_fallback"
        else:
            reg.fit(X_fit, y_fit)

        q_list = reg.predict(X_te, output_type="quantiles", quantiles=quantiles)
        used_after = _parse_used_credits(self.tc.get_api_usage())
        actual_delta = used_after - used_before
        self.session_spent += max(0, actual_delta)

        q05 = np.asarray(q_list[0], dtype=np.float64)
        q50 = np.asarray(q_list[1], dtype=np.float64)
        q95 = np.asarray(q_list[2], dtype=np.float64)
        np.savez_compressed(cache_p, q05=q05, q50=q50, q95=q95)
        self._log_ledger(
            {
                "tag": tag,
                "task": "regression_quantiles",
                "train_shape": list(X_fit.shape),
                "test_shape": list(X_te.shape),
                "sample_weight_mode": sw_note,
                "estimated_cost": est_tok,
                "used_before": used_before,
                "used_after": used_after,
                "actual_delta": actual_delta,
                "cumulative_session_spent": self.session_spent,
            }
        )
        print(f"  [API REG] {tag:40s} | est={est_tok:6d} | delta={actual_delta:6d} | cum={self.session_spent:6d}/{self.token_cap}", flush=True)
        return {"q05": q05, "q50": q50, "q95": q95}

    def classify_proba(
        self,
        tag: str,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_te: np.ndarray,
        sample_weight: np.ndarray | None = None,
        balance_probabilities: bool = False,
    ) -> np.ndarray:
        key = _array_digest(
            X_tr.astype(np.float32),
            y_tr.astype(np.int32),
            X_te.astype(np.float32),
            sample_weight,
            tag=f"clf:{tag}:bal={balance_probabilities}",
        )
        cache_p = CACHE_DIR / f"{key}.npz"
        if cache_p.exists():
            return np.load(cache_p)["proba"]

        est = self.tc.estimate_cost(X_tr, X_te, model_version="v4", n_estimators=4)
        est_tok = int(est.estimated_cost)
        if self.session_spent + est_tok > self.token_cap:
            raise RuntimeError(
                f"Circuit breaker triggered on {tag}: spent={self.session_spent} + est={est_tok} > cap={self.token_cap}"
            )

        used_before = _parse_used_credits(self.tc.get_api_usage())
        X_fit, y_fit, sw_note = X_tr, y_tr, "none"
        clf = self.tc.TabPFNClassifier(
            model_path="v4_default",
            n_estimators=4,
            thinking_mode=False,
            balance_probabilities=balance_probabilities,
        )
        if sample_weight is not None:
            try:
                clf.fit(X_fit, y_fit, sample_weight=sample_weight)
                sw_note = "native_sample_weight"
            except Exception:
                reps = np.maximum(1, np.rint(sample_weight).astype(int))
                X_fit = np.repeat(X_tr, reps, axis=0)
                y_fit = np.repeat(y_tr, reps, axis=0)
                clf = self.tc.TabPFNClassifier(
                    model_path="v4_default",
                    n_estimators=4,
                    thinking_mode=False,
                    balance_probabilities=balance_probabilities,
                )
                clf.fit(X_fit, y_fit)
                sw_note = "repeat_multiplicity_fallback"
        else:
            clf.fit(X_fit, y_fit)

        proba = np.asarray(clf.predict_proba(X_te), dtype=np.float64)
        used_after = _parse_used_credits(self.tc.get_api_usage())
        actual_delta = used_after - used_before
        self.session_spent += max(0, actual_delta)

        np.savez_compressed(cache_p, proba=proba)
        self._log_ledger(
            {
                "tag": tag,
                "task": "classification_proba",
                "train_shape": list(X_fit.shape),
                "test_shape": list(X_te.shape),
                "balance_probabilities": balance_probabilities,
                "sample_weight_mode": sw_note,
                "estimated_cost": est_tok,
                "used_before": used_before,
                "used_after": used_after,
                "actual_delta": actual_delta,
                "cumulative_session_spent": self.session_spent,
            }
        )
        print(f"  [API CLF] {tag:40s} | est={est_tok:6d} | delta={actual_delta:6d} | cum={self.session_spent:6d}/{self.token_cap}", flush=True)
        return proba


def _score_nf_predictions(y_true_N: np.ndarray, q05_N: np.ndarray, q50_N: np.ndarray, q95_N: np.ndarray, mass_kg: float) -> dict[str, Any]:
    mg = mass_kg * 9.81
    err = y_true_N - q50_N
    vec_err_N = np.linalg.norm(err, axis=1)
    cov90 = np.mean((y_true_N >= q05_N) & (y_true_N <= q95_N), axis=0)
    return {
        "n_test_rows": int(len(y_true_N)),
        "vec_rmse_N": round(float(np.sqrt(np.mean(vec_err_N ** 2))), 4),
        "vec_rmse_g": round(float(np.sqrt(np.mean(vec_err_N ** 2)) / mg), 5),
        "vec_mae_N": round(float(np.mean(vec_err_N)), 4),
        "axis_mae_N": round(float(mean_absolute_error(y_true_N, q50_N)), 4),
        "r2_weighted": round(float(r2_score(y_true_N, q50_N, multioutput="variance_weighted")), 4),
        "cov90_mean": round(float(np.mean(cov90)), 4),
        "cov90_axes": [round(float(v), 4) for v in cov90],
        "width90_mean_N": round(float(np.mean(q95_N - q05_N)), 4),
    }


def _fit_predict_nf_baselines(
    X_tr: np.ndarray,
    y_tr_N: np.ndarray,
    X_te: np.ndarray,
    sw: np.ndarray | None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    ridge_preds = np.zeros((len(X_te), 3), dtype=np.float64)
    lgb_q05 = np.zeros((len(X_te), 3), dtype=np.float64)
    lgb_q50 = np.zeros((len(X_te), 3), dtype=np.float64)
    lgb_q95 = np.zeros((len(X_te), 3), dtype=np.float64)

    for ax in range(3):
        r_pipe = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        r_pipe.fit(X_tr, y_tr_N[:, ax], ridge__sample_weight=sw)
        ridge_preds[:, ax] = r_pipe.predict(X_te)

        for alpha_q, dest in [(0.05, lgb_q05), (0.50, lgb_q50), (0.95, lgb_q95)]:
            m = LGBMRegressor(
                objective="quantile",
                alpha=alpha_q,
                n_estimators=150,
                learning_rate=0.05,
                num_leaves=31,
                random_state=42,
                n_jobs=1,
                verbose=-1,
            )
            m.fit(X_tr, y_tr_N[:, ax], sample_weight=sw)
            dest[:, ax] = m.predict(X_te)

    # Ridge Gaussian 90% residual conformal band on weighted train fit
    res_std = np.std(y_tr_N - make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X_tr, y_tr_N, ridge__sample_weight=sw).predict(X_tr), axis=0)
    r_out = {"q05": ridge_preds - 1.645 * res_std[None, :], "q50": ridge_preds, "q95": ridge_preds + 1.645 * res_std[None, :]}
    l_out = {"q05": lgb_q05, "q50": lgb_q50, "q95": lgb_q95}
    return r_out, l_out


def run_neural_fly_track(client: MeteredTabPFN4Client) -> dict[str, Any]:
    print("\n=== Track 1: Caltech Neural-Fly (Cross-Wind + Intel->Custom Transfer) ===", flush=True)
    nf_dir = ROOT / "data" / "raw" / "neural_fly"
    splits = build_neural_fly_splits(nf_dir)
    base = splits["base_low_wind_210"]
    X_base, y_base_N = base["X"], base["y"]
    mg_custom = NEURAL_FLY_VEHICLES["custom"]["mass_kg"] * 9.81

    regimes = [
        ("70wind", "custom_figure8_baseline_70wind"),
        ("70p20sint", "custom_figure8_baseline_70p20sint"),
        ("100wind", "custom_figure8_baseline_100wind"),
    ]
    exp = splits["experiment_splits"]

    # Gather guarded future slices + adapt slices for all 3 regimes
    te_blocks = {}
    for cond_name, fid in regimes:
        rec = exp[fid]
        fl = rec["flight"]
        ad_i, te_i = rec["adapt_idx"], rec["test_idx"]
        assert_neural_fly_guard_band(
            fl.t[ad_i], fl.sample_idx[ad_i], np.array([fid] * len(ad_i)),
            fl.t[te_i], fl.sample_idx[te_i], np.array([fid] * len(te_i)),
            min_guard_s=2.0, min_guard_samples=100,
        )
        te_blocks[cond_name] = {"flight": fl, "adapt_idx": ad_i, "test_idx": te_i}

    # 1) 0-Shot: Batch all 3 regimes into 3 calls (one per axis)
    X_te_all = np.vstack([te_blocks[c]["flight"].X[te_blocks[c]["test_idx"]] for c, _ in regimes])
    y_te_all_N = np.vstack([te_blocks[c]["flight"].y_fa[te_blocks[c]["test_idx"]] for c, _ in regimes])
    offsets = []
    pos = 0
    for c, _ in regimes:
        n_c = len(te_blocks[c]["test_idx"])
        offsets.append((c, pos, pos + n_c))
        pos += n_c

    r0, l0 = _fit_predict_nf_baselines(X_base, y_base_N, X_te_all, sw=None)
    t4_0_q05 = np.zeros_like(y_te_all_N)
    t4_0_q50 = np.zeros_like(y_te_all_N)
    t4_0_q95 = np.zeros_like(y_te_all_N)
    for ax in range(3):
        res = client.regress_quantiles(f"nf_0shot_batched_ax{ax}", X_base, y_base_N[:, ax], X_te_all)
        t4_0_q05[:, ax] = res["q05"]
        t4_0_q50[:, ax] = res["q50"]
        t4_0_q95[:, ax] = res["q95"]

    results: dict[str, Any] = {"regimes": {}, "intel_to_custom_transfer": {}}
    for c, s_i, e_i in offsets:
        results["regimes"][c] = {
            "shot_0": {
                "Ridge": _score_nf_predictions(y_te_all_N[s_i:e_i], r0["q05"][s_i:e_i], r0["q50"][s_i:e_i], r0["q95"][s_i:e_i], NEURAL_FLY_VEHICLES["custom"]["mass_kg"]),
                "LightGBM": _score_nf_predictions(y_te_all_N[s_i:e_i], l0["q05"][s_i:e_i], l0["q50"][s_i:e_i], l0["q95"][s_i:e_i], NEURAL_FLY_VEHICLES["custom"]["mass_kg"]),
                "TabPFN4": _score_nf_predictions(y_te_all_N[s_i:e_i], t4_0_q05[s_i:e_i], t4_0_q50[s_i:e_i], t4_0_q95[s_i:e_i], NEURAL_FLY_VEHICLES["custom"]["mass_kg"]),
            }
        }

    # 2) 20-Shot & 50-Shot per regime with sample_weight=5.0
    for k_shot in (20, 50):
        for cond_name, _ in regimes:
            fl = te_blocks[cond_name]["flight"]
            ad_i = te_blocks[cond_name]["adapt_idx"]
            te_i = te_blocks[cond_name]["test_idx"]
            pick = ad_i[np.linspace(0, len(ad_i) - 1, k_shot, dtype=int)]
            assert_neural_fly_guard_band(
                fl.t[pick], fl.sample_idx[pick], np.array([fl.flight_id] * k_shot),
                fl.t[te_i], fl.sample_idx[te_i], np.array([fl.flight_id] * len(te_i)),
            )
            X_tr_k = np.vstack([X_base, fl.X[pick]])
            y_tr_k = np.vstack([y_base_N, fl.y_fa[pick]])
            sw_k = np.concatenate([np.ones(len(X_base), dtype=np.float32), np.full(k_shot, 5.0, dtype=np.float32)])
            X_te_k = fl.X[te_i]
            y_te_k = fl.y_fa[te_i]

            rk, lk = _fit_predict_nf_baselines(X_tr_k, y_tr_k, X_te_k, sw=sw_k)
            q05_k, q50_k, q95_k = np.zeros_like(y_te_k), np.zeros_like(y_te_k), np.zeros_like(y_te_k)
            for ax in range(3):
                res = client.regress_quantiles(f"nf_{k_shot}shot_{cond_name}_ax{ax}", X_tr_k, y_tr_k[:, ax], X_te_k, sample_weight=sw_k)
                q05_k[:, ax] = res["q05"]
                q50_k[:, ax] = res["q50"]
                q95_k[:, ax] = res["q95"]

            results["regimes"][cond_name][f"shot_{k_shot}"] = {
                "Ridge": _score_nf_predictions(y_te_k, rk["q05"], rk["q50"], rk["q95"], NEURAL_FLY_VEHICLES["custom"]["mass_kg"]),
                "LightGBM": _score_nf_predictions(y_te_k, lk["q05"], lk["q50"], lk["q95"], NEURAL_FLY_VEHICLES["custom"]["mass_kg"]),
                "TabPFN4": _score_nf_predictions(y_te_k, q05_k, q50_k, q95_k, NEURAL_FLY_VEHICLES["custom"]["mass_kg"]),
            }

    # 3) Bonus Cross-Airframe Transfer (Intel 1.47 kg -> Custom 2.53 kg in dimensionless fa/(m*g), 6 calls)
    intel_fl = splits["intel_transfer_flights"]
    mg_intel = NEURAL_FLY_VEHICLES["intel"]["mass_kg"] * 9.81
    Xi_list, yi_g_list = [], []
    for f_in in intel_fl:
        pick_i = np.linspace(100, len(f_in.t) - 101, 42, dtype=int)
        Xi_list.append(f_in.X[pick_i])
        yi_g_list.append(f_in.y_fa[pick_i] / mg_intel)
    X_intel_210 = np.vstack(Xi_list)
    y_intel_210_g = np.vstack(yi_g_list)

    # 0-shot intel -> all 3 custom regimes (3 calls)
    t4_i0_q05, t4_i0_q50, t4_i0_q95 = np.zeros_like(y_te_all_N), np.zeros_like(y_te_all_N), np.zeros_like(y_te_all_N)
    for ax in range(3):
        res = client.regress_quantiles(f"nf_intel_0shot_ax{ax}", X_intel_210, y_intel_210_g[:, ax], X_te_all)
        t4_i0_q05[:, ax] = res["q05"] * mg_custom
        t4_i0_q50[:, ax] = res["q50"] * mg_custom
        t4_i0_q95[:, ax] = res["q95"] * mg_custom
    ri0, li0 = _fit_predict_nf_baselines(X_intel_210, y_intel_210_g * mg_custom, X_te_all, sw=None)

    for c, s_i, e_i in offsets:
        results["intel_to_custom_transfer"][f"shot_0_{c}"] = {
            "Ridge": _score_nf_predictions(y_te_all_N[s_i:e_i], ri0["q05"][s_i:e_i], ri0["q50"][s_i:e_i], ri0["q95"][s_i:e_i], NEURAL_FLY_VEHICLES["custom"]["mass_kg"]),
            "LightGBM": _score_nf_predictions(y_te_all_N[s_i:e_i], li0["q05"][s_i:e_i], li0["q50"][s_i:e_i], li0["q95"][s_i:e_i], NEURAL_FLY_VEHICLES["custom"]["mass_kg"]),
            "TabPFN4": _score_nf_predictions(y_te_all_N[s_i:e_i], t4_i0_q05[s_i:e_i], t4_i0_q50[s_i:e_i], t4_i0_q95[s_i:e_i], NEURAL_FLY_VEHICLES["custom"]["mass_kg"]),
        }

    # 20-shot intel -> custom 100wind (12.1 m/s) adaptation (3 calls)
    fl100 = te_blocks["100wind"]["flight"]
    ad100, te100 = te_blocks["100wind"]["adapt_idx"], te_blocks["100wind"]["test_idx"]
    pick100 = ad100[np.linspace(0, len(ad100) - 1, 20, dtype=int)]
    X_i20 = np.vstack([X_intel_210, fl100.X[pick100]])
    y_i20_g = np.vstack([y_intel_210_g, fl100.y_fa[pick100] / mg_custom])
    sw_i20 = np.concatenate([np.ones(len(X_intel_210), dtype=np.float32), np.full(20, 5.0, dtype=np.float32)])
    q05_i20, q50_i20, q95_i20 = np.zeros_like(fl100.y_fa[te100]), np.zeros_like(fl100.y_fa[te100]), np.zeros_like(fl100.y_fa[te100])
    for ax in range(3):
        res = client.regress_quantiles(f"nf_intel_20shot_100wind_ax{ax}", X_i20, y_i20_g[:, ax], fl100.X[te100], sample_weight=sw_i20)
        q05_i20[:, ax] = res["q05"] * mg_custom
        q50_i20[:, ax] = res["q50"] * mg_custom
        q95_i20[:, ax] = res["q95"] * mg_custom
    ri20, li20 = _fit_predict_nf_baselines(X_i20, y_i20_g * mg_custom, fl100.X[te100], sw=sw_i20)
    results["intel_to_custom_transfer"]["shot_20_100wind"] = {
        "Ridge": _score_nf_predictions(fl100.y_fa[te100], ri20["q05"], ri20["q50"], ri20["q95"], NEURAL_FLY_VEHICLES["custom"]["mass_kg"]),
        "LightGBM": _score_nf_predictions(fl100.y_fa[te100], li20["q05"], li20["q50"], li20["q95"], NEURAL_FLY_VEHICLES["custom"]["mass_kg"]),
        "TabPFN4": _score_nf_predictions(fl100.y_fa[te100], q05_i20, q50_i20, q95_i20, NEURAL_FLY_VEHICLES["custom"]["mass_kg"]),
    }
    return results


def _build_alfa_physical_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal 2.0s (10-tick at 5 Hz) inertial + residual features (zero wp/mode/alt/time)."""
    out = df.copy()
    # Core instantaneous tracking & inertial channels (no hud_alt, no t_rel_s, no wp_dist, no xtrack_err)
    base_cols = [
        "roll_err", "pitch_err", "yaw_err", "aspd_err",
        "roll_meas", "pitch_meas", "aspd_meas",
        "gyro_x", "gyro_y", "gyro_z", "acc_x", "acc_y", "acc_z",
        "gyro_norm", "acc_norm", "hud_throttle", "hud_climb",
    ]
    roll_targets = ["roll_err", "pitch_err", "yaw_err", "aspd_err", "gyro_norm", "acc_norm", "hud_climb"]
    feat_cols = list(base_cols)
    grp = out.groupby("flight_id", sort=False)
    for col in roll_targets:
        r_mean = grp[col].transform(lambda s: s.rolling(10, min_periods=1).mean())
        r_std = grp[col].transform(lambda s: s.rolling(10, min_periods=1).std()).fillna(0.0)
        out[f"{col}_w2s_diff"] = out[col] - r_mean
        out[f"{col}_w2s_std"] = r_std
        feat_cols.extend([f"{col}_w2s_diff", f"{col}_w2s_std"])
    return out, feat_cols


def _score_alfa_sequences(df_eval: pd.DataFrame, p_fault: np.ndarray, thresh: float = 0.50, persist_ticks: int = 3) -> dict[str, Any]:
    """Sequence-level scoring with causal 3-tick (0.6 s) persistence filter."""
    work = df_eval[["flight_id", "t_rel_s", "y_fault", "has_emergency_reaction", "eval_allowed"]].copy()
    work["p"] = np.asarray(p_fault, dtype=np.float64)
    valid = work[work["eval_allowed"]].copy()

    step_roc = round(float(roc_auc_score(valid["y_fault"], valid["p"])), 4)
    step_pr = round(float(average_precision_score(valid["y_fault"], valid["p"])), 4)

    def _subset_metrics(sub: pd.DataFrame) -> dict[str, Any]:
        tp = 0
        fn = 0
        fp_nom = 0
        tn_nom = 0
        pre_onset_fp_flights = 0
        delays: list[float] = []

        for fid, g in sub.groupby("flight_id", sort=False):
            g = g.sort_values("t_rel_s")
            t = g["t_rel_s"].to_numpy()
            y = g["y_fault"].to_numpy()
            p = g["p"].to_numpy()
            has_fault = bool(np.any(y == 1))

            # Causal 3-tick consecutive exceedance after 2.0s startup
            consec = 0
            trigger_times = []
            for ti, pi in zip(t, p):
                if ti < 2.0:
                    continue
                consec = (consec + 1) if (pi >= thresh) else 0
                if consec >= persist_ticks:
                    trigger_times.append(float(ti))

            if not has_fault:
                if trigger_times:
                    fp_nom += 1
                else:
                    tn_nom += 1
            else:
                t_onset = float(t[y == 1][0])
                pre_triggers = [ti for ti in trigger_times if ti < t_onset]
                post_triggers = [ti for ti in trigger_times if ti >= t_onset]
                if pre_triggers:
                    pre_onset_fp_flights += 1
                if post_triggers:
                    tp += 1
                    delays.append(float(post_triggers[0] - t_onset))
                else:
                    fn += 1

        prec_nom = tp / max(tp + fp_nom, 1)
        prec_strict = tp / max(tp + fp_nom + pre_onset_fp_flights, 1)
        rec = tp / max(tp + fn, 1)
        return {
            "n_fault_flights": int(tp + fn),
            "n_nominal_flights": int(fp_nom + tn_nom),
            "tp_flights": int(tp),
            "fn_flights": int(fn),
            "fp_nominal_flights": int(fp_nom),
            "pre_onset_fp_flights": int(pre_onset_fp_flights),
            "seq_precision": round(float(prec_nom), 4),
            "seq_precision_strict": round(float(prec_strict), 4),
            "seq_recall": round(float(rec), 4),
            "nominal_false_alarm_rate": round(float(fp_nom / max(fp_nom + tn_nom, 1)), 4),
            "add_s": round(float(np.mean(delays)), 3) if delays else None,
            "mdd_s": round(float(np.max(delays)), 3) if delays else None,
        }

    return {
        "threshold": float(thresh),
        "persist_ticks": int(persist_ticks),
        "step_roc_auc": step_roc,
        "step_pr_auc": step_pr,
        "full_set": _subset_metrics(valid),
        "no_emr_subset": _subset_metrics(valid[~valid["has_emergency_reaction"]]),
    }


def run_alfa_track(client: MeteredTabPFN4Client) -> dict[str, Any]:
    print("\n=== Track 2: CMU AirLab ALFA (5-Date GroupKFold 0-Shot & 20-Shot Calibration) ===", flush=True)
    alfa_df, _ = build_alfa_dataset(ROOT / "data" / "raw" / "alfa", dt_s=0.2)
    assert_alfa_date_disjoint(alfa_df)

    labeled = alfa_df[alfa_df["fault_ground_truth_known"]].reset_index(drop=True)
    labeled, feat_cols = _build_alfa_physical_features(labeled)
    dates = sorted(labeled["flight_date"].unique().tolist())

    X_all = labeled[feat_cols].to_numpy(dtype=np.float32)
    y_all = labeled["y_fault"].to_numpy(dtype=np.int64)

    # Identify per-date 20-shot healthy baseline rows (t in [2..22s] on a flight with >=40s pre-fault healthy
    # segment, keeping all 10 no_failure flights 100% untouched for False Alarm evaluation; exclude [0..24s] with 2s guard)
    labeled["eval_allowed"] = True
    cal_rows_by_date: dict[str, np.ndarray] = {}
    for d in dates:
        d_df = labeled[labeled["flight_date"] == d]
        cand_fids = []
        for fid_c, g_c in d_df[d_df["fault_category"] != "no_failure"].groupby("flight_id"):
            y0_max_t = float(g_c.loc[g_c["y_fault"] == 0, "t_rel_s"].max()) if (g_c["y_fault"] == 0).any() else 0.0
            if y0_max_t >= 35.0:
                cand_fids.append((y0_max_t, fid_c))
        cal_fid = sorted(cand_fids, reverse=True)[0][1]
        cand = labeled.index[(labeled["flight_id"] == cal_fid) & (labeled["y_fault"] == 0) & (labeled["t_rel_s"] >= 2.0) & (labeled["t_rel_s"] <= 22.0)].to_numpy()
        pick = cand[np.linspace(0, len(cand) - 1, min(20, len(cand)), dtype=int)]
        cal_rows_by_date[d] = pick
        # Strict 2.0s guard band after t=22.0s on the chosen calibration flight
        labeled.loc[(labeled["flight_id"] == cal_fid) & (labeled["t_rel_s"] <= 24.0), "eval_allowed"] = False

    preds_lgb_0 = np.zeros(len(labeled), dtype=np.float64)
    preds_rf_0 = np.zeros(len(labeled), dtype=np.float64)
    preds_t4_0 = np.zeros(len(labeled), dtype=np.float64)

    preds_lgb_20 = np.zeros(len(labeled), dtype=np.float64)
    preds_rf_20 = np.zeros(len(labeled), dtype=np.float64)
    preds_t4_20 = np.zeros(len(labeled), dtype=np.float64)

    for d in dates:
        tr_idx = labeled.index[labeled["flight_date"] != d].to_numpy()
        te_idx = labeled.index[labeled["flight_date"] == d].to_numpy()
        X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
        X_te = X_all[te_idx]

        # 0-Shot Date-Grouped CV
        lgb = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, class_weight="balanced", random_state=42, n_jobs=1, verbose=-1)
        lgb.fit(X_tr, y_tr)
        preds_lgb_0[te_idx] = lgb.predict_proba(X_te)[:, 1]

        rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=1)
        rf.fit(X_tr, y_tr)
        preds_rf_0[te_idx] = rf.predict_proba(X_te)[:, 1]

        p_t4_0 = client.classify_proba(f"alfa_0shot_{d}", X_tr, y_tr, X_te, balance_probabilities=True)
        preds_t4_0[te_idx] = p_t4_0[:, 1]

        # 20-Shot Target-Day Healthy Baseline Calibration (sample_weight=3.0)
        cal_idx = cal_rows_by_date[d]
        X_tr_20 = np.vstack([X_tr, X_all[cal_idx]])
        y_tr_20 = np.concatenate([y_tr, y_all[cal_idx]])
        sw_20 = np.concatenate([np.ones(len(X_tr), dtype=np.float32), np.full(len(cal_idx), 3.0, dtype=np.float32)])

        lgb20 = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, class_weight="balanced", random_state=42, n_jobs=1, verbose=-1)
        lgb20.fit(X_tr_20, y_tr_20, sample_weight=sw_20)
        preds_lgb_20[te_idx] = lgb20.predict_proba(X_te)[:, 1]

        rf20 = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=1)
        rf20.fit(X_tr_20, y_tr_20, sample_weight=sw_20)
        preds_rf_20[te_idx] = rf20.predict_proba(X_te)[:, 1]

        p_t4_20 = client.classify_proba(f"alfa_20shot_{d}", X_tr_20, y_tr_20, X_te, sample_weight=sw_20, balance_probabilities=True)
        preds_t4_20[te_idx] = p_t4_20[:, 1]

    # Pick balanced sequence threshold on OOF step probabilities (or standard 0.50; report fixed 0.50 for zero threshold peeking)
    return {
        "n_features": len(feat_cols),
        "feature_names": feat_cols,
        "n_eval_rows": int(labeled["eval_allowed"].sum()),
        "models_0shot": {
            "LightGBM": _score_alfa_sequences(labeled, preds_lgb_0, thresh=0.50),
            "RandomForest": _score_alfa_sequences(labeled, preds_rf_0, thresh=0.50),
            "TabPFN4": _score_alfa_sequences(labeled, preds_t4_0, thresh=0.50),
        },
        "models_20shot_target_day": {
            "LightGBM": _score_alfa_sequences(labeled, preds_lgb_20, thresh=0.50),
            "RandomForest": _score_alfa_sequences(labeled, preds_rf_20, thresh=0.50),
            "TabPFN4": _score_alfa_sequences(labeled, preds_t4_20, thresh=0.50),
        },
    }


def main() -> None:
    client = MeteredTabPFN4Client(token_cap=TOKEN_CAP)
    print(f"Starting credits used: {client.start_used} | Hard session cap: {TOKEN_CAP}", flush=True)

    nf_res = run_neural_fly_track(client)
    alfa_res = run_alfa_track(client)

    end_used = _parse_used_credits(client.tc.get_api_usage())
    summary = {
        "token_budget": {
            "hard_cap": TOKEN_CAP,
            "start_used_credits": client.start_used,
            "end_used_credits": end_used,
            "session_actual_delta": end_used - client.start_used,
            "ledger_cumulative_delta": client.session_spent,
            "remaining_monthly_credits": 50_000_000 - end_used,
        },
        "track1_neural_fly": nf_res,
        "track2_cmu_alfa": alfa_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nWROTE {OUT_JSON} | Total actual delta = {end_used - client.start_used} / {TOKEN_CAP}", flush=True)


if __name__ == "__main__":
    main()
