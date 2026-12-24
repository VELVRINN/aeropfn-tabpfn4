"""Phase 2 packaging tests: zero-key media assets, 6 figures, and headless Streamlit AppTest."""

from __future__ import annotations

import ast
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


def test_phase2_figures_clips_and_gif_budgets() -> None:
    fig_names = [
        "fig1_t4_latency_roofline.png",
        "fig2_sim_survival_and_rmse.png",
        "fig3_safety_and_fpv_pixels.png",
        "fig4_neural_fly_sim2real.png",
        "fig5_alfa_fault_detection.png",
        "fig6_aeropfn_architecture.png",
    ]
    for name in fig_names:
        p = ROOT / "assets" / "figures" / name
        assert p.exists() and p.stat().st_size > 50_000, f"Missing or tiny figure {p}"
        with Image.open(p) as im:
            assert im.width >= 3000 and im.height >= 1200

    clips_dir = ROOT / "assets" / "clips"
    expected_mp4s = [
        "clip_snowstorm_pid_vs_aeropfn.mp4",
        "clip_rotor_fault_pid_vs_aeropfn.mp4",
        "clip_flythrough_aeropfn_track_fpv.mp4",
        "clip_fpv_pixel_flight.mp4",
    ]
    for name in expected_mp4s:
        p = clips_dir / name
        assert p.exists() and p.stat().st_size > 10_000

    gif_p = clips_dir / "hero_rotor_fault.gif"
    assert gif_p.exists() and gif_p.stat().st_size < 1_800_000
    with Image.open(gif_p) as im:
        assert im.size == (640, 240)
        assert getattr(im, "n_frames", 1) >= 24

    total_clips_bytes = sum(f.stat().st_size for f in clips_dir.iterdir() if f.is_file())
    assert total_clips_bytes <= 4 * 1024 * 1024

    for kf in (
        "keyframe_snowstorm.png",
        "keyframe_rotor_fault.png",
        "keyframe_flythrough.png",
        "keyframe_fpv_pixel.png",
    ):
        kp = ROOT / "assets" / "keyframes" / kf
        assert kp.exists() and kp.stat().st_size > 1000
        with Image.open(kp) as im:
            assert im.size == (1280, 480)


def test_app_is_strictly_zero_key_and_self_contained() -> None:
    app_path = ROOT / "app" / "aeropfn_app.py"
    src = app_path.read_text()
    assert "data/raw" not in src
    assert "tabpfn_client" not in src

    tree = ast.parse(src)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    forbidden = {"tabpfn", "tabpfn_client", "mujoco", "torch", "lightgbm", "aeropfn"}
    assert imported.isdisjoint(forbidden), f"App imports heavy/keyed modules: {imported & forbidden}"


def test_streamlit_app_interactive_transitions() -> None:
    app_path = ROOT / "app" / "aeropfn_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20.0)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4
    assert len(at.metric) >= 8

    # Exercise Tab 1 scenario selector
    at.selectbox(key="hero_clip_select").select(
        "2. Snowstorm Hover (Combined Wind + Gust + Dryden): PID vs. AeroPFN"
    ).run()
    assert not at.exception

    # Exercise Tab 2 regime selector & frequency budget slider
    at.selectbox(key="sim_regime_select").select(
        "Hover: rotor_fault_m0 (-30% M0 @ 3s, 10 seeds)"
    ).run()
    assert not at.exception
    at.slider(key="hz_budget_slider").set_value(30).run()
    assert not at.exception

    # Exercise Tab 3 Neural-Fly -> ALFA toggle -> No-EMR toggle
    at.selectbox(key="nf_regime_select").select("70p20sint").run()
    at.selectbox(key="nf_shot_select").select("shot_50").run()
    assert not at.exception

    at.radio(key="real_track_select").set_value(
        "Track 2: CMU AirLab ALFA (Fixed-Wing Fault Triage)"
    ).run()
    assert not at.exception
    at.selectbox(key="alfa_subset_select").select("no_emr_subset").run()
    assert not at.exception
