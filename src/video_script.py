"""Canonical 7-beat documentary walkthrough script manifest for AeroPFN (Door 17)."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ScriptChunk:
    """Single spoken sentence/chunk with caption, cadence pause, lower-third, and visual plan."""

    chunk_id: str
    beat: int
    beat_title: str
    spoken: str
    caption: str
    pause_after_s: float
    visual_kind: str  # "sim_clip" | "figure" | "app_clip" | "html_card"
    visual_target: str
    clip_offset_s: float | None = None
    clip_slowmo: float = 1.0
    lower_third_title: str | None = None
    lower_third_sub: str | None = None
    spotlight_mode: str | None = None  # "tier_split" | "lr_split" | "three_panel" | None
    split_callouts: tuple[str, str] | None = None
    fault_pulse_s: float | None = None
    cutaway_target: str | None = None
    cutaway_at_frac: float | None = None


DOCUMENTARY_INSTRUCT = (
    "Calm, warm, confident male tech explainer speaking at a steady "
    "unhurried pace with natural pauses, clear articulation, and friendly energy."
)

INTRO_SILENCE_S = 0.30
OUTRO_TAIL_S = 1.35

BEATS_META: dict[int, str] = {
    1: "01 · Rotor-Fault Hook",
    2: "02 · 24 Hz Stacking",
    3: "03 · MuJoCo Suite",
    4: "04 · Safety & FPV",
    5: "05 · Real UAVs",
    6: "06 · Honest Tradeoffs",
    7: "07 · One-Cmd Repro",
}

SCRIPT_CHUNKS: list[ScriptChunk] = [
    # Beat 1: Hook — Giving Tabby Wings (live clip_rotor_fault_pid_vs_aeropfn.mp4)
    ScriptChunk(
        chunk_id="b1_c1",
        beat=1,
        beat_title="Giving Tabby Wings",
        spoken=(
            "Pine's scout drones crash the moment snowstorms or rotor failures strike mid-flight. "
            "Watch left versus right: nominal P-I-D flips violently when Motor Zero loses thirty percent thrust."
        ),
        caption="Left: Nominal DSL PID flips past 0.40 rad when Motor 0 loses 30% thrust at t = 3.0 s.",
        pause_after_s=0.26,
        visual_kind="sim_clip",
        visual_target="assets/clips/clip_rotor_fault_pid_vs_aeropfn.mp4",
        clip_offset_s=0.4,
        clip_slowmo=1.65,
        lower_third_title="AEROPFN · ADVENT OF TABPFN-4 DOOR 17",
        lower_third_sub="MuJoCo Crazyflie 2.X · 24 Hz Closed-Loop Control · Table-4 Sensor Noise",
        split_callouts=("LEFT: NOMINAL PID · CRASH (0% SURVIVAL)", "RIGHT: AEROPFN-ONLINE · 83 ms RECOVERY"),
        fault_pulse_s=4.29,
    ),
    ScriptChunk(
        chunk_id="b1_c2",
        beat=1,
        beat_title="Giving Tabby Wings",
        spoken=(
            "On the right, Aero P-F-N isolates the exact failing rotor in eighty-three milliseconds, "
            "reallocates thrust, and holds level hover with zero gradient updates."
        ),
        caption="Right: AeroPFN isolates Motor 0 in 83.3 ms and holds upright hover (100% vs. 0% survival).",
        pause_after_s=0.62,
        visual_kind="sim_clip",
        visual_target="assets/clips/clip_rotor_fault_pid_vs_aeropfn.mp4",
        clip_offset_s=3.0,
        clip_slowmo=2.15,
        split_callouts=("LEFT: NOMINAL PID · CRASHED & FROZEN", "RIGHT: AEROPFN-ONLINE · LEVEL HOVER (10/10 SEEDS)"),
    ),
    # Beat 2: Two-Tier Architecture & Target-ID Stacking (progressive spotlights on fig6 + fig1)
    ScriptChunk(
        chunk_id="b2_c1",
        beat=2,
        beat_title="Target-ID Stacking @ 24 Hz",
        spoken=(
            "Aero P-F-N splits into two tiers: local Tab P-F-N three point five fast runs compiled inside a twenty-four Hertz loop, "
            "while hosted Tab P-F-N four handles asynchronous real-flight transfer."
        ),
        caption="Tier 1: Local T4 TabPFN-3.5-Fast (int8 KV-cache, compile=True) @ 24 Hz · Tier 2: Hosted TabPFN-4 API.",
        pause_after_s=0.26,
        visual_kind="figure",
        visual_target="assets/figures/fig6_aeropfn_architecture.png",
        lower_third_title="TWO-TIER AEROPFN ARCHITECTURE",
        lower_third_sub="Zero-Token Local 24 Hz Loop + Metered Hosted TabPFN-4 Hardware Transfer",
        spotlight_mode="tier_split",
    ),
    ScriptChunk(
        chunk_id="b2_c2",
        beat=2,
        beat_title="Target-ID Stacking @ 24 Hz",
        spoken=(
            "Calling six axes in a loop takes one hundred ninety milliseconds. "
            "Stacking them into one table cuts latency six point three X to twenty-nine milliseconds — "
            "plus direct behavior cloning hovers at thirty-two point eight Hertz."
        ),
        caption="Target-ID Stacking cuts latency 6.3x (189.9 ms -> 29.0-30.8 ms, p95 <= 38.2 ms) · Direct BC: 100% @ 32.8 Hz.",
        pause_after_s=0.62,
        visual_kind="figure",
        visual_target="assets/figures/fig1_t4_latency_roofline.png",
        spotlight_mode="lr_split",
    ),
    # Beat 3: Closed-Loop MuJoCo Crazyflie 2.x Proof (clip_snowstorm + cutaway + clip_flythrough + fig2)
    ScriptChunk(
        chunk_id="b3_c1",
        beat=3,
        beat_title="Closed-Loop MuJoCo Suite",
        spoken=(
            "Across seven controllers, four regimes, and ten noisy seeds in MuJoCo, "
            "Aero P-F-N survives one hundred percent of snowstorms and cuts hover error zero point two five meters over P-I-D."
        ),
        caption="Snowstorm Hover (Table-4 noise): 100% survival, 0.643 m RMSE (-0.252 m vs. PID, p = 0.000).",
        pause_after_s=0.26,
        visual_kind="sim_clip",
        visual_target="assets/clips/clip_snowstorm_pid_vs_aeropfn.mp4",
        clip_offset_s=0.2,
        clip_slowmo=1.60,
        lower_third_title="CLOSED-LOOP MUJOCO BENCHMARK",
        lower_third_sub="7 Controllers × 4 Regimes × 10 Noisy Seeds · 240 Hz mjc_gnd_drag_dw Physics",
        split_callouts=("LEFT: NOMINAL PID · 90% SURVIVAL (0.895 m)", "RIGHT: AEROPFN-ONLINE · 100% SURVIVAL (0.643 m)"),
        cutaway_target="assets/clips/clip_flythrough_aeropfn_track_fpv.mp4",
        cutaway_at_frac=0.58,
    ),
    ScriptChunk(
        chunk_id="b3_c2",
        beat=3,
        beat_title="Closed-Loop MuJoCo Suite",
        spoken=(
            "In FlyThrough obstacle navigation, Aero P-F-N captures the most snowstorm gates "
            "and stands as the sole one hundred percent survivor under compound faults."
        ),
        caption="FlyThrough (15 s): 1.8/5 snowstorm gates (PID 0.0/5) and sole 100% survivor under compound faults.",
        pause_after_s=0.26,
        visual_kind="sim_clip",
        visual_target="assets/clips/clip_flythrough_aeropfn_track_fpv.mp4",
        clip_offset_s=1.2,
        clip_slowmo=1.05,
        split_callouts=("LEFT: CHASE CAMERA · GATE TRAVERSAL", "RIGHT: ONBOARD FPV · 100% COMPOUND SURVIVAL"),
    ),
    ScriptChunk(
        chunk_id="b3_c3",
        beat=3,
        beat_title="Closed-Loop MuJoCo Suite",
        spoken=(
            "Look at the Motor Zero rotor fault bar: one hundred percent survival versus zero percent across all six baselines."
        ),
        caption="Rotor M0 (-30%): AeroPFN-Online+Safety hits 100% survival vs. 0% across all six baselines.",
        pause_after_s=0.62,
        visual_kind="figure",
        visual_target="assets/figures/fig2_sim_survival_and_rmse.png",
        spotlight_mode="left_focus",
    ),
    # Beat 4: Uncertainty Safety, 16/16 Motor Isolation & 32 Hz FPV Pixels (fig3 spotlight + clip_fpv)
    ScriptChunk(
        chunk_id="b4_c1",
        beat=4,
        beat_title="Safety & 32 Hz FPV",
        spoken=(
            "One forward pass returns both the mean and ninety-minus-ten uncertainty bounds. "
            "Our B-inverse supervisor isolates all four rotors sixteen for sixteen in eighty-three milliseconds with zero false alarms."
        ),
        caption="Single-pass [q10, q90] + B_inv isolates 16/16 motors in 83.3 ms with 0/26 clean false alarms (0% -> 100%).",
        pause_after_s=0.26,
        visual_kind="figure",
        visual_target="assets/figures/fig3_safety_and_fpv_pixels.png",
        lower_third_title="CONFORMAL SAFETY & B_INV ISOLATION",
        lower_third_sub="16/16 Exact Motor ID in 83.3 ms · 0/26 Clean False Alarms · Zero Gradient Steps",
        spotlight_mode="lr_split",
    ),
    ScriptChunk(
        chunk_id="b4_c2",
        beat=4,
        beat_title="Safety & 32 Hz FPV",
        spoken=(
            "Even better: stacking sixteen-by-eight grayscale frames plus optical flow into a two-hundred-fifty-six column table "
            "stabilizes flight one hundred percent at thirty-two point one Hertz from raw pixels alone."
        ),
        caption="FPV_Raw256_Flow: 100% survival (96/96 steps, 0.364 m RMSE @ 32.1 Hz) vs. 0% for static pixels.",
        pause_after_s=0.62,
        visual_kind="sim_clip",
        visual_target="assets/clips/clip_fpv_pixel_flight.mp4",
        clip_offset_s=0.0,
        clip_slowmo=2.95,
        split_callouts=("LEFT: 48×64 ONBOARD FPV CAMERA", "RIGHT: 256-COL PIXEL + FLOW TABLE (32.1 Hz)"),
    ),
    # Beat 5: Real Physical UAV Hardware Transfer (fig4 spotlight + live App Tab 3 ALFA)
    ScriptChunk(
        chunk_id="b5_c1",
        beat=5,
        beat_title="Real Physical UAVs",
        spoken=(
            "Moving to real hardware via hosted Tab P-F-N four: on Caltech Neural-Fly, "
            "twenty shots halve unseen wind and gust error with ninety-one percent coverage, and win Intel-to-Custom cross-airframe transfer."
        ),
        caption="Caltech Neural-Fly: 70wind 4.70->2.36 N, 70p20sint 5.70->2.57 N (91.1% cov90), Intel->Custom 3.02 N.",
        pause_after_s=0.28,
        visual_kind="figure",
        visual_target="assets/figures/fig4_neural_fly_sim2real.png",
        lower_third_title="CALTECH NEURAL-FLY HARDWARE",
        lower_third_sub="2.53 kg Custom PX4 Quadrotor · 12.1 m/s Wind Tunnel · Hosted TabPFN-4 API",
        spotlight_mode="three_panel",
    ),
    ScriptChunk(
        chunk_id="b5_c2",
        beat=5,
        beat_title="Real Physical UAVs",
        spoken=(
            "On C-M-U ALFA fixed-wing flights, Tab P-F-N four reaches ninety-four point four percent recall overall "
            "and eighty-nine point five percent pre-reaction, cutting worst-case delay nearly four-X."
        ),
        caption="CMU AirLab ALFA: 94.4% Full / 89.5% No-EMR recall · 3.33 s ADD · 13.2 s MDD (vs. 30.2-50.4 s).",
        pause_after_s=0.62,
        visual_kind="app_clip",
        visual_target="tab3_alfa",
        clip_offset_s=49.5,
        lower_third_title="CMU AIRLAB ALFA HARDWARE",
        lower_third_sub="Carbon-Z T-28 Fixed-Wing · Flight-Day Disjoint Mid-Flight Actuator Failures",
    ),
    # Beat 6: Honest Engineering Tradeoffs (App Tab 2 clean payload_40 + App Tab 4 ledger)
    ScriptChunk(
        chunk_id="b6_c1",
        beat=6,
        beat_title="Honest Engineering Tradeoffs",
        spoken=(
            "Staying honest about limits: continuous E-F-R-L-S beats delayed refits on steady forty-percent payload jumps, "
            "and HoverAviary's tight tilt cap breaks every controller under simultaneous storm and rotor loss."
        ),
        caption="payload_40: EF-RLS 0.737 m vs. AeroPFN 0.850 m (p = 0.028) · Hover compound: 0% all 7 (10/10 M2 isolated).",
        pause_after_s=0.26,
        visual_kind="app_clip",
        visual_target="tab2_lab",
        clip_offset_s=0.5,
        lower_third_title="HONEST ENGINEERING TRADEOFFS",
        lower_third_sub="Where Continuous Recursive RLS & Strict Control-Rate Budgets Still Win",
    ),
    ScriptChunk(
        chunk_id="b6_c2",
        beat=6,
        beat_title="Honest Engineering Tradeoffs",
        spoken=(
            "On twelve-meter-per-second constant wind, linear Ridge extrapolates better, "
            "and thirty-one millisecond G-P-U steps trade compute for zero-gradient adaptability over sub-millisecond P-I-D."
        ),
        caption="Neural-Fly 100wind: Ridge 3.67/3.13 N > TabPFN-4 4.72/6.69 N · T4 31 ms vs. 0.5 ms CPU PID.",
        pause_after_s=0.62,
        visual_kind="app_clip",
        visual_target="tab4_ledger",
        clip_offset_s=17.8,
    ),
    # Beat 7: Reproduce in One Command (html_card:outro_card + live PiP drone loop)
    ScriptChunk(
        chunk_id="b7_c1",
        beat=7,
        beat_title="One-Command Repro",
        spoken=(
            "Launch Pine's Flight Deck offline with make dashboard, verify all thirteen tests with zero keys via make verify, "
            "and fetch Neural-Fly cleanly at runtime within our four hundred forty-four thousand audited credits."
        ),
        caption="Zero-Key Replay: make dashboard · make verify (13 passed, 0 warnings) · 444,000 / 500,000 TabPFN-4 tokens.",
        pause_after_s=OUTRO_TAIL_S,
        visual_kind="html_card",
        visual_target="outro_card",
    ),
]


def export_manifest() -> dict:
    """Return JSON-serializable manifest with word-count & pacing telemetry."""
    chunks = [asdict(c) for c in SCRIPT_CHUNKS]
    total_words = sum(len(c.spoken.split()) for c in SCRIPT_CHUNKS)
    total_pauses = INTRO_SILENCE_S + sum(c.pause_after_s for c in SCRIPT_CHUNKS)
    return {
        "instruct": DOCUMENTARY_INSTRUCT,
        "intro_silence_s": INTRO_SILENCE_S,
        "outro_tail_s": OUTRO_TAIL_S,
        "total_chunks": len(chunks),
        "total_words": total_words,
        "total_pause_s": round(total_pauses, 2),
        "estimated_duration_120wpm_s": round(total_words / (120.0 / 60.0) + total_pauses, 1),
        "estimated_duration_130wpm_s": round(total_words / (130.0 / 60.0) + total_pauses, 1),
        "beats_meta": BEATS_META,
        "chunks": chunks,
    }


def render_markdown() -> str:
    """Render docs/video_script.md directly from SCRIPT_CHUNKS."""
    m = export_manifest()
    lines = [
        "# Door 17 Walkthrough Video Script — AeroPFN (`Qwen3-TTS Ryan` Documentary Cut)",
        "",
        f"- **Target Pacing:** Natural Documentary (`1.035x` Ryan, ~119 WPM) | **Spoken Words:** {m['total_words']} | "
        f"**Cadence Pauses + 1.35s Resolution Tail:** {m['total_pause_s']:.2f}s | "
        f"**Mastered Runtime:** ~198-200s (~3:19)",
        f"- **Voice Direction (`instruct`):** `{DOCUMENTARY_INSTRUCT}`",
        "- **Editorial Style:** Full-bleed `1820×682` MuJoCo flight clips with `0.6 s` rotor-fault pulse + split callouts, supersampled zero-jitter progressive figure spotlights, framed engineering browser demos, minimalist `3 px` bottom progress hairline + fade-in/out lower-thirds, evolving warm `Cmaj9→Am9→Fmaj9→G6sus4` underscore, and subtle transition/telemetry foley.",
        "",
        "---",
        "",
    ]
    current_beat = None
    for c in SCRIPT_CHUNKS:
        if c.beat != current_beat:
            current_beat = c.beat
            lines.append(f"## Beat {c.beat}: {c.beat_title}")
            lines.append("")
        pause_tag = (
            f"[OUTRO TAIL {c.pause_after_s:.2f}s]"
            if c.chunk_id == "b7_c1"
            else (f"[BEAT {c.pause_after_s:.2f}s]" if c.pause_after_s >= 0.55 else f"[PAUSE {c.pause_after_s:.2f}s]")
        )
        lines.append(f"### `{c.chunk_id}` — `{c.visual_kind}:{c.visual_target}`")
        lines.append(f"- **Spoken:** {c.spoken} `{pause_tag}`")
        lines.append(f"- **Caption:** `{c.caption}`")
        if c.lower_third_title:
            lines.append(f"- **Lower-Third (3.8s fade):** `{c.lower_third_title}` — *{c.lower_third_sub}*")
        if c.spotlight_mode:
            lines.append(f"- **Editorial Motion:** 2x supersampled drift + `{c.spotlight_mode}` progressive spotlight")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    md_path = root / "docs" / "video_script.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown())
    print(json.dumps({k: v for k, v in export_manifest().items() if k != "chunks"}, indent=2))
