"""Canonical 7-beat studio walkthrough script manifest for AeroPFN (Door 17)."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ScriptChunk:
    """Single spoken sentence/chunk with matched caption, pause, and visual metadata."""

    chunk_id: str
    beat: int
    beat_title: str
    spoken: str
    caption: str
    pause_after_s: float
    kpi_badge: str
    visual_kind: str  # "sim_clip" | "figure" | "app_clip" | "html_card"
    visual_target: str
    clip_offset_s: float | None = None
    clip_slowmo: float = 1.0


DOCUMENTARY_INSTRUCT = (
    "Calm, warm, confident male tech explainer speaking at a steady "
    "unhurried pace with natural pauses, clear articulation, and friendly energy."
)

INTRO_SILENCE_S = 0.45

BEATS_META: dict[int, str] = {
    1: "01 · Winged Hook",
    2: "02 · 24 Hz Stacking",
    3: "03 · MuJoCo Suite",
    4: "04 · Safety & FPV",
    5: "05 · Real UAVs",
    6: "06 · Tradeoffs",
    7: "07 · One-Cmd Repro",
}

SCRIPT_CHUNKS: list[ScriptChunk] = [
    # Beat 1 (0:00-0:24): Hook — Giving Tabby Wings (live clip_rotor_fault_pid_vs_aeropfn.mp4)
    ScriptChunk(
        chunk_id="b1_c1",
        beat=1,
        beat_title="Giving Tabby Wings",
        spoken=(
            "Pine's scout drones crash the moment snowstorms or rotor failures strike mid-flight. "
            "Watch left versus right: nominal P-I-D flips violently when Motor Zero loses thirty percent thrust."
        ),
        caption="Left: Nominal DSL PID flips past 0.40 rad when Motor 0 loses 30% thrust @ t=3.0s.",
        pause_after_s=0.45,
        kpi_badge="Advent of TabPFN-4 · Door 17 (AeroPFN)",
        visual_kind="sim_clip",
        visual_target="assets/clips/clip_rotor_fault_pid_vs_aeropfn.mp4",
        clip_offset_s=0.5,
        clip_slowmo=1.95,
    ),
    ScriptChunk(
        chunk_id="b1_c2",
        beat=1,
        beat_title="Giving Tabby Wings",
        spoken=(
            "On the right, Aero P-F-N isolates the exact failing rotor in eighty-three milliseconds, "
            "reallocates thrust, and holds level hover with zero gradient updates."
        ),
        caption="Right: AeroPFN isolates M0 in 83.3 ms and hovers upright (100% vs. 0% survival).",
        pause_after_s=0.80,
        kpi_badge="M0 Fault Survival: 100% vs. 0%",
        visual_kind="sim_clip",
        visual_target="assets/clips/clip_rotor_fault_pid_vs_aeropfn.mp4",
        clip_offset_s=2.6,
        clip_slowmo=2.30,
    ),
    # Beat 2 (0:24-0:52): Two-Tier Architecture & Target-ID Stacking (fig6 + fig1)
    ScriptChunk(
        chunk_id="b2_c1",
        beat=2,
        beat_title="Target-ID Stacking @ 24 Hz",
        spoken=(
            "Aero P-F-N splits into two tiers: local Tab P-F-N three point five fast runs compiled inside a twenty-four Hertz loop, "
            "while hosted Tab P-F-N four handles asynchronous real-flight transfer."
        ),
        caption="Tier 1: T4 TabPFN-3.5-Fast (int8 KV-cache, compile=True) @ 24 Hz · Tier 2: TabPFN-4 API.",
        pause_after_s=0.45,
        kpi_badge="Two-Tier Control + Sim-to-Real",
        visual_kind="figure",
        visual_target="assets/figures/fig6_aeropfn_architecture.png",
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
        caption="Target-ID Stacking: 189.9 ms -> 29.0-30.8 ms (p95<=38.2 ms) · Direct BC: 100% @ 32.8 Hz.",
        pause_after_s=0.80,
        kpi_badge="6.3x Faster: 29.0 ms (< 41.7 ms)",
        visual_kind="figure",
        visual_target="assets/figures/fig1_t4_latency_roofline.png",
    ),
    # Beat 3 (0:52-1:24): Closed-Loop MuJoCo Crazyflie 2.x Proof (clip_snowstorm + clip_flythrough + fig2)
    ScriptChunk(
        chunk_id="b3_c1",
        beat=3,
        beat_title="Closed-Loop MuJoCo Suite",
        spoken=(
            "Across seven controllers, four regimes, and ten noisy seeds in MuJoCo, "
            "Aero P-F-N survives one hundred percent of snowstorms and cuts hover error zero point two five meters over P-I-D."
        ),
        caption="Snowstorm Hover (Table-4 noise): 100% survival, 0.643 m RMSE (-0.252 m vs PID, p=0.000).",
        pause_after_s=0.45,
        kpi_badge="Snowstorm: -0.252 m (p = 0.000)",
        visual_kind="sim_clip",
        visual_target="assets/clips/clip_snowstorm_pid_vs_aeropfn.mp4",
        clip_offset_s=0.0,
        clip_slowmo=2.75,
    ),
    ScriptChunk(
        chunk_id="b3_c2",
        beat=3,
        beat_title="Closed-Loop MuJoCo Suite",
        spoken=(
            "In FlyThrough obstacle navigation, Aero P-F-N captures the most snowstorm gates "
            "and stands as the sole one hundred percent survivor under compound faults."
        ),
        caption="FlyThrough (15s): 1.8/5 snowstorm gates (PID 0.0/5) & only 100% compound survivor.",
        pause_after_s=0.45,
        kpi_badge="FlyThrough: 100% Compound Survival",
        visual_kind="sim_clip",
        visual_target="assets/clips/clip_flythrough_aeropfn_track_fpv.mp4",
        clip_offset_s=0.5,
        clip_slowmo=1.0,
    ),
    ScriptChunk(
        chunk_id="b3_c3",
        beat=3,
        beat_title="Closed-Loop MuJoCo Suite",
        spoken=(
            "Look at the Motor Zero rotor fault bar: one hundred percent survival versus zero percent across all six baselines."
        ),
        caption="Rotor M0 -30%: AeroPFN-Online+Safety 100% vs. PID, QDOB, EFRLS, MLP, LGBM & Meta 0%.",
        pause_after_s=0.80,
        kpi_badge="100% vs. 0% Across 6 Baselines",
        visual_kind="figure",
        visual_target="assets/figures/fig2_sim_survival_and_rmse.png",
    ),
    # Beat 4 (1:24-1:54): Safety Supervisor, 16/16 Motor Isolation & 32 Hz FPV Pixels (fig3 + clip_fpv)
    ScriptChunk(
        chunk_id="b4_c1",
        beat=4,
        beat_title="Safety & 32 Hz FPV",
        spoken=(
            "One forward pass returns both the mean and ninety-minus-ten uncertainty bounds. "
            "Our B-inverse supervisor isolates all four rotors sixteen for sixteen in eighty-three milliseconds with zero false alarms."
        ),
        caption="B_inv Isolation: 16/16 (100%) in 83.3 ms, 0/26 clean false alarms, 0% -> 100% ablation.",
        pause_after_s=0.45,
        kpi_badge="16/16 Motor ID · 0/26 False Alarms",
        visual_kind="figure",
        visual_target="assets/figures/fig3_safety_and_fpv_pixels.png",
    ),
    ScriptChunk(
        chunk_id="b4_c2",
        beat=4,
        beat_title="Safety & 32 Hz FPV",
        spoken=(
            "Even better: stacking sixteen-by-eight grayscale frames plus optical flow into a two-hundred-fifty-six column table "
            "stabilizes flight one hundred percent at thirty-two point one Hertz from raw pixels alone."
        ),
        caption="FPV_Raw256_Flow: 100% (96/96 steps, 0.364 m RMSE @ 32.1 Hz) vs. 0% for static pixels.",
        pause_after_s=0.80,
        kpi_badge="Raw FPV Pixels: 100% @ 32.1 Hz",
        visual_kind="sim_clip",
        visual_target="assets/clips/clip_fpv_pixel_flight.mp4",
        clip_offset_s=0.0,
        clip_slowmo=3.20,
    ),
    # Beat 5 (1:54-2:26): Real Physical UAV Hardware Transfer (fig4 + App Tab 3 ALFA)
    ScriptChunk(
        chunk_id="b5_c1",
        beat=5,
        beat_title="Real Physical UAVs",
        spoken=(
            "Moving to real hardware via hosted Tab P-F-N four: on Caltech Neural-Fly, "
            "twenty shots halve unseen wind and gust error with ninety-one percent coverage, and win Intel-to-Custom cross-airframe transfer."
        ),
        caption="Neural-Fly: 70wind 4.70->2.36 N, 70p20sint 5.70->2.57 N (91.1% cov90), Intel->Custom 3.02 N.",
        pause_after_s=0.45,
        kpi_badge="Neural-Fly: ~50% Error Drop (20-shot)",
        visual_kind="figure",
        visual_target="assets/figures/fig4_neural_fly_sim2real.png",
    ),
    ScriptChunk(
        chunk_id="b5_c2",
        beat=5,
        beat_title="Real Physical UAVs",
        spoken=(
            "On C-M-U ALFA fixed-wing flights, Tab P-F-N four reaches ninety-four point four percent recall overall "
            "and eighty-nine point five percent pre-reaction, cutting worst-case delay nearly four-X."
        ),
        caption="CMU ALFA: 94.4% Full / 89.5% No-EMR recall | 3.33s ADD | 13.2s MDD (vs. 30.2-50.4s).",
        pause_after_s=0.80,
        kpi_badge="ALFA: 89.5% No-EMR · 13.2s MDD",
        visual_kind="app_clip",
        visual_target="tab3_alfa",
        clip_offset_s=47.5,
    ),
    # Beat 6 (2:26-2:50): Honest Engineering Tradeoffs (App Tab 2 + App Tab 4)
    ScriptChunk(
        chunk_id="b6_c1",
        beat=6,
        beat_title="Honest Tradeoffs",
        spoken=(
            "Staying honest about limits: continuous E-F-R-L-S beats delayed refits on steady forty-percent payload jumps, "
            "and HoverAviary's tight tilt cap breaks every controller under simultaneous storm and rotor loss."
        ),
        caption="payload_40: EF-RLS 0.737 m vs AeroPFN 0.850 m (p=0.028) · Hover compound: 0% all 7 (10/10 M2 iso).",
        pause_after_s=0.45,
        kpi_badge="Honest Limit: Continuous RLS on Step Mass",
        visual_kind="app_clip",
        visual_target="tab2_lab",
        clip_offset_s=42.0,
    ),
    ScriptChunk(
        chunk_id="b6_c2",
        beat=6,
        beat_title="Honest Tradeoffs",
        spoken=(
            "On twelve-meter-per-second constant wind, linear Ridge extrapolates better, "
            "and thirty-one millisecond G-P-U steps trade compute for zero-gradient adaptability over sub-millisecond P-I-D."
        ),
        caption="Neural-Fly 100wind: Ridge 3.67/3.13 N > TabPFN-4 4.72/6.69 N · T4 31 ms vs. 0.5 ms CPU PID.",
        pause_after_s=0.80,
        kpi_badge="Linear Extrapolation & Latency Tradeoff",
        visual_kind="app_clip",
        visual_target="tab4_ledger",
        clip_offset_s=16.5,
    ),
    # Beat 7 (2:50-3:12): Reproduce in One Command (html_card:outro_card)
    ScriptChunk(
        chunk_id="b7_c1",
        beat=7,
        beat_title="One-Command Repro",
        spoken=(
            "Launch Pine's Flight Deck offline with make dashboard, verify all thirteen tests with zero keys via make verify, "
            "and fetch Neural-Fly cleanly at runtime within our four hundred forty-four thousand audited credits."
        ),
        caption="Zero-Key Replay: make dashboard · make verify (13 passed, 0 warnings) · 444,000 / 500,000 tokens.",
        pause_after_s=0.80,
        kpi_badge="Built with PriorLabs-TabPFN · Door 17",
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
        "total_chunks": len(chunks),
        "total_words": total_words,
        "total_pause_s": round(total_pauses, 2),
        "estimated_duration_125wpm_s": round(total_words / (125.0 / 60.0) + total_pauses, 1),
        "estimated_duration_135wpm_s": round(total_words / (135.0 / 60.0) + total_pauses, 1),
        "beats_meta": BEATS_META,
        "chunks": chunks,
    }


def render_markdown() -> str:
    """Render docs/video_script.md directly from SCRIPT_CHUNKS."""
    m = export_manifest()
    lines = [
        "# Door 17 Walkthrough Video Script — AeroPFN (`Qwen3-TTS Ryan`)",
        "",
        f"- **Target Pacing:** ~130-135 WPM | **Spoken Words:** {m['total_words']} | "
        f"**Explicit Pauses:** {m['total_pause_s']:.2f}s | "
        f"**Estimated Runtime:** {m['estimated_duration_135wpm_s']:.0f}-{m['estimated_duration_125wpm_s']:.0f}s "
        f"(~3:05)",
        f"- **Voice Direction (`instruct`):** `{DOCUMENTARY_INSTRUCT}`",
        "- **Visual Lead:** Opens live on MuJoCo 3D Rotor-Fault recovery, tours all 4 flight recordings + 6 publication figures + live Pine's Flight Deck interactions + honest limitations.",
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
        pause_tag = "[BEAT 0.80s]" if c.pause_after_s >= 0.75 else f"[PAUSE {c.pause_after_s:.2f}s]"
        lines.append(f"### `{c.chunk_id}` — `{c.visual_kind}:{c.visual_target}`")
        lines.append(f"- **Spoken:** {c.spoken} `{pause_tag}`")
        lines.append(f"- **Subtitle:** `{c.caption}`")
        lines.append(f"- **KPI Badge:** `{c.kpi_badge}`")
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
