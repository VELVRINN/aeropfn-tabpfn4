"""Robotics-Lab Documentary 1080p Walkthrough Video Renderer for AeroPFN (Door 17).

Upgrades over slide-deck rendering:
- Full-bleed cinema-framed 1820x682 real MuJoCo 3D flight clips with subtle vignette,
  0.6s rotor-fault pulse highlight, broadcast split callouts, and smooth cutaways
- 2x supersampled (3840x2160 -> Lanczos 1920x1080) zero-jitter Ken Burns drift +
  progressive panel focus spotlights on multi-panel figures (fig1, fig2, fig3, fig4, fig6)
- Framed 1740x820 browser-bezel captures of Pine's Flight Deck (zero HUD/axis overlap)
- Minimalist broadcast overlays: sleek 3px animated bottom hairline with chapter ticks,
  animated 3.8s fade-in/out lower-thirds, and clean 2-line captions in a strict safe band
- Natural Ryan documentary pacing (1.035x, 15 ms cosine boundary micro-fades), evolving
  warm low-pass Cmaj9->Am9->Fmaj9->G6sus4 underscore with smooth RMS envelope ducking,
  subtle beat whooshes + single Motor-0 telemetry chime, clean 1.35s resolution tail,
  EBU R128 -14 LUFS mastering, and frame-locked av_sync_delta_s < 0.03s.

Usage:
  /usr/local/bin/python3 src/render_walkthrough_video.py --voice ryan
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.video_script import (  # noqa: E402
    BEATS_META,
    INTRO_SILENCE_S,
    OUTRO_TAIL_S,
    SCRIPT_CHUNKS,
    ScriptChunk,
)

EXPORT_DIR = ROOT / "exports"
TMP_DIR = EXPORT_DIR / "render_tmp"
APP_VIDEO_DIR = TMP_DIR / "app_videos"
SLIDE_PNG_DIR = TMP_DIR / "slides_doc"
OVERLAY_PNG_DIR = TMP_DIR / "overlays_doc"
BEAT_CLIP_DIR = TMP_DIR / "beats_doc"
QA_FRAME_DIR = TMP_DIR / "qa_frames_doc"

VENV_PYTHON = ROOT / ".venv" / "bin" / "python3"
W, H = 1920, 1080
FPS = 30
XFADE_S = 0.50
RYAN_TEMPO = 1.035  # Natural documentary cadence keeping full runtime strictly <= 3:20


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, check=check, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        msg = exc.stderr[-1800:] if exc.stderr else str(exc)
        raise RuntimeError(f"Command failed ({exc.returncode}): {' '.join(cmd[:6])}...\n{msg}") from exc


def _ffprobe_duration(path: Path) -> float:
    res = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    )
    return float(res.stdout.strip())


def _inject_cursor_js(page: Any) -> None:
    page.evaluate(
        """() => {
            if (document.getElementById('studio-cursor')) return;
            const c = document.createElement('div');
            c.id = 'studio-cursor';
            c.style.cssText = [
                'position:fixed', 'left:960px', 'top:540px',
                'width:20px', 'height:20px', 'border-radius:50%',
                'background:rgba(16,185,129,0.88)',
                'border:2.5px solid #ffffff',
                'box-shadow:0 0 14px rgba(16,185,129,0.8)',
                'transform:translate(-50%,-50%)',
                'pointer-events:none', 'z-index:999999',
                'transition:transform 0.12s ease-out'
            ].join(';');
            document.body.appendChild(c);
            document.addEventListener('mousemove', e => {
                c.style.left = e.clientX + 'px';
                c.style.top = e.clientY + 'px';
            });
            document.addEventListener('mousedown', () => { c.style.transform = 'translate(-50%,-50%) scale(0.75)'; });
            document.addEventListener('mouseup', () => { c.style.transform = 'translate(-50%,-50%) scale(1.0)'; });
        }"""
    )
    page.add_style_tag(content="[data-testid='stHeader']{visibility:hidden !important;height:0.6rem !important;}")


def _glide_and_click(page: Any, locator: Any, prev_xy: tuple[float, float], pause_s: float = 1.8) -> tuple[float, float]:
    box = locator.bounding_box()
    if not box:
        locator.click()
        time.sleep(pause_s)
        return prev_xy
    tx, ty = box["x"] + box["width"] / 2.0, box["y"] + box["height"] / 2.0
    x1, y1 = prev_xy
    steps = 16
    for i in range(1, steps + 1):
        t = i / steps
        t_ease = 3 * t * t - 2 * t * t * t
        page.mouse.move(x1 + (tx - x1) * t_ease, y1 + (ty - y1) * t_ease)
        time.sleep(0.020)
    locator.click()
    time.sleep(pause_s)
    return (tx, ty)


def _select_streamlit_option(
    page: Any,
    selectbox_locator: Any,
    option_substr: str,
    prev_xy: tuple[float, float],
    pause_s: float = 2.2,
) -> tuple[float, float]:
    xy = _glide_and_click(page, selectbox_locator, prev_xy, pause_s=0.45)
    opt = page.locator("[role='option']", has_text=option_substr).first
    opt.wait_for(state="visible", timeout=8_000)
    return _glide_and_click(page, opt, xy, pause_s=pause_s)


def _step_slider(page: Any, slider_box: Any, prev_xy: tuple[float, float], key: str, count: int, pause_s: float = 2.0) -> tuple[float, float]:
    thumb = slider_box.locator("[data-testid='stSliderThumbValue']").first
    inp = slider_box.locator("input[type='range']").first
    box = thumb.bounding_box() or slider_box.bounding_box() or {"x": 600.0, "y": 320.0, "width": 20.0, "height": 20.0}
    tx, ty = box["x"] + box["width"] / 2.0, box["y"] + box["height"] / 2.0
    for i in range(1, 14):
        t = i / 13.0
        t_ease = 3 * t * t - 2 * t * t * t
        page.mouse.move(prev_xy[0] + (tx - prev_xy[0]) * t_ease, prev_xy[1] + (ty - prev_xy[1]) * t_ease)
        time.sleep(0.018)
    inp.focus()
    for _ in range(count):
        page.keyboard.press(key)
        time.sleep(0.14)
    new_box = thumb.bounding_box() or box
    nx, ny = new_box["x"] + new_box["width"] / 2.0, new_box["y"] + new_box["height"] / 2.0
    page.mouse.move(nx, ny)
    time.sleep(pause_s)
    return (nx, ny)


def _trim_reencode_app_video(raw_webm: Path, out_mp4: Path, skip_s: float) -> Path:
    _run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{skip_s:.2f}",
            "-i",
            str(raw_webm),
            "-vf",
            f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=#090D16,fps={FPS}",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]
    )
    return out_mp4


def record_interactive_app_clips(force_tab2: bool = False) -> dict[str, Path]:
    """Ensure clean 1080p Playwright recordings exist for Tab 2 (clean payload_40+slider), Tab 3, and Tab 4."""
    APP_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    targets = {
        "tab3_alfa": APP_VIDEO_DIR / "tab3_alfa.mp4",
        "tab2_lab": APP_VIDEO_DIR / "tab2_lab_clean.mp4",
        "tab4_ledger": APP_VIDEO_DIR / "tab4_ledger.mp4",
    }

    need_tab3 = not (targets["tab3_alfa"].exists() and _ffprobe_duration(targets["tab3_alfa"]) > 55.0)
    need_tab2 = force_tab2 or not (targets["tab2_lab"].exists() and _ffprobe_duration(targets["tab2_lab"]) > 12.0)
    need_tab4 = not (targets["tab4_ledger"].exists() and _ffprobe_duration(targets["tab4_ledger"]) > 25.0)
    if not (need_tab2 or need_tab3 or need_tab4):
        return targets

    py_exec = str(VENV_PYTHON if VENV_PYTHON.exists() else sys.executable)
    port = _free_port()
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.Popen(
        [
            py_exec,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "app/aeropfn_app.py"),
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        ready = False
        for _ in range(45):
            try:
                with urllib.request.urlopen(f"{url}/_stcore/health", timeout=1.5) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError("Streamlit health check timed out.")

        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            try:
                browser = pw.chromium.launch(channel="chrome", headless=True)
            except Exception:
                browser = pw.chromium.launch(headless=True)

            # Warm up Streamlit cache once without recording so subsequent tab interactions are crisp
            warm_ctx = browser.new_context(viewport={"width": W, "height": H})
            warm_page = warm_ctx.new_page()
            warm_page.goto(url, wait_until="domcontentloaded", timeout=30_000)
            warm_page.wait_for_selector("[role='tab']", timeout=25_000)
            time.sleep(2.5)
            warm_ctx.close()

            if need_tab2:
                raw_dir2 = APP_VIDEO_DIR / "raw_tab2_clean"
                raw_dir2.mkdir(parents=True, exist_ok=True)
                ctx2 = browser.new_context(
                    viewport={"width": W, "height": H},
                    record_video_dir=str(raw_dir2),
                    record_video_size={"width": W, "height": H},
                )
                page2 = ctx2.new_page()
                t_start = time.perf_counter()
                page2.goto(url, wait_until="domcontentloaded", timeout=30_000)
                page2.wait_for_selector("[role='tab']", timeout=25_000)
                time.sleep(1.5)
                _inject_cursor_js(page2)
                tabs2 = page2.locator("[role='tab']")
                xy2 = _glide_and_click(page2, tabs2.nth(1), (960.0, 420.0), pause_s=1.0)
                sb2 = page2.locator("[data-testid='stSelectbox']:visible").first
                sb2.wait_for(state="visible", timeout=15_000)
                t_tab2_ready = time.perf_counter() - t_start
                # Select payload_40 cleanly while full table + bootstrap CI stay in frame
                xy2 = _select_streamlit_option(page2, sb2, "Hover: payload_40", xy2, pause_s=4.5)
                # Gentle partial scroll (240px) so bootstrap CI + interactive Hz slider + roofline are visible
                page2.mouse.wheel(0, 260)
                time.sleep(1.2)
                sl2 = page2.locator("[data-testid='stSlider']:visible").first
                xy2 = _step_slider(page2, sl2, xy2, "ArrowRight", 6, pause_s=2.8)
                xy2 = _step_slider(page2, sl2, xy2, "ArrowLeft", 6, pause_s=3.5)
                rec2 = Path(page2.video.path())
                ctx2.close()
                _trim_reencode_app_video(rec2, targets["tab2_lab"], max(0.0, t_tab2_ready - 0.3))
                print(f"  [APP CLIP] tab2_lab_clean -> {_ffprobe_duration(targets['tab2_lab']):.2f}s", flush=True)

            if need_tab3:
                raw_dir3 = APP_VIDEO_DIR / "raw_tab3_clean"
                raw_dir3.mkdir(parents=True, exist_ok=True)
                ctx3 = browser.new_context(
                    viewport={"width": W, "height": H},
                    record_video_dir=str(raw_dir3),
                    record_video_size={"width": W, "height": H},
                )
                page3 = ctx3.new_page()
                t_start = time.perf_counter()
                page3.goto(url, wait_until="domcontentloaded", timeout=30_000)
                page3.wait_for_selector("[role='tab']", timeout=25_000)
                time.sleep(1.5)
                _inject_cursor_js(page3)
                tabs3 = page3.locator("[role='tab']")
                xy3 = _glide_and_click(page3, tabs3.nth(2), (960.0, 420.0), pause_s=1.0)
                alfa_radio = page3.locator("label:visible", has_text="Track 2: CMU AirLab ALFA").first
                alfa_radio.wait_for(state="visible", timeout=15_000)
                xy3 = _glide_and_click(page3, alfa_radio, xy3, pause_s=2.4)
                sb_alfa = page3.locator("[data-testid='stSelectbox']:visible").nth(1)
                xy3 = _select_streamlit_option(page3, sb_alfa, "No-Emergency-Reaction", xy3, pause_s=3.5)
                page3.mouse.wheel(0, 220)
                time.sleep(4.0)
                rec3 = Path(page3.video.path())
                ctx3.close()
                _trim_reencode_app_video(rec3, targets["tab3_alfa"], 2.0)

            if need_tab4:
                raw_dir4 = APP_VIDEO_DIR / "raw_tab4_clean"
                raw_dir4.mkdir(parents=True, exist_ok=True)
                ctx4 = browser.new_context(
                    viewport={"width": W, "height": H},
                    record_video_dir=str(raw_dir4),
                    record_video_size={"width": W, "height": H},
                )
                page4 = ctx4.new_page()
                page4.goto(url, wait_until="domcontentloaded", timeout=30_000)
                page4.wait_for_selector("[role='tab']", timeout=25_000)
                time.sleep(1.5)
                _inject_cursor_js(page4)
                tabs4 = page4.locator("[role='tab']")
                _glide_and_click(page4, tabs4.nth(3), (960.0, 420.0), pause_s=1.2)
                page4.locator("text=Honest Limitations").first.wait_for(state="visible", timeout=15_000)
                time.sleep(3.5)
                page4.mouse.wheel(0, 560)
                time.sleep(4.5)
                rec4 = Path(page4.video.path())
                ctx4.close()
                _trim_reencode_app_video(rec4, targets["tab4_ledger"], 2.0)

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    return targets


def _matte_html_shell(body_html: str, width: int = W, height: int = H) -> str:
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: {width}px; height: {height}px; overflow: hidden;
    background: radial-gradient(circle at 50% 30%, #101727 0%, #090D16 74%, #060911 100%);
    color: #F8FAFC;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Segoe UI", sans-serif;
    position: relative;
  }}
</style>
</head>
<body>
  {body_html}
</body>
</html>"""


def _render_figure_spotlight_2x(page2x: Any, fig_path: Path, dim_rects: list[tuple[float, float, float, float]], hi_rect: tuple[float, float, float, float] | None, out_png: Path) -> Path:
    """Render a 3840x2160 (2x supersampled) dark-framed figure with restrained progressive focus dimming."""
    b64_uri = "data:image/png;base64," + base64.b64encode(fig_path.read_bytes()).decode("ascii")
    # Figure sits inside an inner stage: 3480x1600 centered horizontally, y=140..1740 (leaving bottom 420px=210px@1x clear for captions/lower-thirds!)
    stage_x, stage_y, stage_w, stage_h = 180, 130, 3480, 1620
    dim_divs = []
    for rx, ry, rw, rh in dim_rects:
        dim_divs.append(
            f'<div style="position:absolute;left:{rx*100:.2f}%;top:{ry*100:.2f}%;width:{rw*100:.2f}%;height:{rh*100:.2f}%;'
            'background:rgba(6,9,17,0.56);border-radius:16px;"></div>'
        )
    hi_div = ""
    if hi_rect is not None:
        hx, hy, hw, hh = hi_rect
        hi_div = (
            f'<div style="position:absolute;left:{hx*100:.2f}%;top:{hy*100:.2f}%;width:{hw*100:.2f}%;height:{hh*100:.2f}%;'
            'border:4px solid rgba(16,185,129,0.72);border-radius:18px;box-shadow:0 0 36px rgba(16,185,129,0.22);pointer-events:none;"></div>'
        )
    html_str = _matte_html_shell(
        f"""
        <div style="position:absolute;left:{stage_x}px;top:{stage_y}px;width:{stage_w}px;height:{stage_h}px;
                    background:#0B1220;border-radius:28px;border:2px solid rgba(148,163,184,0.22);
                    box-shadow:0 40px 100px rgba(0,0,0,0.65);overflow:hidden;
                    display:flex;align-items:center;justify-content:center;padding:24px;">
          <div style="position:relative;width:100%;height:100%;display:flex;align-items:center;justify-content:center;">
            <img src="{b64_uri}" style="max-width:100%;max-height:100%;object-fit:contain;display:block;"/>
            {''.join(dim_divs)}
            {hi_div}
          </div>
        </div>
        """,
        width=W * 2,
        height=H * 2,
    )
    page2x.set_content(html_str, wait_until="load")
    page2x.evaluate("() => Promise.all(Array.from(document.images).map(i => i.decode().catch(() => {})))")
    page2x.screenshot(path=str(out_png))
    return out_png


def render_editorial_assets(chunks: list[ScriptChunk]) -> dict[str, Any]:
    """Render matte cinema backdrops, 2x supersampled figure spotlights, browser bezel, captions, lower-thirds & fault pulse."""
    SLIDE_PNG_DIR.mkdir(parents=True, exist_ok=True)
    OVERLAY_PNG_DIR.mkdir(parents=True, exist_ok=True)

    slides: dict[str, Path] = {}
    spotlights: dict[str, tuple[Path, Path]] = {}
    caption_overlays: dict[str, Path] = {}
    lower_thirds: dict[str, Path] = {}
    split_bars: dict[str, Path] = {}

    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(channel="chrome", headless=True)
        except Exception:
            browser = pw.chromium.launch(headless=True)

        page1x = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
        page2x = browser.new_page(viewport={"width": W * 2, "height": H * 2}, device_scale_factor=1)
        page_ov = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)

        # 1) Matte cinema backdrop for full-bleed 1820x682 MuJoCo clips (x=50, y=132 -> y=814)
        sim_bg = _matte_html_shell(
            """
            <div style="position:absolute;left:48px;top:130px;width:1824px;height:686px;border-radius:10px;
                        background:#060911;border:1.5px solid rgba(148,163,184,0.28);
                        box-shadow:0 28px 80px rgba(0,0,0,0.72);"></div>
            """
        )
        page1x.set_content(sim_bg)
        p_sim_bg = SLIDE_PNG_DIR / "sim_cinema_bg.png"
        page1x.screenshot(path=str(p_sim_bg))
        slides["sim_cinema_bg"] = p_sim_bg

        # 2) Sleek rounded browser window backdrop for framed 1740x820 Streamlit captures (x=90, y=48 -> y=868)
        app_bg = _matte_html_shell(
            """
            <div style="position:absolute;left:88px;top:24px;width:1744px;height:848px;border-radius:16px;
                        background:#0E1525;border:1.5px solid rgba(148,163,184,0.26);
                        box-shadow:0 32px 84px rgba(0,0,0,0.72);overflow:hidden;">
              <div style="height:26px;background:#131C30;border-bottom:1px solid rgba(148,163,184,0.16);
                          display:flex;align-items:center;padding:0 14px;gap:7px;">
                <span style="width:9px;height:9px;border-radius:50%;background:#475569;"></span>
                <span style="width:9px;height:9px;border-radius:50%;background:#475569;"></span>
                <span style="width:9px;height:9px;border-radius:50%;background:#475569;"></span>
                <span style="margin-left:10px;font-size:12px;color:#94A3B8;font-weight:600;letter-spacing:0.3px;">
                  localhost:8501 — Pine's Flight Deck (Zero-Key Replay)
                </span>
              </div>
            </div>
            """
        )
        page1x.set_content(app_bg)
        p_app_bg = SLIDE_PNG_DIR / "app_window_bg.png"
        page1x.screenshot(path=str(p_app_bg))
        slides["app_window_bg"] = p_app_bg

        # 3) Clean minimalist Outro Card (with reserved open top-right frame x=1424, y=72, 400x150 for live PiP drone loop!)
        outro_html = _matte_html_shell(
            """
            <div style="position:relative;z-index:2;padding:86px 104px;">
              <div style="max-width:1240px;">
                <div style="font-size:17px;font-weight:700;color:#10B981;letter-spacing:2.0px;text-transform:uppercase;">
                  ZERO-KEY REPLAY &nbsp;&middot;&nbsp; 100% REPRODUCIBLE
                </div>
                <h2 style="margin-top:14px;font-size:58px;font-weight:800;letter-spacing:-1.2px;line-height:1.1;color:#F8FAFC;">
                  Verify Every Benchmark &amp; Fly<br/>Pine's Flight Deck Offline
                </h2>
              </div>
              <div style="position:absolute;right:96px;top:72px;width:404px;height:154px;border-radius:12px;
                          background:#060911;border:1.5px solid rgba(16,185,129,0.52);
                          box-shadow:0 18px 46px rgba(0,0,0,0.65);"></div>
              <div style="margin-top:52px;background:#070B13;border:1.5px solid #243452;border-radius:18px;
                          padding:34px 40px;font-family:'SF Mono',Menlo,monospace;font-size:25px;line-height:1.82;color:#E2E8F0;
                          box-shadow:0 24px 60px rgba(0,0,0,0.55);">
                <div><span style="color:#38BDF8;">$</span> OMP_NUM_THREADS=1 make verify &nbsp;&nbsp;&nbsp;&nbsp;<span style="color:#64748B;"># 13 tests + AppTest, 0 warnings</span></div>
                <div><span style="color:#38BDF8;">$</span> OMP_NUM_THREADS=1 make dashboard &nbsp;<span style="color:#64748B;"># Pine's Flight Deck + 4 MuJoCo clips</span></div>
                <div><span style="color:#38BDF8;">$</span> .venv/bin/python -m src.fetch_real_uav_data <span style="color:#64748B;"># Neural-Fly &amp; ALFA runtime fetch</span></div>
              </div>
              <div style="margin-top:42px;display:flex;gap:28px;font-size:20px;color:#94A3B8;font-weight:500;">
                <span>444,000 / 500,000 TabPFN-4 credits</span>
                <span>&middot;</span>
                <span>0 Neural-Fly CSVs tracked</span>
                <span>&middot;</span>
                <span>Built with PriorLabs-TabPFN</span>
                <span>&middot;</span>
                <span>Author: Nishant bhati</span>
              </div>
            </div>
            """
        )
        page1x.set_content(outro_html)
        p_outro = SLIDE_PNG_DIR / "outro_card.png"
        page1x.screenshot(path=str(p_outro))
        slides["outro_card"] = p_outro

        # 4) 0.6s Rotor-Fault Pulse Highlight Overlay (transparent RGBA over 1820x682 frame x=50..1870, y=132..814)
        pulse_html = f"""<!DOCTYPE html>
<html><body style="margin:0;width:{W}px;height:{H}px;background:transparent;position:relative;font-family:-apple-system,BlinkMacSystemFont,'Inter',sans-serif;">
  <div style="position:absolute;left:50px;top:132px;width:910px;height:682px;
              border:4px solid rgba(244,63,94,0.92);box-shadow:inset 0 0 60px rgba(244,63,94,0.32),0 0 28px rgba(244,63,94,0.45);
              border-radius:8px 0 0 8px;"></div>
  <div style="position:absolute;left:960px;top:132px;width:910px;height:682px;
              border:4px solid rgba(16,185,129,0.92);box-shadow:inset 0 0 50px rgba(16,185,129,0.22),0 0 28px rgba(16,185,129,0.38);
              border-radius:0 8px 8px 0;"></div>
  <div style="position:absolute;left:50%;top:154px;transform:translateX(-50%);
              padding:10px 24px;border-radius:999px;background:rgba(244,63,94,0.94);color:#FFFFFF;
              font-size:19px;font-weight:800;letter-spacing:1.1px;box-shadow:0 8px 28px rgba(244,63,94,0.55);">
    &#9889; MOTOR 0 FAULT INJECTED (-30% THRUST @ t = 3.0 s)
  </div>
</body></html>"""
        page_ov.set_content(pulse_html)
        p_pulse = OVERLAY_PNG_DIR / "fault_pulse.png"
        page_ov.screenshot(path=str(p_pulse), omit_background=True)
        slides["fault_pulse"] = p_pulse

        # 5) 2x Supersampled Figures + Progressive Focus Spotlights
        for c in chunks:
            if c.visual_kind != "figure":
                continue
            fig_path = ROOT / c.visual_target
            stem = fig_path.stem
            if c.spotlight_mode == "tier_split":
                p_a = _render_figure_spotlight_2x(page2x, fig_path, [(0.01, 0.56, 0.98, 0.42)], (0.015, 0.13, 0.97, 0.45), SLIDE_PNG_DIR / f"{stem}_spot_a.png")
                p_b = _render_figure_spotlight_2x(page2x, fig_path, [(0.01, 0.12, 0.98, 0.45)], (0.015, 0.57, 0.97, 0.40), SLIDE_PNG_DIR / f"{stem}_spot_b.png")
                spotlights[c.chunk_id] = (p_a, p_b)
            elif c.spotlight_mode == "lr_split":
                p_a = _render_figure_spotlight_2x(page2x, fig_path, [(0.51, 0.12, 0.48, 0.86)], (0.015, 0.13, 0.49, 0.84), SLIDE_PNG_DIR / f"{stem}_spot_a.png")
                p_b = _render_figure_spotlight_2x(page2x, fig_path, [(0.01, 0.12, 0.49, 0.86)], (0.505, 0.13, 0.48, 0.84), SLIDE_PNG_DIR / f"{stem}_spot_b.png")
                spotlights[c.chunk_id] = (p_a, p_b)
            elif c.spotlight_mode == "three_panel":
                p_a = _render_figure_spotlight_2x(page2x, fig_path, [(0.34, 0.13, 0.65, 0.85)], (0.015, 0.13, 0.33, 0.84), SLIDE_PNG_DIR / f"{stem}_spot_a.png")
                p_b = _render_figure_spotlight_2x(page2x, fig_path, [(0.01, 0.13, 0.33, 0.85)], (0.34, 0.13, 0.645, 0.84), SLIDE_PNG_DIR / f"{stem}_spot_b.png")
                spotlights[c.chunk_id] = (p_a, p_b)
            elif c.spotlight_mode == "left_focus":
                p_a = _render_figure_spotlight_2x(page2x, fig_path, [], None, SLIDE_PNG_DIR / f"{stem}_spot_a.png")
                p_b = _render_figure_spotlight_2x(page2x, fig_path, [(0.56, 0.12, 0.43, 0.86)], (0.04, 0.13, 0.51, 0.84), SLIDE_PNG_DIR / f"{stem}_spot_b.png")
                spotlights[c.chunk_id] = (p_a, p_b)
            else:
                p_a = _render_figure_spotlight_2x(page2x, fig_path, [], None, SLIDE_PNG_DIR / f"{stem}_full.png")
                slides[c.visual_target] = p_a

        # 6) Restrained Broadcast Captions, Optional Split Callouts, & Fade-In/Out Lower-Thirds
        for c in chunks:
            # Clean broadcast caption strictly inside bottom safe zone (y=960..1046, above 3px hairline at y=1077)
            split_html = ""
            if c.split_callouts:
                l_txt, r_txt = c.split_callouts
                split_html = f"""
                <div style="position:absolute;top:830px;left:50px;right:50px;display:flex;justify-content:space-between;align-items:center;">
                  <div style="padding:7px 18px;border-radius:8px;background:rgba(244,63,94,0.16);
                              border-left:3.5px solid #F43F5E;color:#FFE4E6;font-size:17px;font-weight:700;letter-spacing:0.6px;">
                    {html.escape(l_txt)}
                  </div>
                  <div style="padding:7px 18px;border-radius:8px;background:rgba(16,185,129,0.16);
                              border-right:3.5px solid #10B981;color:#D1FAE5;font-size:17px;font-weight:700;letter-spacing:0.6px;">
                    {html.escape(r_txt)}
                  </div>
                </div>
                """
            cap_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/></head>
<body style="margin:0;width:{W}px;height:{H}px;background:transparent;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Text','Inter',sans-serif;position:relative;">
  {split_html}
  <div style="position:absolute;bottom:26px;left:0;right:0;display:flex;justify-content:center;">
    <div style="max-width:1440px;padding:10px 26px;border-radius:10px;
                background:rgba(6,9,17,0.84);border:1px solid rgba(148,163,184,0.22);
                color:#F1F5F9;font-size:23px;font-weight:500;line-height:1.34;text-align:center;
                box-shadow:0 8px 24px rgba(0,0,0,0.45);">
      {html.escape(c.caption)}
    </div>
  </div>
</body></html>"""
            page_ov.set_content(cap_html)
            cap_p = OVERLAY_PNG_DIR / f"cap_{c.chunk_id}.png"
            page_ov.screenshot(path=str(cap_p), omit_background=True)
            caption_overlays[c.chunk_id] = cap_p

            # Animated lower-third (clean editorial bar placed above caption at y=882 or top-left y=40 for sim/app frames so zero overlap!)
            if c.lower_third_title:
                # Place sleek editorial section slug at top-left (y=42) on sim/app/fig frames where y=0..120 is clean matte dark!
                lt_top = 42 if c.visual_kind in ("sim_clip", "figure") else 880
                lt_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/></head>
<body style="margin:0;width:{W}px;height:{H}px;background:transparent;font-family:-apple-system,BlinkMacSystemFont,'SF Pro Display','Inter',sans-serif;position:relative;">
  <div style="position:absolute;left:50px;top:{lt_top}px;display:inline-flex;align-items:center;gap:14px;
              padding:10px 22px 10px 16px;border-radius:10px;
              background:rgba(9,13,22,0.88);border:1px solid rgba(148,163,184,0.24);
              border-left:4px solid #10B981;box-shadow:0 10px 30px rgba(0,0,0,0.5);">
    <div>
      <div style="font-size:15px;font-weight:800;letter-spacing:1.4px;color:#34D399;text-transform:uppercase;">
        {html.escape(c.lower_third_title)}
      </div>
      <div style="margin-top:2px;font-size:16.5px;font-weight:500;color:#CBD5E1;">
        {html.escape(c.lower_third_sub or '')}
      </div>
    </div>
  </div>
</body></html>"""
                page_ov.set_content(lt_html)
                lt_p = OVERLAY_PNG_DIR / f"lt_{c.chunk_id}.png"
                page_ov.screenshot(path=str(lt_p), omit_background=True)
                lower_thirds[c.chunk_id] = lt_p

        browser.close()

    return {
        "slides": slides,
        "spotlights": spotlights,
        "captions": caption_overlays,
        "lower_thirds": lower_thirds,
        "split_bars": split_bars,
    }


def _resample_with_microfades(src_wav: Path, dst_wav: Path, sr_out: int = 48000, tempo: float = RYAN_TEMPO) -> np.ndarray:
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src_wav),
            "-af",
            f"atempo={tempo:.4f}",
            "-ar",
            str(sr_out),
            "-ac",
            "2",
            "-c:a",
            "pcm_f32le",
            str(dst_wav),
        ]
    )
    arr, sr_check = sf.read(str(dst_wav), dtype="float32", always_2d=True)
    if sr_check != sr_out:
        raise RuntimeError(f"Expected {sr_out} Hz for {dst_wav}, got {sr_check}")
    # Apply 15 ms cosine fade-in / fade-out at speech boundaries to prevent digital clicks
    fade_n = min(int(0.015 * sr_out), len(arr) // 4)
    if fade_n > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))[:, None]
        arr[:fade_n] *= ramp
        arr[-fade_n:] *= ramp[::-1]
    return arr


def _synthesize_evolving_underscore_and_foley(
    voice_stereo: np.ndarray,
    sr: int,
    beat_cut_times_s: list[float],
    chime_time_s: float | None,
) -> np.ndarray:
    """Synthesize warm evolving Cmaj9->Am9->Fmaj9->G6sus4 pad + smooth RMS ducking + subtle foley."""
    n_samples = len(voice_stereo)
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    dur_s = n_samples / float(sr)

    # 4-chord warm ambient progression (8s per chord, 32s smooth loop with cosine crossfade)
    chords_hz = [
        [130.81, 196.00, 246.94, 293.66, 329.63],  # Cmaj9
        [110.00, 164.81, 220.00, 246.94, 329.63],  # Am9
        [87.31, 174.61, 220.00, 261.63, 329.63],   # Fmaj9
        [98.00, 196.00, 246.94, 293.66, 329.63],   # G6sus4
    ]
    chord_dur = 8.0
    pad_l = np.zeros(n_samples, dtype=np.float64)
    pad_r = np.zeros(n_samples, dtype=np.float64)
    lfo = 0.85 + 0.15 * np.sin(2.0 * np.pi * 0.11 * t)

    for c_idx, freqs in enumerate(chords_hz):
        # Compute smooth raised-cosine weight for every 32s occurrence of this chord
        phase = ((t - c_idx * chord_dur) % (4.0 * chord_dur))
        w = np.zeros(n_samples, dtype=np.float64)
        # Active window [0, 8s] with 1.5s fade-in and 1.5s fade-out overlap
        in_m = (phase >= 0.0) & (phase < 1.5)
        hold_m = (phase >= 1.5) & (phase < 6.5)
        out_m = (phase >= 6.5) & (phase < 8.5)
        w[in_m] = 0.5 * (1.0 - np.cos(np.pi * phase[in_m] / 1.5))
        w[hold_m] = 1.0
        w[out_m] = 0.5 * (1.0 + np.cos(np.pi * (phase[out_m] - 6.5) / 2.0))
        # Also catch wraparound pre-fade for chord 0 at t=0
        if c_idx == 0:
            w[: int(1.5 * sr)] = np.maximum(w[: int(1.5 * sr)], np.linspace(0.0, 1.0, int(1.5 * sr)))

        sig_l = np.zeros(n_samples, dtype=np.float64)
        sig_r = np.zeros(n_samples, dtype=np.float64)
        amps = [0.30, 0.24, 0.18, 0.15, 0.12]
        for f_hz, amp in zip(freqs, amps):
            sig_l += amp * np.sin(2.0 * np.pi * (f_hz * 0.9994) * t) + 0.18 * amp * np.sin(4.0 * np.pi * f_hz * t)
            sig_r += amp * np.sin(2.0 * np.pi * (f_hz * 1.0006) * t + 0.35) + 0.18 * amp * np.sin(4.0 * np.pi * f_hz * t + 0.2)
        pad_l += w * lfo * sig_l
        pad_r += w * lfo * sig_r

    # Warm low-pass filter at 420 Hz
    sos_lp = butter(4, 420.0, btype="low", fs=sr, output="sos")
    pad_l = sosfilt(sos_lp, pad_l)
    pad_r = sosfilt(sos_lp, pad_r)
    pad = np.stack([pad_l, pad_r], axis=1)
    pad /= max(float(np.sqrt(np.mean(pad ** 2))), 1e-6)

    # Fade in (1.6s) and smooth resolution fade-out over the final 1.2s
    in_n = min(int(1.6 * sr), n_samples // 4)
    out_n = min(int(1.2 * sr), n_samples // 4)
    pad[:in_n] *= np.linspace(0.0, 1.0, in_n)[:, None]
    pad[-out_n:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, out_n))))[:, None]

    # Smooth sidechain-style RMS envelope ducking driven by Ryan's voice
    v_mono = np.abs(voice_stereo.mean(axis=1)).astype(np.float64)
    # 50 Hz envelope low-pass smoothing (fast attack / warm 350ms release via 2-pass smooth)
    sos_env = butter(2, 2.5, btype="low", fs=sr, output="sos")
    env = np.clip(sosfilt(sos_env, v_mono) * 28.0, 0.0, 1.0)
    # -25 dB nominal (0.056) ducking down to -31 dB (0.028) under speech, swelling warmly in pauses/outro
    voice_rms = max(float(np.sqrt(np.mean(voice_stereo ** 2))), 1e-5)
    pad_gain = voice_rms * (0.095 - 0.052 * env)
    mix = voice_stereo.astype(np.float64) + pad * pad_gain[:, None]

    # Subtle beat-transition air/whoosh foley (-24 dB relative to speech)
    rng = np.random.default_rng(17)
    sos_bp = butter(3, [180.0, 880.0], btype="bandpass", fs=sr, output="sos")
    for bt_s in beat_cut_times_s:
        w_dur = 0.38
        wn = int(w_dur * sr)
        st = int((bt_s - w_dur * 0.5) * sr)
        if 0 <= st and st + wn <= n_samples:
            noise = sosfilt(sos_bp, rng.normal(0.0, 1.0, size=wn))
            noise /= max(float(np.sqrt(np.mean(noise ** 2))), 1e-6)
            wt = np.linspace(-2.2, 2.2, wn)
            win = np.exp(-0.5 * wt ** 2)
            whoosh = (noise * win * voice_rms * 0.065)[:, None]
            mix[st : st + wn] += whoosh

    # Single crisp soft telemetry chime (-20 dB) right as Motor-0 fails & AeroPFN isolates it
    if chime_time_s is not None:
        cn = int(0.32 * sr)
        st = int(chime_time_s * sr)
        if 0 <= st and st + cn <= n_samples:
            ct = np.arange(cn, dtype=np.float64) / float(sr)
            tone1 = np.sin(2.0 * np.pi * 880.0 * ct) * np.exp(-ct / 0.08) * (ct < 0.14)
            t2 = np.maximum(0.0, ct - 0.09)
            tone2 = np.sin(2.0 * np.pi * 1318.51 * t2) * np.exp(-t2 / 0.11) * (ct >= 0.09)
            chime = (tone1 + 0.85 * tone2)
            # 5 ms gentle attack
            atk = int(0.005 * sr)
            chime[:atk] *= np.linspace(0.0, 1.0, atk)
            chime /= max(float(np.max(np.abs(chime))), 1e-6)
            mix[st : st + cn] += (chime * voice_rms * 0.11)[:, None]

    # Prevent clipping before loudnorm
    peak = float(np.max(np.abs(mix)))
    if peak > 0.92:
        mix *= 0.92 / peak
    return mix.astype(np.float32)


def build_voice_and_timeline(voice_name: str) -> tuple[Path, list[dict[str, Any]], float]:
    """Assemble sample-exact 48 kHz stereo float32 speech track + rich underscore/foley."""
    voice_dir = EXPORT_DIR / f"audio_{voice_name.lower()}"
    if not voice_dir.exists():
        raise FileNotFoundError(f"Missing voice folder: {voice_dir}")

    sr_out = 48000
    samples_per_frame = sr_out // FPS  # 1600 samples/frame
    audio_tmp = TMP_DIR / "audio_48k_doc"
    audio_tmp.mkdir(parents=True, exist_ok=True)

    intro_frames = max(1, int(round(INTRO_SILENCE_S * FPS)))
    intro_s = intro_frames / float(FPS)
    voice_arrays: list[np.ndarray] = [np.zeros((intro_frames * samples_per_frame, 2), dtype=np.float32)]

    t_cursor = intro_s
    timeline: list[dict[str, Any]] = []
    for c in SCRIPT_CHUNKS:
        raw_wav = voice_dir / f"{c.chunk_id}.wav"
        norm_wav = audio_tmp / f"{c.chunk_id}.wav"
        arr = _resample_with_microfades(raw_wav, norm_wav, sr_out=sr_out, tempo=RYAN_TEMPO)
        dur_s = len(arr) / float(sr_out)
        slot_frames = max(2, int(round((dur_s + c.pause_after_s) * FPS)))
        while slot_frames * samples_per_frame < len(arr):
            slot_frames += 1
        slot_dur_s = slot_frames / float(FPS)
        pad_samples = slot_frames * samples_per_frame - len(arr)

        voice_arrays.append(arr)
        if pad_samples > 0:
            voice_arrays.append(np.zeros((pad_samples, 2), dtype=np.float32))

        timeline.append(
            {
                "chunk": c,
                "speech_start_s": t_cursor,
                "speech_dur_s": dur_s,
                "pause_after_s": pad_samples / float(sr_out),
                "slot_dur_s": slot_dur_s,
            }
        )
        t_cursor += slot_dur_s

    voice_only = np.concatenate(voice_arrays, axis=0)
    # Find beat boundaries for subtle whooshes & Motor-0 fault chime timestamp
    beat_cut_times: list[float] = []
    seen_beats: set[int] = set()
    cur = 0.0
    chime_s: float | None = None
    for idx, it in enumerate(timeline):
        b = it["chunk"].beat
        if b not in seen_beats:
            if seen_beats:
                beat_cut_times.append(cur)
            seen_beats.add(b)
        if it["chunk"].fault_pulse_s is not None:
            # Place telemetry chime ~0.12s after fault onset (right as 83ms B_inv isolates M0)
            chime_s = cur + it["chunk"].fault_pulse_s + 0.12
        cur += it["slot_dur_s"] + (intro_s if idx == 0 else 0.0)

    full_mix = _synthesize_evolving_underscore_and_foley(voice_only, sr_out, beat_cut_times, chime_s)
    mix_wav = TMP_DIR / "audio_master_doc_raw.wav"
    sf.write(str(mix_wav), full_mix, sr_out, subtype="FLOAT")
    return mix_wav, timeline, intro_s


def _render_supersampled_drift_clip(src_2x_png: Path, out_mp4: Path, n_frames: int, zoom_end: float = 1.042, pan_dir: float = 1.0) -> None:
    """2x supersampled (3840x2160) smooth float drift downsampled via Lanczos -> zero 1-px jitter."""
    # Gentle floating-point zoom from 1.0 -> zoom_end with subtle horizontal drift, scaled down 2x via Lanczos
    dz = zoom_end - 1.0
    zoom_expr = f"1+{dz:.4f}*on/{max(n_frames, 1)}"
    x_expr = f"iw/2-(iw/zoom/2)+{pan_dir*18.0:.1f}*on/{max(n_frames, 1)}"
    y_expr = "ih/2-(ih/zoom/2)"
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src_2x_png),
            "-vf",
            f"zoompan=z='{zoom_expr}':x='{x_expr}':y='{y_expr}':d={n_frames}:s={W*2}x{H*2}:fps={FPS},scale={W}:{H}:flags=lanczos,setsar=1",
            "-frames:v",
            str(n_frames),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-r",
            str(FPS),
            "-video_track_timescale",
            "30000",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]
    )


def _render_beat_video(
    beat_idx: int,
    beat_items: list[dict[str, Any]],
    assets: dict[str, Any],
    app_clips: dict[str, Path],
    has_next_beat: bool,
    intro_s: float,
    reuse_beats: bool = False,
) -> tuple[Path, float]:
    BEAT_CLIP_DIR.mkdir(parents=True, exist_ok=True)
    slides = assets["slides"]
    spotlights = assets["spotlights"]
    captions = assets["captions"]
    lower_thirds = assets["lower_thirds"]

    lead_s = intro_s if beat_idx == 1 else 0.0
    speech_slot_total = lead_s + sum(it["slot_dur_s"] for it in beat_items)
    out_beat = BEAT_CLIP_DIR / f"beat_{beat_idx:02d}.mp4"
    if reuse_beats and out_beat.exists():
        return out_beat, speech_slot_total

    subclips: list[Path] = []
    for k, it in enumerate(beat_items):
        c: ScriptChunk = it["chunk"]
        dur = it["slot_dur_s"] + (lead_s if k == 0 else 0.0) + (XFADE_S if (k == len(beat_items) - 1 and has_next_beat) else 0.0)
        n_sub_frames = max(2, int(round(dur * FPS)))
        exact_dur = n_sub_frames / float(FPS)
        sub_p = BEAT_CLIP_DIR / f"sub_{c.chunk_id}.mp4"
        base_p = BEAT_CLIP_DIR / f"base_{c.chunk_id}.mp4"

        if c.visual_kind == "sim_clip":
            clip_src = ROOT / c.visual_target
            cur_s = c.clip_offset_s if c.clip_offset_s is not None else 0.0
            slow = max(1.0, float(c.clip_slowmo))

            if c.cutaway_target and c.cutaway_at_frac:
                # Smooth editorial cutaway mid-chunk (e.g. Snowstorm Hover -> FlyThrough Chase+FPV)
                n_a = max(2, int(round(n_sub_frames * c.cutaway_at_frac)))
                xf_f = int(round(0.40 * FPS))
                n_a_pad = n_a + xf_f
                n_b = n_sub_frames - n_a
                cut_a = BEAT_CLIP_DIR / f"cutA_{c.chunk_id}.mp4"
                cut_b = BEAT_CLIP_DIR / f"cutB_{c.chunk_id}.mp4"
                _run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(slides["sim_cinema_bg"]),
                        "-ss",
                        f"{cur_s:.3f}",
                        "-i",
                        str(clip_src),
                        "-filter_complex",
                        f"[1:v]setpts={slow:.3f}*(PTS-STARTPTS),scale=1820:682:flags=lanczos,vignette=PI/7:eval=init,fps={FPS},tpad=stop_mode=clone:stop_duration=4.0,setpts=PTS-STARTPTS[fg];"
                        "[0:v][fg]overlay=50:132:shortest=0,setsar=1[v]",
                        "-map",
                        "[v]",
                        "-frames:v",
                        str(n_a_pad),
                        "-c:v",
                        "libx264",
                        "-preset",
                        "fast",
                        "-crf",
                        "16",
                        "-r",
                        str(FPS),
                        "-video_track_timescale",
                        "30000",
                        "-pix_fmt",
                        "yuv420p",
                        str(cut_a),
                    ]
                )
                _run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(slides["sim_cinema_bg"]),
                        "-ss",
                        "0.4",
                        "-i",
                        str(ROOT / c.cutaway_target),
                        "-filter_complex",
                        f"[1:v]setpts=1.0*(PTS-STARTPTS),scale=1820:682:flags=lanczos,vignette=PI/7:eval=init,fps={FPS},tpad=stop_mode=clone:stop_duration=4.0,setpts=PTS-STARTPTS[fg];"
                        "[0:v][fg]overlay=50:132:shortest=0,setsar=1[v]",
                        "-map",
                        "[v]",
                        "-frames:v",
                        str(n_b),
                        "-c:v",
                        "libx264",
                        "-preset",
                        "fast",
                        "-crf",
                        "16",
                        "-r",
                        str(FPS),
                        "-video_track_timescale",
                        "30000",
                        "-pix_fmt",
                        "yuv420p",
                        str(cut_b),
                    ]
                )
                off_s = n_a / float(FPS)
                _run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(cut_a),
                        "-i",
                        str(cut_b),
                        "-filter_complex",
                        f"[0:v][1:v]xfade=transition=fade:duration=0.40:offset={off_s:.4f},tpad=stop_mode=clone:stop_duration=0.20,setsar=1[v]",
                        "-map",
                        "[v]",
                        "-frames:v",
                        str(n_sub_frames),
                        "-c:v",
                        "libx264",
                        "-preset",
                        "fast",
                        "-crf",
                        "16",
                        "-r",
                        str(FPS),
                        "-video_track_timescale",
                        "30000",
                        "-pix_fmt",
                        "yuv420p",
                        str(base_p),
                    ]
                )
            else:
                _run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(slides["sim_cinema_bg"]),
                        "-ss",
                        f"{cur_s:.3f}",
                        "-i",
                        str(clip_src),
                        "-filter_complex",
                        f"[1:v]setpts={slow:.3f}*(PTS-STARTPTS),scale=1820:682:flags=lanczos,vignette=PI/7:eval=init,fps={FPS},tpad=stop_mode=clone:stop_duration=5.0,setpts=PTS-STARTPTS[fg];"
                        "[0:v][fg]overlay=50:132:shortest=0,setsar=1[v]",
                        "-map",
                        "[v]",
                        "-frames:v",
                        str(n_sub_frames),
                        "-c:v",
                        "libx264",
                        "-preset",
                        "fast",
                        "-crf",
                        "16",
                        "-r",
                        str(FPS),
                        "-video_track_timescale",
                        "30000",
                        "-pix_fmt",
                        "yuv420p",
                        str(base_p),
                    ]
                )
        elif c.visual_kind == "app_clip":
            clip_src = app_clips[c.visual_target]
            cur_s = c.clip_offset_s if c.clip_offset_s is not None else 0.0
            # Frame browser recording cleanly inside 1740x820 rounded bezel (x=90, y=50 -> y=870)
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(slides["app_window_bg"]),
                    "-ss",
                    f"{cur_s:.3f}",
                    "-i",
                    str(clip_src),
                    "-filter_complex",
                    f"[1:v]crop=1920:980:0:28,scale=1740:820:flags=lanczos,fps={FPS},tpad=stop_mode=clone:stop_duration={exact_dur + 2.0:.2f},setpts=PTS-STARTPTS[win];"
                    "[0:v][win]overlay=90:50:shortest=0,setsar=1[v]",
                    "-map",
                    "[v]",
                    "-frames:v",
                    str(n_sub_frames),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "16",
                    "-r",
                    str(FPS),
                    "-video_track_timescale",
                    "30000",
                    "-pix_fmt",
                    "yuv420p",
                    str(base_p),
                ]
            )
        elif c.visual_kind == "figure" and c.chunk_id in spotlights:
            p_a, p_b = spotlights[c.chunk_id]
            xf_d = 0.60
            xf_f = int(round(xf_d * FPS))
            n_a = max(10, int(round(n_sub_frames * 0.52)))
            n_b = n_sub_frames - n_a
            sa_mp4 = BEAT_CLIP_DIR / f"spotA_{c.chunk_id}.mp4"
            sb_mp4 = BEAT_CLIP_DIR / f"spotB_{c.chunk_id}.mp4"
            _render_supersampled_drift_clip(p_a, sa_mp4, n_a + xf_f, zoom_end=1.036, pan_dir=-1.0)
            _render_supersampled_drift_clip(p_b, sb_mp4, n_b, zoom_end=1.038, pan_dir=1.0)
            off_s = n_a / float(FPS)
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(sa_mp4),
                    "-i",
                    str(sb_mp4),
                    "-filter_complex",
                    f"[0:v][1:v]xfade=transition=fade:duration={xf_d:.2f}:offset={off_s:.4f},tpad=stop_mode=clone:stop_duration=0.20,setsar=1[v]",
                    "-map",
                    "[v]",
                    "-frames:v",
                    str(n_sub_frames),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "16",
                    "-r",
                    str(FPS),
                    "-video_track_timescale",
                    "30000",
                    "-pix_fmt",
                    "yuv420p",
                    str(base_p),
                ]
            )
        elif c.visual_target == "outro_card":
            # Outro card with sleek live looping MuJoCo drone PiP (400x150 at x=1422, y=74)
            pip_src = ROOT / "assets/clips/clip_rotor_fault_pid_vs_aeropfn.mp4"
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-loop",
                    "1",
                    "-i",
                    str(slides["outro_card"]),
                    "-stream_loop",
                    "-1",
                    "-ss",
                    "2.8",
                    "-i",
                    str(pip_src),
                    "-filter_complex",
                    f"[1:v]scale=400:150:flags=lanczos,fps={FPS},setpts=PTS-STARTPTS[pip];"
                    "[0:v][pip]overlay=1422:74:shortest=0,setsar=1[v]",
                    "-map",
                    "[v]",
                    "-frames:v",
                    str(n_sub_frames),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "16",
                    "-r",
                    str(FPS),
                    "-video_track_timescale",
                    "30000",
                    "-pix_fmt",
                    "yuv420p",
                    str(base_p),
                ]
            )
        else:
            _render_supersampled_drift_clip(slides[c.visual_target], base_p, n_sub_frames, zoom_end=1.035)

        # Composite broadcast caption + optional 0.6s rotor-fault pulse + optional 3.8s fade-in/out lower-third
        ov_inputs = ["-i", str(base_p), "-i", str(captions[c.chunk_id])]
        fc_steps = ["[0:v][1:v]overlay=0:0[v1]"]
        cur_v = "[v1]"
        in_idx = 2

        if c.fault_pulse_s is not None:
            ps = float(c.fault_pulse_s)
            ov_inputs += ["-loop", "1", "-t", f"{exact_dur:.4f}", "-i", str(slides["fault_pulse"])]
            fc_steps.append(
                f"[{in_idx}:v]format=rgba,fade=t=in:st={ps:.3f}:d=0.12:alpha=1,fade=t=out:st={ps + 0.44:.3f}:d=0.18:alpha=1[fp];"
                f"{cur_v}[fp]overlay=0:0:shortest=1[v_fp]"
            )
            cur_v = "[v_fp]"
            in_idx += 1

        if c.chunk_id in lower_thirds:
            lt_in = 0.25 if k == 0 else 0.15
            lt_out = min(exact_dur - 0.55, lt_in + 3.40)
            ov_inputs += ["-loop", "1", "-t", f"{exact_dur:.4f}", "-i", str(lower_thirds[c.chunk_id])]
            fc_steps.append(
                f"[{in_idx}:v]format=rgba,fade=t=in:st={lt_in:.2f}:d=0.35:alpha=1,fade=t=out:st={max(lt_in+0.5, lt_out):.2f}:d=0.40:alpha=1[lt];"
                f"{cur_v}[lt]overlay=0:0:shortest=1[v_lt]"
            )
            cur_v = "[v_lt]"
            in_idx += 1

        fc_steps.append(f"{cur_v}setsar=1[vout]")
        _run(
            [
                "ffmpeg",
                "-y",
                *ov_inputs,
                "-filter_complex",
                ";".join(fc_steps),
                "-map",
                "[vout]",
                "-frames:v",
                str(n_sub_frames),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "16",
                "-r",
                str(FPS),
                "-video_track_timescale",
                "30000",
                "-pix_fmt",
                "yuv420p",
                str(sub_p),
            ]
        )
        subclips.append(sub_p)

    if len(subclips) == 1:
        shutil.copyfile(subclips[0], out_beat)
    else:
        c_inputs = []
        c_tags = []
        for idx, p in enumerate(subclips):
            c_inputs += ["-i", str(p)]
            c_tags.append(f"[{idx}:v]")
        _run(
            [
                "ffmpeg",
                "-y",
                *c_inputs,
                "-filter_complex",
                f"{''.join(c_tags)}concat=n={len(subclips)}:v=1:a=0,setsar=1[vout]",
                "-map",
                "[vout]",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "16",
                "-r",
                str(FPS),
                "-video_track_timescale",
                "30000",
                "-pix_fmt",
                "yuv420p",
                str(out_beat),
            ]
        )
    return out_beat, speech_slot_total


def _measure_ebur128(mp4_path: Path) -> dict[str, Any]:
    res = subprocess.run(
        ["ffmpeg", "-i", str(mp4_path), "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    info: dict[str, Any] = {}
    for line in res.stderr.splitlines()[-25:]:
        s = line.strip()
        if s.startswith("I:"):
            info["integrated_lufs"] = s
        elif s.startswith("LRA:"):
            info["loudness_range"] = s
        elif s.startswith("Peak:"):
            info["true_peak"] = s
    return info


def _measure_tail_per_sec(mp4_path: Path, n_tail_s: int = 6) -> list[dict[str, Any]]:
    wav_tmp = TMP_DIR / "_tail_check.wav"
    _run(["ffmpeg", "-y", "-i", str(mp4_path), "-vn", "-ar", "48000", "-ac", "2", "-c:a", "pcm_f32le", str(wav_tmp)])
    arr, sr = sf.read(str(wav_tmp), dtype="float32")
    wav_tmp.unlink(missing_ok=True)
    mono = arr.mean(axis=1)
    total_s = len(mono) / float(sr)
    start_sec = max(0, int(np.floor(total_s)) - n_tail_s)
    rows = []
    for s in range(start_sec, int(np.ceil(total_s))):
        seg = mono[s * sr : min(len(mono), (s + 1) * sr)]
        rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
        db = 20.0 * np.log10(max(rms, 1e-7))
        rows.append({"sec": s, "rms_db": round(db, 2)})
    return rows


def assemble_video_and_master_audio(
    voice_name: str,
    assets: dict[str, Any],
    app_clips: dict[str, Path],
    reuse_beats: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Stitch all 7 beats with 0.5s xfade, apply sleek 3px animated progress hairline + chapter ticks, and R128 master."""
    audio_mix_raw, timeline, intro_s = build_voice_and_timeline(voice_name)
    total_audio_s = _ffprobe_duration(audio_mix_raw)

    by_beat: dict[int, list[dict[str, Any]]] = {}
    for item in timeline:
        by_beat.setdefault(item["chunk"].beat, []).append(item)

    beat_ids = sorted(by_beat.keys())
    beat_files: list[tuple[Path, float, int, int]] = []
    chapter_cursor = 0.0
    chapters: list[dict[str, Any]] = []
    for idx, b in enumerate(beat_ids):
        has_next = idx < len(beat_ids) - 1
        bf, net_dur = _render_beat_video(b, by_beat[b], assets, app_clips, has_next, intro_s, reuse_beats=reuse_beats)
        actual_dur = _ffprobe_duration(bf)
        target_file_dur = net_dur + (XFADE_S if has_next else 0.0)
        target_frames = int(round(target_file_dur * FPS))
        beat_files.append((bf, target_frames / float(FPS), b, target_frames))
        round_s = int(round(chapter_cursor))
        chapters.append(
            {
                "beat": b,
                "title": BEATS_META[b],
                "start_s": round(chapter_cursor, 2),
                "timestamp": f"{round_s // 60}:{round_s % 60:02d}",
                "dur_s": round(net_dur, 2),
            }
        )
        chapter_cursor += net_dur
        print(
            f"  [BEAT {b:02d}] target_net={net_dur:.2f}s target_file={target_frames / float(FPS):.2f}s actual_file={actual_dur:.2f}s",
            flush=True,
        )

    # 1) Normalize each beat to its exact frame count and join with exact 0.5s xfade
    video_xfaded = TMP_DIR / "video_doc_xfaded.mp4"
    inputs: list[str] = []
    filter_parts: list[str] = []
    for idx, (bf, _, _, target_frames) in enumerate(beat_files):
        inputs += ["-i", str(bf)]
        filter_parts.append(
            f"[{idx}:v]tpad=stop_mode=clone:stop_duration=0.25,trim=end_frame={target_frames},setpts=PTS-STARTPTS[b{idx}]"
        )

    prev_label = "[b0]"
    stream_dur = beat_files[0][1]
    for idx in range(len(beat_files) - 1):
        offset = max(0.0, stream_dur - XFADE_S)
        stream_dur = offset + beat_files[idx + 1][1]
        out_label = f"[vx{idx}]" if idx < len(beat_files) - 2 else "[vjoin]"
        filter_parts.append(
            f"{prev_label}[b{idx + 1}]xfade=transition=fade:duration={XFADE_S:.2f}:offset={offset:.4f}{out_label}"
        )
        prev_label = out_label

    # 2) Add ultra-minimalist 3px bottom progress hairline + subtle chapter ticks + final 0.8s smooth fade to black
    total_frames = int(round(total_audio_s * FPS))
    tick_filters = [
        "tpad=stop_mode=clone:stop_duration=0.25",
        f"drawbox=x=0:y={H-3}:w={W}:h=3:color=#1E293B@0.90:t=fill",
    ]
    for ch in chapters[1:]:
        tx = int(round((ch["start_s"] / max(total_audio_s, 1e-6)) * W))
        tick_filters.append(f"drawbox=x={tx}:y={H-6}:w=2:h=6:color=#64748B@0.85:t=fill")

    # Smooth emerald progress fill using a 1920x3 color source shifted cleanly from x=-1920 to x=0
    bar_fc = (
        f";color=c=#10B981:s={W}x3:r={FPS}:d={total_audio_s + 0.5:.3f}[bar];"
        f"[vjoin]{','.join(tick_filters)}[vtrk];"
        f"[vtrk][bar]overlay=x='-W+(t/{total_audio_s:.4f})*W':y={H-3}:shortest=1,"
        f"fade=t=out:st={max(0.5, total_audio_s - 0.75):.3f}:d=0.75:color=#060911,setsar=1[vout]"
    )

    _run(
        [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex",
            ";".join(filter_parts) + bar_fc,
            "-map",
            "[vout]",
            "-frames:v",
            str(total_frames),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "17",
            "-r",
            str(FPS),
            "-pix_fmt",
            "yuv420p",
            str(video_xfaded),
        ]
    )

    # 3) Master audio to EBU R128 -14.0 LUFS, True Peak <= -1.0 dBTP, mux with H.264 High +faststart
    out_mp4 = EXPORT_DIR / "aeropfn_door17.mp4"
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(audio_mix_raw),
            "-i",
            str(video_xfaded),
            "-filter_complex",
            "[0:a]loudnorm=I=-14.0:TP=-1.2:LRA=11[aout]",
            "-map",
            "1:v",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
    )

    v_joined_dur = _ffprobe_duration(video_xfaded)
    final_dur = _ffprobe_duration(out_mp4)
    sync_delta = abs(v_joined_dur - total_audio_s)
    if sync_delta > 0.03:
        raise RuntimeError(f"A/V sync drift exceeded 0.03s: audio={total_audio_s:.4f}s vs video={v_joined_dur:.4f}s")

    probe_json = json.loads(
        _run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out_mp4)]).stdout
    )
    ebur = _measure_ebur128(out_mp4)
    tail_rows = _measure_tail_per_sec(out_mp4, n_tail_s=6)

    # 4) Extract 6 full-res 1920x1080 QA frames covering key editorial beats
    QA_FRAME_DIR.mkdir(parents=True, exist_ok=True)
    qa_timestamps = [
        ("qa1_beat1_fault_pulse.png", 4.75),                        # Beat 1 exact fault-pulse highlight
        ("qa2_beat2_fig_spotlight.png", chapters[1]["start_s"] + 4.5),  # Beat 2 Tier-1 figure spotlight
        ("qa3_beat3_snow_fly.png", chapters[2]["start_s"] + 4.0),   # Beat 3 full-bleed snowstorm
        ("qa4_beat4_fpv_pixels.png", chapters[3]["start_s"] + 16.0),  # Beat 4 full-bleed FPV pixels
        ("qa5_beat5_hardware_alfa.png", chapters[4]["start_s"] + 18.0),  # Beat 5 ALFA lower-third + framed browser
        ("qa6_beat7_outro_pip.png", chapters[6]["start_s"] + 4.5),  # Beat 7 clean outro + live drone PiP
    ]
    qa_frames: list[str] = []
    for fname, ts in qa_timestamps:
        fp = QA_FRAME_DIR / fname
        _run(["ffmpeg", "-y", "-ss", f"{min(final_dur - 0.5, ts):.2f}", "-i", str(out_mp4), "-vframes", "1", str(fp)])
        qa_frames.append(str(fp))

    summary = {
        "voice": voice_name,
        "tempo": RYAN_TEMPO,
        "output_mp4": str(out_mp4.relative_to(ROOT)),
        "audio_raw_dur_s": round(total_audio_s, 4),
        "video_xfaded_dur_s": round(v_joined_dur, 4),
        "final_mp4_dur_s": round(final_dur, 4),
        "av_sync_delta_s": round(sync_delta, 4),
        "size_mb": round(out_mp4.stat().st_size / 1e6, 2),
        "streams": probe_json.get("streams", []),
        "ebur128": ebur,
        "tail_per_sec_rms_db": tail_rows,
        "chapters": chapters,
        "qa_frames": qa_frames,
    }
    return out_mp4, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 1080p robotics-lab documentary MP4 for Door 17.")
    parser.add_argument("--voice", default="ryan", help="Voice subfolder under exports/audio_<voice>/.")
    parser.add_argument("--force-tab2", action="store_true", help="Re-capture clean Tab 2 browser clip.")
    parser.add_argument("--reuse-beats", action="store_true", help="Reuse already-rendered beat_01..beat_07 MP4s.")
    args = parser.parse_args()

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Building documentary backdrops, 2x spotlights & restrained overlays (voice={args.voice})...", flush=True)
    assets = render_editorial_assets(SCRIPT_CHUNKS)
    print(
        f"Rendered {len(assets['slides'])} backdrops, {len(assets['spotlights'])} dual spotlights, "
        f"{len(assets['captions'])} captions, {len(assets['lower_thirds'])} lower-thirds.",
        flush=True,
    )

    print("Checking/recording framed Streamlit clips...", flush=True)
    app_clips = record_interactive_app_clips(force_tab2=args.force_tab2)
    print("Stitching beats, hairline progress bar, evolving underscore + R128 mastering...", flush=True)
    out_mp4, summary = assemble_video_and_master_audio(args.voice, assets, app_clips, reuse_beats=args.reuse_beats)
    sum_path = TMP_DIR / "render_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    print(
        f"DONE -> {out_mp4} ({summary['size_mb']:.2f} MB, duration={summary['final_mp4_dur_s']:.2f}s, "
        f"sync_delta={summary['av_sync_delta_s']:.4f}s)",
        flush=True,
    )
    print("EBUR128:", summary["ebur128"], flush=True)
    print("TAIL_RMS:", summary["tail_per_sec_rms_db"], flush=True)


if __name__ == "__main__":
    main()
