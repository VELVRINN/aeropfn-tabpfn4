"""Colab T4 driver for Phase 1 closed-loop AeroPFN simulation benchmark & EGL video clips."""

from __future__ import annotations

import os
import subprocess
import sys


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def main() -> None:
    try:
        os.makedirs("/usr/share/glvnd/egl_vendor.d", exist_ok=True)
        with open("/usr/share/glvnd/egl_vendor.d/10_nvidia.json", "w") as f:
            f.write('{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}\n')

        print("[1/5] Installing headless EGL/OpenGL libs & ffmpeg...", flush=True)
        subprocess.run(
            "apt-get update -qq && apt-get install -y -qq libegl-dev libegl1 libglvnd0 libglx0 libgles2 libosmesa6 ffmpeg >/dev/null",
            shell=True,
            check=True,
        )

        print("[2/5] Installing MuJoCo-drones-gym + tabpfn>=10.5.0 + lightgbm + scikit-learn...", flush=True)
        if not os.path.exists("/content/MuJoCo-drones-gym"):
            _run(["git", "clone", "--depth", "1", "https://github.com/tau-intelligence/MuJoCo-drones-gym.git", "/content/MuJoCo-drones-gym"])
        _run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-U",
                "-e",
                "/content/MuJoCo-drones-gym[viz]",
                "Pillow",
                "tabpfn>=10.5.0",
                "lightgbm",
                "scikit-learn",
                "scipy",
            ]
        )

        print("[3/5] Installing local aeropfn package...", flush=True)
        if os.path.exists("/content/aero_pkg.tar.gz"):
            os.makedirs("/content/aero_pkg", exist_ok=True)
            _run(["tar", "-xzf", "/content/aero_pkg.tar.gz", "-C", "/content/aero_pkg"])
        _run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", "/content/aero_pkg"])

        env = dict(os.environ)
        env["MUJOCO_GL"] = "egl"
        env["PYOPENGL_PLATFORM"] = "egl"
        env["MJ_DRONES_CF2_ASSETS"] = "/content/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2"
        env["OMP_NUM_THREADS"] = "4"
        env["OPENBLAS_NUM_THREADS"] = "4"
        env["MKL_NUM_THREADS"] = "4"
        env["TABPFN_NO_BROWSER"] = "1"
        env["PYTHONPATH"] = f"/content/aero_pkg:{env.get('PYTHONPATH', '')}"

        if os.path.exists("/content/.env"):
            with open("/content/.env") as f:
                for line in f:
                    s = line.strip()
                    if s and not s.startswith("#") and "=" in s:
                        k, v = s.split("=", 1)
                        env[k.strip()] = v.strip()

        print("[4/5] Running phase1_sim_bench.py...", flush=True)
        proc = subprocess.Popen(
            [sys.executable, "-u", "/content/phase1_sim_bench.py"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"phase1_sim_bench.py exited with {rc}")
        if os.path.exists("/content/out"):
            _run(["tar", "-czf", "/content/phase1_sim_out.tar.gz", "-C", "/content/out", "."])
        print("[5/5] PHASE1_SIM_BENCH_COMPLETE", flush=True)
    finally:
        if os.path.exists("/content/.env"):
            os.remove("/content/.env")


if __name__ == "__main__":
    main()
