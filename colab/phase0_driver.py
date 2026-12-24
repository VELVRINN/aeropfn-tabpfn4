"""Colab T4 driver for Phase 0 setup, EGL provisioning, MuJoCo-drones-gym, and TabPFN roofline."""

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

        print("[1/4] Installing headless EGL/OpenGL libs...", flush=True)
        subprocess.run(
            "apt-get update -qq && apt-get install -y -qq libegl-dev libegl1 libglvnd0 libglx0 libgles2 libosmesa6 >/dev/null",
            shell=True,
            check=True,
        )

        print("[2/4] Cloning & installing MuJoCo-drones-gym + tabpfn>=10.5.0...", flush=True)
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
                "python-dotenv",
            ]
        )

        env = dict(os.environ)
        env["MUJOCO_GL"] = "egl"
        env["PYOPENGL_PLATFORM"] = "egl"
        env["MJ_DRONES_CF2_ASSETS"] = "/content/MuJoCo-drones-gym/multi_drone_mujoco/assets/cf2"
        env["OMP_NUM_THREADS"] = "4"
        env["OPENBLAS_NUM_THREADS"] = "4"
        env["MKL_NUM_THREADS"] = "4"
        env["TABPFN_NO_BROWSER"] = "1"

        if os.path.exists("/content/.env"):
            with open("/content/.env") as f:
                for line in f:
                    s = line.strip()
                    if s and not s.startswith("#") and "=" in s:
                        k, v = s.split("=", 1)
                        env[k.strip()] = v.strip()

        print("[3/4] Running phase0_t4_probe.py...", flush=True)
        proc = subprocess.Popen(
            [sys.executable, "-u", "/content/phase0_t4_probe.py"],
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
            raise RuntimeError(f"phase0_t4_probe.py exited with {rc}")
        print("[4/4] PHASE0_T4_PROBE_COMPLETE", flush=True)
    finally:
        if os.path.exists("/content/.env"):
            os.remove("/content/.env")


if __name__ == "__main__":
    main()
