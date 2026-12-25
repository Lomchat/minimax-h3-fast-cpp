#!/usr/bin/env python3
"""
Build custom-patched stable-diffusion.cpp (`sd-server`) with all 3 production patches applied cleanly:
  1. patches/01-bigvgan-cuda-35x/             -> 35x faster BigVGAN Audio VAE (FP32 shared-mem Activation1D + cuBLAS ConvTranspose1D)
  2. patches/02-sol-h3-vae-qkv-rope-int8-parallel-audio/ -> 2.3x faster Sol-H3-VAE + parallel async Audio VAE stream
  3. patches/03-sd-server-raw-rgb24-binary-media/        -> Zero-AVI raw RGB24 pipe + zero-base64 /media + no_audio

Usage:
  # Build remotely on Modal (48 vCPUs, ~3 min, saves binary into Modal Volume `minimax-h3-models`):
  modal run scripts/build_sd_server_modal.py --arch 120a-real

  # Or build locally on any CUDA 12.8+ machine:
  python3 scripts/build_sd_server_modal.py --local --arch 120a-real --out ./build/sd-server
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCHES_DIR = REPO_ROOT / "patches"

SD_PATCH_LIST = [
    "01-bigvgan-cuda-35x/sd-cpp.patch",
    "02-sol-h3-vae-qkv-rope-int8-parallel-audio/sd-cpp.patch",
    "03-sd-server-raw-rgb24-binary-media/sd-cpp.patch",
]
GGML_PATCH_LIST = [
    "01-bigvgan-cuda-35x/ggml-cuda.patch",
]
PROFILER_PATCH = "optional-cuda-profiler/ggml-ext-profiler.patch"

DEFAULT_SDCPP_REF = "0a45f1e"


def _run(cmd: str, cwd: Path | None = None) -> None:
    print(f"[BUILD] $ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, cwd=cwd, check=True)


def build_sd_server_core(
    work_dir: Path,
    patches_root: Path,
    cuda_arch: str = "120a-real",
    sdcpp_ref: str = DEFAULT_SDCPP_REF,
    with_profiler: bool = False,
) -> Path:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.parent.mkdir(parents=True, exist_ok=True)

    nproc = os.cpu_count() or 16
    print(f"[BUILD] Cloning stable-diffusion.cpp (ref={sdcpp_ref}, arch={cuda_arch}, jobs={nproc})...", flush=True)
    _run(f"git clone --depth 1 https://github.com/leejet/stable-diffusion.cpp.git {work_dir}")
    if sdcpp_ref and sdcpp_ref != "HEAD":
        # Fetch specific verified commit if shallow HEAD moved ahead
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=work_dir, text=True, capture_output=True)
        if not r.stdout.strip().startswith(sdcpp_ref):
            _run(f"git fetch --depth 1 origin {sdcpp_ref} && git checkout {sdcpp_ref}", cwd=work_dir)
    _run(
        "(git submodule update --init --depth 1 ggml thirdparty/cutlass "
        "|| git submodule update --init ggml thirdparty/cutlass)",
        cwd=work_dir,
    )

    for rel in SD_PATCH_LIST:
        p = patches_root / rel
        _run(f"git apply {p}", cwd=work_dir)
    ggml_patches = list(GGML_PATCH_LIST)
    if with_profiler:
        ggml_patches.append(PROFILER_PATCH)
    for rel in ggml_patches:
        p = patches_root / rel
        _run(f"git apply {p}", cwd=work_dir / "ggml")

    _run(
        "cmake -S . -B build -G Ninja "
        "-DCMAKE_BUILD_TYPE=Release "
        "-DSD_CUDA=ON "
        "-DGGML_CUDA_GRAPHS=ON "
        "-DSD_USE_UPSTREAM_GGML=OFF "
        f'-DCMAKE_CUDA_ARCHITECTURES="{cuda_arch}" '
        "-DSD_WEBP=OFF "
        "-DSD_WEBM=OFF "
        "-DSD_SERVER_BUILD_FRONTEND=OFF "
        "-DSD_OPENSSL=OFF "
        "-DSD_BUILD_SHARED_LIBS=OFF "
        "-DSD_BUILD_EXAMPLES=ON",
        cwd=work_dir,
    )
    _run(f"cmake --build build --target sd-server -j {nproc}", cwd=work_dir)
    return work_dir / "build/bin/sd-server"


# Optional Modal remote 48-vCPU builder (only imported when not running --local)
if "--local" not in sys.argv:
    try:
        import modal

        VOLUME_NAME = os.environ.get("H3_MODAL_VOLUME", "minimax-h3-models")
        app = modal.App("minimax-h3-fast-sdcpp-build")
        volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

        builder_image = (
            modal.Image.from_registry(
                "nvidia/cuda:12.8.1-devel-ubuntu24.04",
                add_python="3.12",
            )
            .apt_install(
                "git",
                "cmake",
                "ninja-build",
                "build-essential",
                "pkg-config",
                "libgomp1",
                "ca-certificates",
            )
            .add_local_dir(str(PATCHES_DIR), remote_path="/patches")
        )

        @app.function(image=builder_image, volumes={"/models": volume}, cpu=48.0, memory=32768, timeout=1800)
        def build_remote(
            arch: str = "120a-real",
            ref: str = DEFAULT_SDCPP_REF,
            with_profiler: bool = False,
            bin_name: str = "sd-server-fast",
        ) -> dict[str, Any]:
            t0 = time.monotonic()
            built = build_sd_server_core(
                work_dir=Path("/tmp/sdcpp"),
                patches_root=Path("/patches"),
                cuda_arch=arch,
                sdcpp_ref=ref,
                with_profiler=with_profiler,
            )
            dest = Path("/models/bin") / bin_name
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            shutil.copy2(built, tmp)
            os.chmod(tmp, 0o755)
            tmp.replace(dest)
            volume.commit()
            dt = round(time.monotonic() - t0, 1)
            size_mb = round(dest.stat().st_size / 1e6, 1)
            print(f"[BUILD] SUCCESS in {dt}s -> {dest} ({size_mb} MB)", flush=True)
            return {"ok": True, "seconds": dt, "size_mb": size_mb, "path": str(dest)}

        @app.local_entrypoint()
        def main(
            arch: str = "120a-real",
            ref: str = DEFAULT_SDCPP_REF,
            with_profiler: bool = False,
            bin_name: str = "sd-server-fast",
        ) -> None:
            print("Result:", build_remote.remote(arch=arch, ref=ref, with_profiler=with_profiler, bin_name=bin_name))
    except ImportError:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build patched sd-server locally.")
    parser.add_argument("--local", action="store_true", help="Build locally instead of via Modal.")
    parser.add_argument("--arch", default="120a-real", help="CMAKE_CUDA_ARCHITECTURES (e.g. 120a-real, 90, 89).")
    parser.add_argument("--ref", default=DEFAULT_SDCPP_REF, help="stable-diffusion.cpp git commit/tag or HEAD.")
    parser.add_argument("--with-profiler", action="store_true", help="Also apply SD_CUDA_PROFILE=1 profiler patch.")
    parser.add_argument("--work-dir", default="/tmp/sdcpp-fast-build", help="Scratch clone directory.")
    parser.add_argument("--out", default="./sd-server-fast", help="Destination binary path.")
    args = parser.parse_args()

    built_bin = build_sd_server_core(
        work_dir=Path(args.work_dir),
        patches_root=PATCHES_DIR,
        cuda_arch=args.arch,
        sdcpp_ref=args.ref,
        with_profiler=args.with_profiler,
    )
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built_bin, out_path)
    os.chmod(out_path, 0o755)
    print(f"[LOCAL BUILD] Done -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
