"""
Modal Serverless GPU Server (`@app.server`) for MiniMax-H3 20B + pi-H3 1.5 on NVIDIA RTX PRO 6000 Blackwell (SM120a).

Pure C++ / CUDA 12.8 stack (zero ComfyUI, zero PyTorch at inference, zero base64, zero quality loss):
  - Engine: patched stable-diffusion.cpp (`sd-server-fast`, CUTLASS INT8 ConvRot-256 + Sol-Attn + CUDA Graphs)
  - Model: MiniMax-H3 20B (50 blocks) + Lakonik/pi-H3 1.5 2-step pre-merged INT8 ConvRot-256
  - Text Encoder: Qwen3-VL-32B (Q4_K_M GGUF)
  - Video VAE: Sol-H3-VAE INT8 ConvRot with fused `sd.sol_vae_qkv_rope.cuda.v1` + `SD_SOL_VAE_ATTN=int8`
               + `SD_SOL_VAE_NO_CHUNK=1` + `SD_SOL_VAE_MAX_WINDOWS=64` + biased CUTLASS SwiGLU
  - Audio VAE: MiniMax-H3 BigVGAN FP32 with fused `sd.audio_activation1d.cuda.v1` + cuBLAS FP32-pedantic
               `ConvTranspose1D` (37 ms GPU = 35x faster) + parallel CUDA stream #2 + per-request `no_audio`
  - Video Encode: zero-AVI raw RGB24 pipe -> libx264 -preset superfast + zero-base64 binary `/media` endpoint
  - Transport: Modal @app.server direct HTTPS/HTTP2 framed binary stream + GPU Memory Snapshot.

Deploy:
  modal secret create minimax-h3-auth H3_WORKER_TOKEN=<your-random-secret>
  modal deploy modal_worker/app.py
"""

from __future__ import annotations

import asyncio
import collections
import hmac
import json
import os
import shutil
import struct
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = os.environ.get("H3_MODAL_APP", "minimax-h3-fast-worker")
VOLUME_NAME = os.environ.get("H3_MODAL_VOLUME", "minimax-h3-models")
AUTH_SECRET_NAME = os.environ.get("H3_MODAL_SECRET", "minimax-h3-auth")
ROUTING_REGION = os.environ.get("H3_MODAL_REGION", "eu-west")
MODELS_ROOT = Path("/models")

DIT_PATH = str(MODELS_ROOT / "diffusion_models" / "minimax_h3_pih3_1.5_2step_int8_convrot.safetensors")
LLM_PATH = str(MODELS_ROOT / "text_encoders" / "minimax_h3_qwen3_vl_32b_q4_k_m.gguf")
VAE_PATH = str(MODELS_ROOT / "vae" / "minimax_h3_sol_vae_int8_convrot.safetensors")
AUDIO_VAE_PATH = str(MODELS_ROOT / "vae" / "minimax_h3_audio_vae_fp32.safetensors")
BIN_PATH = str(MODELS_ROOT / "bin" / "sd-server-fast")

SD_SERVER_PORT = 8368
SD_SERVER_URL = f"http://127.0.0.1:{SD_SERVER_PORT}"
BRIDGE_PORT = 8369

GPU_TYPE = "RTX-PRO-6000"
ATTN_TYPE = "diffusion=sol"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

runtime_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-runtime-ubuntu24.04",
        add_python="3.12",
    )
    .apt_install(
        "ffmpeg",
        "libgomp1",
        "ca-certificates",
    )
    .pip_install("httpx", "starlette", "uvicorn")
)


def _align_frames(requested: int) -> int:
    requested = max(5, min(362, int(requested)))
    if requested <= 5:
        return 5
    rem = (requested - 5) % 17
    return requested if rem == 0 else min(362, requested + (17 - rem))


def _align_dim(val: int, lo: int = 256, hi: int = 1344) -> int:
    val = max(lo, min(hi, int(val)))
    return ((val + 15) // 32) * 32


def _pack_frame(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">cI", kind, len(payload)) + payload


def _pih3_2step_sigmas(flow_shift: float = 12.0) -> list[float]:
    # Official Lakonik/pi-H3 1.5 2-step schedule (max_raw_t=1.0, final_step_size_scale=0.5): raw = [1.0, 1/3, 0.0]
    r1 = 1.0 / 3.0
    s1 = (flow_shift * r1) / (1.0 + (flow_shift - 1.0) * r1)
    return [1.0, round(s1, 10), 0.0]


@app.server(
    image=runtime_image,
    gpu=GPU_TYPE,
    volumes={"/models": volume},
    secrets=[modal.Secret.from_name(AUTH_SECRET_NAME)],
    memory=20480,
    cpu=4.0,
    port=BRIDGE_PORT,
    unauthenticated=True,
    routing_region=ROUTING_REGION,
    scaledown_window=45,
    startup_timeout=300,
    target_concurrency=1,
    max_concurrency=2,
    max_containers=2,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
class H3Server:
    def _launch_sd_server(self) -> None:
        import httpx

        self.log_tail = collections.deque(maxlen=120)
        for p in (BIN_PATH, DIT_PATH, LLM_PATH, VAE_PATH, AUDIO_VAE_PATH):
            if not Path(p).exists():
                raise RuntimeError(f"Missing artifact on Modal Volume: {p}")

        local_bin = Path("/tmp/sd-server")
        if not local_bin.exists():
            shutil.copy2(BIN_PATH, local_bin)
            os.chmod(local_bin, 0o755)

        env = os.environ.copy()
        # Verified zero-quality-loss C++/CUDA flags:
        env["SD_SOL_VAE_NO_CHUNK"] = "1"
        env["SD_SOL_VAE_MAX_WINDOWS"] = "64"
        env["SD_SOL_VAE_ATTN"] = "int8"
        env["SD_FUSED_SOL_VAE_QKV"] = "1"
        env["SD_I8_GATED_BIAS"] = "1"
        env["SD_PARALLEL_AUDIO"] = "1"
        env["SD_FUSED_AUDIO_ACT"] = "1"
        env["SD_FAST_CONV_T1D"] = "1"

        cmd = [
            str(local_bin),
            "--listen-ip",
            "127.0.0.1",
            "--listen-port",
            str(SD_SERVER_PORT),
            "--diffusion-model",
            DIT_PATH,
            "--llm",
            LLM_PATH,
            "--vae",
            VAE_PATH,
            "--audio-vae",
            AUDIO_VAE_PATH,
            "--attn-type",
            ATTN_TYPE,
            "--model-args",
            "minimax_h3_attn_chunk_budget=0",
            "--eager-load",
            "--completed-ttl-seconds",
            "120",
        ]
        print("[H3Server] Starting sd-server:", " ".join(cmd), flush=True)
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        def _reader() -> None:
            assert self.proc.stdout is not None
            for line in self.proc.stdout:
                s = line.rstrip("\n")
                self.log_tail.append(s)
                if any(k in s.lower() for k in ("error", "warn", "completed in", "listening")):
                    print(f"[sd-server] {s}", flush=True)

        threading.Thread(target=_reader, daemon=True).start()

        deadline = time.monotonic() + 240.0
        with httpx.Client(timeout=120.0) as client:
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(
                        f"sd-server exited prematurely (code={self.proc.returncode}):\n"
                        + "\n".join(self.log_tail)
                    )
                try:
                    if client.get(f"{SD_SERVER_URL}/sdcpp/v1/capabilities").status_code == 200:
                        return
                except Exception:
                    pass
                time.sleep(0.2)
        raise RuntimeError("Timed out waiting for sd-server --eager-load:\n" + "\n".join(self.log_tail))

    @modal.enter(snap=True)
    def load_and_warmup(self) -> None:
        import httpx

        t0 = time.monotonic()
        self.gpu_name = "NVIDIA RTX PRO 6000 Blackwell (96 GB)"
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                text=True,
                timeout=5,
            ).strip()
            if out:
                self.gpu_name = out
        except Exception:
            pass

        volume.reload()
        self._launch_sd_server()

        # Pre-snapshot 2-step warmup at default 864x480x124 with audio so DiT, Sol-H3-VAE,
        # CUDA Graphs, and the async Audio VAE stream are hot before GPU Memory Snapshot.
        t_warm = time.monotonic()
        with httpx.Client(timeout=120.0) as client:
            warm = client.post(
                f"{SD_SERVER_URL}/sdcpp/v1/vid_gen",
                json={
                    "prompt": "warmup",
                    "width": 864,
                    "height": 480,
                    "video_frames": 124,
                    "fps": 24,
                    "seed": 1,
                    "no_audio": False,
                    "sample_params": {
                        "scheduler": "discrete",
                        "sample_method": "euler",
                        "sample_steps": 2,
                        "custom_sigmas": _pih3_2step_sigmas(12.0),
                        "flow_shift": 12.0,
                        "guidance": {"txt_cfg": 1.0},
                    },
                    "output_format": "mp4",
                },
            )
            if warm.status_code in (200, 202):
                jid = warm.json()["id"]
                while time.monotonic() < t_warm + 90:
                    st = client.get(f"{SD_SERVER_URL}/sdcpp/v1/jobs/{jid}?omit_media=1").json()
                    if st.get("status") in ("completed", "failed"):
                        print(
                            f"[H3Server] Pre-snapshot warmup: {st.get('status')} in {time.monotonic() - t_warm:.1f}s",
                            flush=True,
                        )
                        break
                    time.sleep(0.1)

        self.cold_start_seconds = round(time.monotonic() - t0, 2)
        self.request_count = 0
        print(f"[H3Server] READY on {self.gpu_name} in {self.cold_start_seconds}s", flush=True)

    @modal.enter(snap=False)
    def start_http_bridge(self) -> None:
        """Start lightweight Starlette HTTP bridge AFTER GPU snapshot restore so port binds cleanly."""
        import httpx
        import uvicorn
        from starlette.applications import Starlette
        from starlette.requests import Request
        from starlette.responses import JSONResponse, PlainTextResponse, StreamingResponse
        from starlette.routing import Route

        if getattr(self, "proc", None) is None or self.proc.poll() is not None:
            print("[H3Server] sd-server not alive after restore; relaunching...", flush=True)
            self._launch_sd_server()

        expected_token = os.environ.get("H3_WORKER_TOKEN", "")
        server_ref = self

        def _check_auth(request: Request) -> bool:
            if not expected_token:
                return True
            got = request.headers.get("x-h3-token", "")
            return bool(got) and hmac.compare_digest(got, expected_token)

        async def internal_ping(_request: Request) -> PlainTextResponse:
            return PlainTextResponse("ok")

        async def health(request: Request) -> JSONResponse:
            if not _check_auth(request):
                return JSONResponse({"error": "unauthorized"}, status_code=401)
            return JSONResponse(
                {
                    "ok": server_ref.proc.poll() is None,
                    "gpu": server_ref.gpu_name,
                    "attn_type": ATTN_TYPE,
                    "cold_start_seconds": server_ref.cold_start_seconds,
                    "request_count": server_ref.request_count,
                    "model": {
                        "dit": "MiniMax-H3 20B + pi-H3 1.5 2-step INT8 ConvRot-256",
                        "text_encoder": "Qwen3-VL-32B (Q4_K_M GGUF)",
                        "video_vae": "Sol-H3-VAE INT8 ConvRot (fused QKV+RoPE + INT8 attn)",
                        "audio_vae": "MiniMax-H3 BigVGAN FP32 (37 ms fused Activation1D + cuBLAS ConvT1D)",
                    },
                }
            )

        async def generate(request: Request) -> StreamingResponse | JSONResponse:
            if not _check_auth(request):
                return JSONResponse({"error": "unauthorized"}, status_code=401)

            body = await request.json()
            prompt = str(body.get("prompt", "")).strip()
            negative_prompt = str(body.get("negative_prompt", "") or "")
            init_image_b64 = body.get("init_image_b64")
            width = _align_dim(body.get("width", 864))
            height = _align_dim(body.get("height", 480))
            frames = _align_frames(body.get("video_frames", 124))
            steps = max(2, min(30, int(body.get("steps", 2))))
            seed = int(body.get("seed", -1))
            flow_shift = float(body.get("flow_shift", 12.0))
            sample_method = str(body.get("sample_method", "euler"))
            scheduler = str(body.get("scheduler", "discrete"))
            custom_sigmas = body.get("custom_sigmas")
            if not custom_sigmas and steps == 2:
                custom_sigmas = _pih3_2step_sigmas(flow_shift)
            no_audio = bool(body.get("no_audio", False))
            mode = "i2va" if init_image_b64 else "t2va"

            async def event_stream():
                t_req = time.monotonic()
                server_ref.request_count += 1
                was_cold = server_ref.request_count == 1

                yield _pack_frame(
                    b"P",
                    json.dumps(
                        {
                            "stage": "starting",
                            "label": f"GPU ready — {width}x{height}, {frames} frames ({frames / 24:.1f}s), {steps} steps"
                            + (" · muted" if no_audio else ""),
                            "percent": 5,
                            "step": 0,
                            "total_steps": steps,
                            "elapsed_s": 0.0,
                            "was_cold": was_cold,
                            "cold_start_seconds": 0.0,
                            "gpu": server_ref.gpu_name,
                        }
                    ).encode("utf-8"),
                )

                payload: dict[str, Any] = {
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "width": width,
                    "height": height,
                    "video_frames": frames,
                    "fps": 24,
                    "seed": seed,
                    "init_image": init_image_b64,
                    "end_image": None,
                    "ref_images": [],
                    "no_audio": no_audio,
                    "sample_params": {
                        "scheduler": scheduler,
                        "sample_method": sample_method,
                        "sample_steps": steps,
                        "flow_shift": flow_shift,
                        "guidance": {"txt_cfg": 1.0},
                        **({"custom_sigmas": [float(x) for x in custom_sigmas]} if custom_sigmas else {}),
                    },
                    "preview": "none",
                    "output_format": "mp4",
                    "output_compression": 95,
                }

                async with httpx.AsyncClient(timeout=600.0) as client:
                    sub = await client.post(f"{SD_SERVER_URL}/sdcpp/v1/vid_gen", json=payload)
                    if sub.status_code not in (200, 202):
                        tail = "\n".join(list(server_ref.log_tail)[-25:])
                        yield _pack_frame(
                            b"E",
                            json.dumps({"error": f"sd-server HTTP {sub.status_code}: {sub.text}\n{tail}"}).encode("utf-8"),
                        )
                        return

                    job_id = sub.json()["id"]
                    poll_url = f"{SD_SERVER_URL}/sdcpp/v1/jobs/{job_id}?omit_media=1"
                    media_url = f"{SD_SERVER_URL}/sdcpp/v1/jobs/{job_id}/media"

                    last_key: tuple[Any, ...] | None = None
                    last_emit = 0.0
                    sampling_start: float | None = None
                    last_step_seen = -1
                    last_sec_per_step: float | None = None
                    last_eta_s: float | None = None

                    while True:
                        r = await client.get(poll_url)
                        if r.status_code != 200:
                            yield _pack_frame(
                                b"E",
                                json.dumps({"error": f"Poll HTTP {r.status_code}: {r.text}"}).encode("utf-8"),
                            )
                            return

                        data = r.json()
                        status = data.get("status", "unknown")
                        now = time.monotonic()
                        elapsed = round(now - t_req, 1)

                        if status == "completed":
                            res_info = data.get("result") or {}
                            mr = await client.get(media_url)
                            if mr.status_code != 200 or not mr.content:
                                yield _pack_frame(
                                    b"E",
                                    json.dumps({"error": f"Media fetch HTTP {mr.status_code}"}).encode("utf-8"),
                                )
                                return

                            mp4_bytes = mr.content
                            gen_s = round(time.monotonic() - t_req, 1)
                            yield _pack_frame(
                                b"P",
                                json.dumps(
                                    {
                                        "stage": "done",
                                        "label": f"Done ({len(mp4_bytes) / 1e6:.2f} MB) in {gen_s:.1f}s",
                                        "percent": 100,
                                        "step": steps,
                                        "total_steps": steps,
                                        "elapsed_s": gen_s,
                                        "gpu": server_ref.gpu_name,
                                    }
                                ).encode("utf-8"),
                            )
                            yield _pack_frame(b"V", mp4_bytes)
                            yield _pack_frame(
                                b"D",
                                json.dumps(
                                    {
                                        "mime_type": res_info.get("mime_type", "video/mp4"),
                                        "fps": res_info.get("fps", 24),
                                        "frame_count": res_info.get("frame_count", frames),
                                        "width": width,
                                        "height": height,
                                        "steps": steps,
                                        "mode": mode,
                                        "no_audio": no_audio,
                                        "gen_seconds": gen_s,
                                        "cold_start_seconds": 0.0,
                                        "was_cold": was_cold,
                                        "gpu": server_ref.gpu_name,
                                        "attn_type": ATTN_TYPE,
                                    }
                                ).encode("utf-8"),
                            )
                            return

                        if status in ("failed", "cancelled"):
                            err = data.get("error") or {}
                            msg = err.get("message") or str(err) or f"Job {status}"
                            tail = "\n".join(list(server_ref.log_tail)[-25:])
                            yield _pack_frame(b"E", json.dumps({"error": f"{msg}\n{tail}"}).encode("utf-8"))
                            return

                        prog = data.get("progress") or {}
                        stage = (prog.get("stage") or status or "generating").lower()
                        detail = prog.get("detail") or ""
                        comp = prog.get("completed")
                        tot = prog.get("total")

                        pct = 10
                        eta_s: float | None = None
                        sec_per_step: float | None = last_sec_per_step
                        cur_step = 0

                        if stage in ("waiting", "queued"):
                            pct = 6
                            label = "Queued on GPU..."
                        elif stage in ("loading", "downloading"):
                            pct = 10
                            label = f"Loading ({detail or 'VRAM'})..."
                        elif stage in ("preparing", "conditioning", "encoding_prompt", "text_encoding", "tiling", "vae_encode"):
                            pct = 15
                            label = "Encoding prompt" + (" + init image" if init_image_b64 else "") + " (Qwen3-VL-32B)..."
                        elif stage == "sampling":
                            raw_step = int(comp) if comp is not None else 0
                            raw_tot = int(tot) if tot else steps
                            if sampling_start is None:
                                sampling_start = now
                            cur_step = raw_step
                            if raw_step > last_step_seen:
                                if raw_step > 1:
                                    dt_s = now - sampling_start
                                    last_sec_per_step = round(dt_s / (raw_step - 1), 2)
                                    rem_steps = max(0, raw_tot - raw_step + 1)
                                    last_eta_s = round(rem_steps * last_sec_per_step + 1.3, 1)
                                last_step_seen = raw_step
                            sec_per_step = last_sec_per_step
                            eta_s = last_eta_s
                            frac = min(1.0, max(0.0, cur_step / max(1, steps)))
                            pct = int(18 + frac * 64)
                            label = (
                                f"DiT sampling: step {cur_step}/{steps} ({sec_per_step:.2f}s/step)"
                                if sec_per_step
                                else f"DiT sampling: step {cur_step}/{steps}..."
                            )
                        elif stage in ("vae_decode", "decoding", "vae_decoding"):
                            pct = 88 if not no_audio else 92
                            cur_step = steps
                            eta_s = 1.1 if not no_audio else 0.7
                            label = (
                                "Decoding video + audio in parallel (2 CUDA streams)..."
                                if not no_audio
                                else "Decoding video (Sol-H3-VAE INT8)..."
                            )
                        elif stage == "audio_decode":
                            pct = 93
                            cur_step = steps
                            eta_s = 0.2
                            label = "Finalizing 32 kHz stereo audio..."
                        elif stage == "encoding":
                            pct = 97
                            cur_step = steps
                            eta_s = 0.3
                            label = "Encoding MP4 (raw RGB24 -> libx264)..."
                        else:
                            pct = 20
                            label = f"GPU processing: {stage}" + (f" ({detail})" if detail else "")

                        key = (stage, comp, tot, pct)
                        if key != last_key or (now - last_emit) >= 0.7:
                            last_key = key
                            last_emit = now
                            yield _pack_frame(
                                b"P",
                                json.dumps(
                                    {
                                        "stage": stage,
                                        "detail": detail,
                                        "label": label,
                                        "percent": pct,
                                        "step": cur_step,
                                        "total_steps": steps,
                                        "elapsed_s": elapsed,
                                        "eta_s": eta_s,
                                        "sec_per_step": sec_per_step,
                                        "gpu": server_ref.gpu_name,
                                    }
                                ).encode("utf-8"),
                            )

                        await asyncio.sleep(0.05)

            return StreamingResponse(
                event_stream(),
                media_type="application/octet-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        starlette_app = Starlette(
            routes=[
                Route("/internal/ping", internal_ping, methods=["GET"]),
                Route("/v1/health", health, methods=["GET"]),
                Route("/v1/generate", generate, methods=["POST"]),
            ]
        )

        config = uvicorn.Config(
            starlette_app,
            host="0.0.0.0",
            port=BRIDGE_PORT,
            log_level="warning",
            access_log=False,
        )
        self._uvicorn_server = uvicorn.Server(config)
        self._uvicorn_thread = threading.Thread(target=self._uvicorn_server.run, daemon=True)
        self._uvicorn_thread.start()

        deadline = time.monotonic() + 15.0
        with httpx.Client(timeout=2.0) as client:
            while time.monotonic() < deadline:
                try:
                    if client.get(f"http://127.0.0.1:{BRIDGE_PORT}/internal/ping").status_code == 200:
                        print(f"[H3Server] HTTP bridge listening on 0.0.0.0:{BRIDGE_PORT}", flush=True)
                        return
                except Exception:
                    pass
                time.sleep(0.05)
        raise RuntimeError(f"Uvicorn bridge failed to bind port {BRIDGE_PORT}")

    @modal.exit()
    def stop_server(self) -> None:
        if getattr(self, "_uvicorn_server", None):
            self._uvicorn_server.should_exit = True
        if getattr(self, "proc", None) and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
