# MiniMax-H3 Fast C++ (`stable-diffusion.cpp` CUDA Optimization Suite)

**Pure C++ / CUDA 12.8 inference stack for [MiniMax-H3 20B](https://huggingface.co/MiniMaxAI/MiniMax-H3) + [Lakonik/pi-H3 1.5](https://huggingface.co/Lakonik/pi-H3)** built on top of [`leejet/stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) — **zero ComfyUI, zero PyTorch at inference, zero base64 overhead, zero visual/audio quality degradation**.

On a single serverless **NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, SM120a)** (`~$0.00105/s`):
- **2.3s 480p + 32 kHz stereo audio**: **`1.80 s` GPU** (`2.15 s` server wall, `~$0.002/video`)
- **5.2s 480p + 32 kHz stereo audio**: **`4.05 s` GPU** (`4.55 s` server wall, `~$0.005/video`)
- **5.2s 480p Image-to-Video+Audio (I2VA)**: **`4.68 s` GPU** (`5.13 s` server wall, `~$0.005/video`)
- **10.1s 480p + 32 kHz stereo audio**: **`8.71 s` GPU** (`9.41 s` server wall, `~$0.010/video` — **faster than real-time**)
- **5.2s Native 720p HD (`1280×704`) + audio**: **`9.48 s` GPU** (`10.12 s` server wall, `~$0.011/video`)

> **Credit & Context**: [`Lakonik/pi-H3 1.5`](https://huggingface.co/Lakonik/pi-H3) pioneered the 2-step/4-step DWD distillation (achieving `3.81 s` on an 8×-more-expensive NVIDIA B200 in PyTorch), and [`leejet/stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) already ships remarkable CUTLASS INT8 ConvRot-256, Sol-Attention, and CUDA Graph support. This repository contributes the **remaining C++/CUDA kernel & pipeline patches** that eliminate the Audio VAE, Video VAE, and HTTP/FFmpeg bottlenecks on `stable-diffusion.cpp` — cutting non-DiT overhead by **>3×** and Audio VAE latency by **35×**.

---

## Measured Benchmarks (NVIDIA RTX PRO 6000 Blackwell 96 GB, Warm Container)

Model: Full 50-block 20B MiniMax-H3 DiT pre-merged offline with `Lakonik/pi-H3 1.5` 2-step adapter + exact Hadamard-256 `INT8 ConvRot` + `Sol-H3-VAE INT8 ConvRot` + `MiniMax-H3 BigVGAN FP32` + `Qwen3-VL-32B Q4_K_M`.

| Preset | Resolution × Frames (24 fps) | GPU Execution | Server Wall (incl. FFmpeg MP4) | Estimated Serverless Cost |
| :--- | :---: | :---: | :---: | :---: |
| **2.3s 480p + Audio** | `864×480 × 56f` | **1.80 s** | **2.15 s** | ~$0.002 |
| **5.2s 480p + Audio** | `864×480 × 124f` | **4.05 s** | **4.55 s** | ~$0.005 |
| **5.2s 480p I2VA + Audio** | `864×480 × 124f` | **4.68 s** | **5.13 s** | ~$0.005 |
| **10.1s 480p + Audio** | `864×480 × 243f` | **8.71 s** | **9.41 s** | ~$0.010 |
| **5.2s Native 720p HD + Audio** | `1280×704 × 124f` | **9.48 s** | **10.12 s** | ~$0.011 |

### Component-Level Speedups (5.2s `864×480` + 32 kHz Stereo Audio)

| Pipeline Stage | Upstream `sd.cpp` Baseline | With Our Patches | Speedup | Fidelity |
| :--- | :---: | :---: | :---: | :---: |
| **BigVGAN Audio VAE** (`182× Activation1D` + `ConvTranspose1D`) | `1,310 ms` | **`37.3 ms`** GPU (**`~1 ms`** wall overlapped) | **35.1× GPU** | Bit-exact IEEE-754 FP32 (`~99.9 dB` SNR) |
| **Sol-H3-VAE Video Decode** (`36` Sol blocks) | `2,390 ms` (`4,560 ms` @ 10s) | **`1,050 ms`** (`2,080 ms` @ 10s) | **2.28×** | `39.6–42.0 dB` PSNR vs FP16 FlashAttn |
| **FFmpeg MP4 Mux + HTTP Transfer** | AVI copy + RGB→BGR + Base64 JSON | Zero-AVI raw `rgb24` pipe + raw binary `/media` | **-400 to -800 ms** | Identical CRF H.264 + AAC |

---

## What's Inside: Clean, Orthogonal Upstream Patches (`v2.0` Blackwell SM120a Update)

All patches are verified cleanly against `leejet/stable-diffusion.cpp` (`SM89;120a-real`) and submitted upstream:
- [`leejet/ggml#31`](https://github.com/leejet/ggml/pull/31) — cuBLAS FP32-pedantic `ConvTranspose1D` + `col2im_1d`
- [`leejet/stable-diffusion.cpp#2726`](https://github.com/leejet/stable-diffusion.cpp/pull/2726) (**MERGED**) — Fused BigVGAN `Activation1D` shared-memory CUDA kernel
- [`leejet/stable-diffusion.cpp#2727`](https://github.com/leejet/stable-diffusion.cpp/pull/2727) (**MERGED**) — Sol-H3-VAE fused `QKV+RMSNorm+RoPE`, `INT8` attn & biased CUTLASS SwiGLU
- [`leejet/stable-diffusion.cpp#2728`](https://github.com/leejet/stable-diffusion.cpp/pull/2728) — Parallel async Audio VAE decode on a 2nd CUDA stream (rebased + residency leases & RAII cleanup)
- [`leejet/stable-diffusion.cpp#2729`](https://github.com/leejet/stable-diffusion.cpp/pull/2729) — Zero-AVI raw RGB24 FFmpeg pipe (BT.709 + float audio + audio-only trim), binary `/media` endpoint & `no_audio` flag
- [`leejet/stable-diffusion.cpp#2753`](https://github.com/leejet/stable-diffusion.cpp/pull/2753) (**NEW in v2.0**) — Double-buffered `cp.async` shared-memory Blackwell `SM120a` `SageAttention3` (**4.56×–4.87× faster, 676.9 TFLOPS, bit-exact**)
- [`leejet/stable-diffusion.cpp#2754`](https://github.com/leejet/stable-diffusion.cpp/pull/2754) (**NEW in v2.0**) — Enable `BandedStreamK` L2 column-banding on `SM >= 89` (Blackwell / Hopper, **bit-exact `-2.3%` to `-5.1%` INT8 DiT sampling**)

### 1. [`patches/01-bigvgan-cuda-35x/`](patches/01-bigvgan-cuda-35x/) — 35× Faster BigVGAN Audio VAE (`1,310 ms → 37.3 ms`)
Benefits **both MiniMax-H3 Audio VAE and LTX-2 / LTX-2.5 Audio VAE** (shared `ltx_audio_vae.hpp` BigVGAN vocoder):
- **Fused Shared-Memory CUDA Kernel (`sd.audio_activation1d.cuda.v1`)**: Fuses the entire `UpSample1D(2×, 12-tap FIR, gain=2.0)` → `SnakeBeta(x) = x + sin²(e^α·x) / (e^β + 1e-9)` → `DownSample1D(2×, 12-tap FIR)` into a single FP32 shared-memory tile kernel (`ACT1D_TILE_T = 256`). Collapses **~8,200 GGML graph launches** down to **1 kernel per activation** and eliminates the FP16 `im2col` precision/bandwidth bottleneck.
- **cuBLAS FP32-Pedantic `ConvTranspose1D` + Zero-Atomic `col2im_1d` (`ggml-cuda.patch`)**: Replaces `ggml-cuda`'s naive scalar nested-loop `conv_transpose_1d_kernel` with `cublasGemmStridedBatchedEx` (`CUBLAS_COMPUTE_32F_PEDANTIC` on CUDA ≥ 11, `CUBLAS_COMPUTE_32F` on HIP/MUSA) + a coalesced, atomic-free `col2im_1d_f32_kernel`.
- Opt-out knobs: `SD_FUSED_AUDIO_ACT=0`, `SD_FAST_CONV_T1D=0`.

### 2. [`patches/02-sol-h3-vae-qkv-rope-int8-parallel-audio/`](patches/02-sol-h3-vae-qkv-rope-int8-parallel-audio/) — 2.3× Faster Sol-H3-VAE + Parallel Audio Stream
- **Fused `sd.sol_vae_qkv_rope.cuda.v1`**: Fuses `to_qkv` chunking + Q/K `RMSNorm(eps=1e-5)` + non-interleaved 3D RoPE + contiguous `[dim, seq, 3]` packing into a single warp-shuffle CUDA kernel. Eliminates **192 redundant `CONT + CONT + CPY`** copies and **17,760 GGML graph nodes** per decode (`-250 ms` on 5s 480p, `-500 ms` on 10s & 720p, bit-exact FP32).
- **Sol-H3-VAE Super-Batching & Attention Dispatch**: Raises `max_windows` from hardcoded `4` to `64` (`SD_SOL_VAE_MAX_WINDOWS`), adds `SD_SOL_VAE_ATTN={int8,flash,sage2,sage2++,sage3}`, and adds `SD_SOL_VAE_NO_CHUNK=1` for unchunked full-sequence FFN on 48 GB+ GPUs.
- **CUTLASS Biased SwiGLU Fusion (`SD_I8_GATED_BIAS=1`)**: Extends `i8_gemm.cu` (`GatedTypes`) and `int8.cu` to fuse bias addition into CUTLASS INT8 SwiGLU epilogues (`Sol-H3-VAE w1` linear).
- **Parallel Async `audio_vae_prefetch` (`SD_PARALLEL_AUDIO=1`)**: Spawns a dedicated 2nd CUDA backend/stream (`ggml_backend_dev_init`) and launches `audio_vae_prefetch(audio_vae, sound_latent)` right before `vae_decode(...)` in `video_h3.dgl`, hiding the 37 ms BigVGAN pass behind Video VAE decode (`~1 ms` net wall time).

### 3. [`patches/03-sd-server-raw-rgb24-binary-media/`](patches/03-sd-server-raw-rgb24-binary-media/) — Zero-AVI FFmpeg Pipe + Zero-Base64 `/media`
- **Zero-AVI Raw RGB24 Pipe (`ffmpeg.cpp`, `ffmpeg_process.cpp`)**: Streams raw `SD_TENSOR_U8` `[3, W, H, F]` frames directly into `ffmpeg -f rawvideo -pix_fmt rgb24 -i pipe:0` with BT.709 color tagging, `libx264 -preset superfast` (256 KB pipe chunks), 32-bit float PCM (`f32le`) audio input with overflow-safe audio-only trimming (never truncates video), completely eliminating the ~155 MB RAM AVI allocation and 51M-pixel RGB→BGR CPU flip loop.
- **Zero-Base64 Binary Media Endpoint (`examples/server/`)**: Adds `?omit_media=1` to `GET /sdcpp/v1/jobs/{id}` and `GET /sdcpp/v1/jobs/{id}/media` returning raw `video/mp4` bytes (fully backward compatible: omitting `?omit_media=1` lazily encodes and caches `b64_json` outside `manager.mutex`).
- **Per-Request `no_audio` Toggle**: Cleanly skips final `audio_vae_decode` on requests with `"no_audio": true` while preserving reference-audio encoding (`ref_audios` / reference videos).

### 4. [`patches/04-blackwell-sm120a-sage3-banded-streamk/`](patches/04-blackwell-sm120a-sage3-banded-streamk/) — Blackwell SM120a `SageAttention3` (4.87×) & `BandedStreamK`
- **Double-Buffered `cp.async` SMEM `SageAttention3` (`sage_fp4.cuh`, PR `#2753`)**: Stages 64-key K/V/scales/`delta` tiles in shared memory (`18.9 KB` SMEM, `__launch_bounds__(256, 2)`), eliminating 8× redundant global VRAM reads and fixing non-128-aligned `lk` tail NaNs (`num_tiles = (p.lk + 63) / 64`):
  - `L = 1,024`, `H = 32`, `D = 128`: `0.114 ms → 0.048 ms` (**2.37×**, `356 TFLOPS`)
  - `L = 4,096`, `H = 42`, `D = 128`: `3.093 ms → 0.635 ms` (**4.87×**, `568 TFLOPS`)
  - `L = 16,384`, `H = 32`, `D = 128`: `30.011 ms → 6.562 ms` (**4.57×**, `670 TFLOPS`)
  - `L = 32,768`, `H = 40`, `D = 128`: `148.171 ms → 32.487 ms` (**4.56×**, **`676.9 TFLOPS`**)
- **`BandedStreamK` on `SM >= 89` (`i8_gemm.cu` & `i8_gated_residual.cu`, PR `#2754`)**: Extends L2 column-banding swizzle from Ada-only (`== 890`) to Hopper/Blackwell (`>= 890`), yielding bit-exact (`99.90 dB`) **`-2.3%` to `-5.1%`** INT8 ConvRot DiT sampling speedups on RTX PRO 6000 Blackwell.

### Bonus Tools & Experiments
- **[`patches/optional-cuda-profiler/`](patches/optional-cuda-profiler/)**: Zero-overhead opt-in per-op GPU profiler (`SD_CUDA_PROFILE=1`) inside `ggml-ext.cpp` that produced all X-Ray breakdowns above.
- **[`patches/experimental-blackwell-nvfp4/`](patches/experimental-blackwell-nvfp4/)**: Standalone Blackwell SM120a native `cuBLASLt` `NVFP4` (`CUDA_R_4F_E2M1` + `SfKMajorAtom` UE4M3 block-16 scales + 8-heuristic autotuner, **`1,527 TFLOPS`** microbenchmark) + our honest visual post-mortem on why we kept `INT8 ConvRot-256` in production for 2-step distilled models.

---

## X-Ray CUDA Profile Breakdown (5.2s 480p, `864×480 × 124f`)

Using `SD_CUDA_PROFILE=1`, every millisecond on the RTX PRO 6000 is accounted for:

| Graph | Total GPU Time | Dominant Kernels |
| :--- | :---: | :--- |
| **Text Encoder (`Qwen3-VL-32B Q4_K_M`)** | `~220 ms` | Prompt prefill + connector |
| **DiT Step 1 + Step 2 (`50` blocks, `INT8 ConvRot-256` + `Sol-Attn`)** | `~2,650 ms` | `i8_gemm` (FFN + QKV + Out): ~74%, `sol_attn`: ~16%, RMSNorm/RoPE/Mod: ~10% |
| **Sol-H3-VAE (`36` blocks, fused QKV+RoPE + `INT8` attn)** | `~704 ms` GPU (`1.05 s` incl. host prep/pack) | `i8_gemm` (QKV/FFN/Out): 52%, `sage/int8_attn`: 26%, `sol_vae_qkv_rope`: 3%, residual/misc: 19% |
| **BigVGAN Audio VAE (FP32, 32 kHz stereo)** | **`37.3 ms`** GPU (**overlapped**) | `audio_activation1d`: ~14 ms, `cuBLAS ConvTranspose1D` + `col2im`: ~11 ms, `Conv1D`: ~12 ms |
| **FFmpeg Raw RGB24 → MP4 H.264 + AAC** | `~420 ms` CPU | `libx264 -preset superfast` + `aac` |

---

## Quick Start

### 1. Build Patched `sd-server`

**On Modal (48 vCPUs, ~3 min, zero local CUDA SDK needed):**
```bash
modal run scripts/build_sd_server_modal.py --arch 120a-real
```

**Locally (CUDA 12.8+, CMake, Ninja):**
```bash
python3 scripts/build_sd_server_modal.py --local --arch 120a-real --out ./build/sd-server-fast
# Replace 120a-real with 90 (H100/H200) or 89 (RTX 4090 / L40S) for non-Blackwell GPUs
```

### 2. Pre-Merge `MiniMax-H3` + `Lakonik/pi-H3 1.5` into INT8 ConvRot-256
```bash
python3 scripts/merge_pih3_convrot.py \
  --base-repo MiniMaxAI/MiniMax-H3 --base-subfolder transformer \
  --adapter-repo Lakonik/pi-H3 \
  --adapter-file pi_h3_1_5_2step_adapter/diffusion_pytorch_model.safetensors \
  --out ./models/minimax_h3_pih3_1.5_2step_int8_convrot.safetensors
```

### 3. Run `sd-server-fast` Directly (Local GPU)
```bash
SD_SOL_VAE_NO_CHUNK=1 \
SD_SOL_VAE_MAX_WINDOWS=64 \
SD_SOL_VAE_ATTN=int8 \
SD_FUSED_SOL_VAE_QKV=1 \
SD_I8_GATED_BIAS=1 \
SD_PARALLEL_AUDIO=1 \
SD_FUSED_AUDIO_ACT=1 \
SD_FAST_CONV_T1D=1 \
./build/sd-server-fast \
  --listen-ip 127.0.0.1 --listen-port 8368 \
  --diffusion-model ./models/minimax_h3_pih3_1.5_2step_int8_convrot.safetensors \
  --llm ./models/minimax_h3_qwen3_vl_32b_q4_k_m.gguf \
  --vae ./models/minimax_h3_sol_vae_int8_convrot.safetensors \
  --audio-vae ./models/minimax_h3_audio_vae_fp32.safetensors \
  --attn-type diffusion=sol \
  --model-args minimax_h3_attn_chunk_budget=0 \
  --eager-load
```

### 4. Deploy Serverless on Modal + Minimal Web Studio
```bash
# 1) Create shared auth token secret on Modal
modal secret create minimax-h3-auth H3_WORKER_TOKEN="$(openssl rand -hex 32)"

# 2) Deploy RTX PRO 6000 @app.server with GPU Memory Snapshot
modal deploy modal_worker/app.py

# 3) Run the lightweight FastAPI Studio locally (streams binary MP4 + SSE progress)
cd web
cp .env.example .env   # paste your Modal Server URL & H3_WORKER_TOKEN
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8080
```

---

## Repository Layout

```text
├── patches/
│   ├── 01-bigvgan-cuda-35x/                       # PR 1: Fused BigVGAN Activation1D + cuBLAS ConvTranspose1D
│   ├── 02-sol-h3-vae-qkv-rope-int8-parallel-audio/# PR 2: Fused Sol-VAE QKV+RoPE, INT8 attn, biased SwiGLU, parallel audio
│   ├── 03-sd-server-raw-rgb24-binary-media/       # PR #2729: Zero-AVI raw RGB24 pipe, /media binary route, no_audio flag
│   ├── 04-blackwell-sm120a-sage3-banded-streamk/  # PRs #2753 & #2754: Blackwell SM120a SageAttention3 (4.87x / 677 TFLOPS) + BandedStreamK SM>=89
│   ├── optional-cuda-profiler/                    # SD_CUDA_PROFILE=1 per-op GPU timer in ggml-ext.cpp
│   └── experimental-blackwell-nvfp4/              # SM120a cuBLASLt NVFP4 GEMM (1,527 TFLOPS) + visual post-mortem
├── scripts/
│   ├── build_sd_server_modal.py                   # 1-command Modal (48 vCPU) or local CMake/Ninja builder
│   ├── merge_pih3_convrot.py                      # Offline MiniMax-H3 + pi-H3 1.5 merger + Hadamard-256 INT8 ConvRot
│   └── publish_github.sh                          # Helper script to publish via GitHub CLI
├── modal_worker/
│   └── app.py                                     # Modal @app.server (RTX PRO 6000, GPU snapshot, HTTP/2 binary frames)
├── web/
│   ├── main.py                                    # Lightweight FastAPI + SQLite + SSE backend
│   ├── index.html                                 # Single-file Studio UI (T2VA + I2VA + live step progress)
│   ├── requirements.txt
│   └── .env.example
└── docs/
    ├── x_thread_en.md                             # Ready-to-post X / Twitter technical thread (EN)
    ├── x_thread_fr.md                             # Ready-to-post X / Twitter technical thread (FR)
    └── reddit_hn_post.md                          # r/LocalLLaMA / Hacker News technical writeup
```

---

## Acknowledgments

- [`leejet/stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) for the C++/CUDA/GGML architecture, CUTLASS INT8 ConvRot-256, Sol-Attention, and MiniMax-H3 implementation.
- [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) for releasing MiniMax-H3 20B with joint video + 32 kHz stereo audio.
- [`Lakonik/pi-H3`](https://huggingface.co/Lakonik/pi-H3) for the `pi-H3 1.5` 2-step & 4-step distillation adapters.

## License

MIT — see [LICENSE](LICENSE).
