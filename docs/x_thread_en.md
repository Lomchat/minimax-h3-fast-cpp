# X / Twitter Launch Thread (English)

> Tip: Attach a short 5s generated 720p or 480p MP4 clip (with audio!) to Tweet 1, and a clean screenshot of the benchmark table to Tweet 2. Replace `https://github.com/Lomchat/minimax-h3-fast-cpp` once published.

---

### Tweet 1 (Hook + Concrete Numbers)
I pushed MiniMax-H3 20B (video + 32 kHz stereo audio) down to **4.05s GPU** for a 5.2s 480p clip — and **8.71s GPU** for a 10.1s clip (faster than real-time) — on a single RTX PRO 6000 Blackwell.

No ComfyUI. No PyTorch at inference. Pure C++/CUDA `stable-diffusion.cpp`.
Cost: **~$0.005 per video** serverless.

Open-sourcing all 3 CUDA/C++ patches + benchmark breakdown 🧵👇

---

### Tweet 2 (Honest Credit + Benchmarks)
First, huge credit to @Lakonik (`pi-H3 1.5` 2-step distillation — they already hit 3.81s on a B200 in PyTorch!) and `leejet/stable-diffusion.cpp` (CUTLASS INT8 ConvRot-256 + Sol-Attention).

Here's what a single RTX PRO 6000 (96 GB, ~$0.001/s) does after our C++/CUDA patches (warm):
- 2.3s 480p + audio: **1.80s GPU** (~$0.002)
- 5.2s 480p + audio: **4.05s GPU** / 4.55s wall (~$0.005)
- 5.2s I2VA + audio: **4.68s GPU** (~$0.005)
- 10.1s 480p + audio: **8.71s GPU** / 9.41s wall (~$0.010)
- 5.2s Native 720p + audio: **9.48s GPU** (~$0.011)

---

### Tweet 3 (Patch 1 — The 35× BigVGAN Audio VAE Win)
Step 1: We wrote an opt-in per-op GPU profiler (`SD_CUDA_PROFILE=1`) inside `ggml-ext.cpp` and immediately found a monster bottleneck:

BigVGAN FP32 Audio VAE was taking **1,310 ms** for 5s of audio!
Why? ~8,200 tiny GGML launches for `Up2 + SnakeBeta + Down2` + a naive scalar CUDA loop in `conv-transpose-1d.cu`.

Fix (PR #1):
- Single shared-memory FP32 CUDA kernel `sd.audio_activation1d.cuda.v1`
- cuBLAS FP32-pedantic `ConvTranspose1D` + atomic-free `col2im_1d`

Result: **1,310 ms → 37.3 ms (35.1× faster)**, bit-exact FP32! Also speeds up LTX-2 / LTX-2.5 Audio VAE.

---

### Tweet 4 (Patch 2 — 2.3× Faster Sol-H3-VAE + Parallel Audio)
Step 2: Next bottleneck was Sol-H3-VAE video decoding (**2.39s** on 5s 480p, **4.56s** on 10s).

Fix (PR #2):
- Fused warp-shuffle CUDA kernel `sd.sol_vae_qkv_rope.cuda.v1` (QKV split + RMSNorm + RoPE in 1 pass → deletes **17,760 graph nodes** & 192 redundant `CONT+CONT+CPY` copies!)
- Window super-batching (`max_windows=64`), `SD_SOL_VAE_ATTN=int8` (39.6–42 dB PSNR), unchunked FFN, biased CUTLASS SwiGLU fusion
- Dedicated 2nd CUDA stream (`audio_vae_prefetch`) running the 37 ms BigVGAN in parallel with Video VAE

Result: Video+Audio decode dropped from **3.70s → 1.05s** (5s) and **7.0s → 2.08s** (10s).

---

### Tweet 5 (Patch 3 — Zero-AVI FFmpeg Pipe & Zero-Base64 HTTP)
Step 3: Even after GPU was blazing fast, CPU/HTTP glue was still wasting 400–800 ms:
- `sd-server` allocated a ~155 MB intermediate AVI buffer + ran a 51M-pixel RGB→BGR flip loop
- Then base64-encoded the MP4 inside a giant JSON polling response

Fix (PR #3):
- Direct raw `rgb24` pipe into `ffmpeg` (`libx264 -preset superfast`) + tiny temp WAV
- `?omit_media=1` + raw binary `GET /sdcpp/v1/jobs/{id}/media`
- Per-request `no_audio` toggle

---

### Tweet 6 (Bonus: Blackwell SM120a NVFP4 Post-Mortem)
We ALSO built a native Blackwell SM120a `cuBLASLt` **NVFP4** (`E2M1` + `SfKMajorAtom` UE4M3 scales + 8-heuristic autotuner) engine on top of INT8 ConvRot weights.

Raw GEMM hit **1,527 TFLOPS** (1.82× over INT8's 841 TFLOPS)!
...so why did we turn it OFF in prod?

1. Unfused BF16 SwiGLU epilogue HBM roundtrip (~885 MB/step) ate most of the win (only -0.26s on 5s)
2. On 2-step distillation, NVFP4 added subtle grain (+12% MP4 bitrate)

Full SM120a NVFP4 code + post-mortem are in the repo for anyone building a CUTLASS 4.x register-fused epilogue!

---

### Tweet 7 (Repo + Upstream PRs)
Everything is MIT-licensed and ready to reproduce:
- 3 clean, conflict-free `stable-diffusion.cpp` + `ggml` patches
- Offline `MiniMax-H3 + pi-H3 1.5` Hadamard-256 `INT8 ConvRot` pre-merger (with the critical `[value,gate]↔[gate,value]` fc1 swap!)
- Modal `@app.server` RTX PRO 6000 template w/ GPU Memory Snapshot + minimal FastAPI Studio UI

Repo: https://github.com/Lomchat/minimax-h3-fast-cpp
Upstream PRs are live: `leejet/ggml#31` & `leejet/stable-diffusion.cpp#2726`–`#2729`!
