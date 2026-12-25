# Reddit (r/LocalLLaMA) / Hacker News Technical Launch Post

## Suggested Title
**I wrote 3 CUDA/C++ patches for stable-diffusion.cpp to run MiniMax-H3 20B (Video + 32 kHz Audio) in 4.05s GPU (5s 480p) / 8.71s GPU (10s 480p, sub-realtime) on a single RTX PRO 6000 (~$0.005/video)**

---

## Body

Hi everyone,

Over the past few days I profiled `leejet/stable-diffusion.cpp` running **MiniMax-H3 20B** (full 50-block DiT + `Lakonik/pi-H3 1.5` 2-step adapter + `Sol-H3-VAE` + `BigVGAN` 32 kHz stereo audio + `Qwen3-VL-32B Q4_K_M`) on a single serverless **NVIDIA RTX PRO 6000 Blackwell (96 GB)** — zero ComfyUI, zero PyTorch at runtime.

First, full credit where it's due: `Lakonik/pi-H3 1.5` makes 2-step generation possible (they published `3.81s` on a B200 in PyTorch), and `leejet/stable-diffusion.cpp` already had impressive CUTLASS `INT8 ConvRot-256` and `Sol-Attention` kernels.

Once DiT sampling was down to 2 steps, **non-DiT overhead (Audio VAE + Video VAE + AVI/FFmpeg/Base64 glue) became >60% of wall time**. So I added an opt-in per-op GPU profiler (`SD_CUDA_PROFILE=1`) to `ggml-ext.cpp` and attacked every remaining bottleneck with 3 clean, orthogonal C++/CUDA patches:

### 1. 35.1× Faster BigVGAN Audio VAE (`1,310 ms → 37.3 ms` GPU, bit-exact FP32)
*(Bonus: also accelerates **LTX-2 / LTX-2.5 Audio VAE** since they share `ltx_audio_vae.hpp`!)*
- Fused `UpSample1D(2×, 12-tap FIR, gain=2.0) → SnakeBeta → DownSample1D(2×, 12-tap FIR)` into a single FP32 shared-memory CUDA kernel (`sd.audio_activation1d.cuda.v1`), collapsing ~8,200 GGML graph launches into 1 kernel per layer.
- Replaced `ggml-cuda`'s naive scalar nested-loop `conv-transpose-1d.cu` with `cublasGemmStridedBatchedEx` (`CUBLAS_COMPUTE_32F_PEDANTIC`) + an atomic-free coalesced `col2im_1d_f32_kernel`.

### 2. 2.3× Faster Sol-H3-VAE (`2.39s → 1.05s` on 5s 480p, `4.56s → 2.08s` on 10s) + Parallel Audio Stream
- Wrote `sd.sol_vae_qkv_rope.cuda.v1`, a single warp-shuffle CUDA kernel fusing QKV chunking + Q/K RMSNorm + non-interleaved RoPE + contiguous `[dim, seq, 3]` packing — deleting **17,760 GGML graph nodes** and **192 redundant `CONT+CONT+CPY` copies**.
- Raised Sol-VAE `max_windows` from hardcoded `4` to `64`, added `SD_SOL_VAE_ATTN=int8` (`39.6–42.0 dB` PSNR vs FP16 FlashAttn), unchunked FFN (`SD_SOL_VAE_NO_CHUNK=1`), and CUTLASS biased SwiGLU fusion (`i8_gemm.cu`).
- Added `audio_vae_prefetch` on a dedicated 2nd CUDA stream (`ggml_backend_dev_init`), overlapping the 37 ms BigVGAN pass behind Video VAE decode (`~1 ms` net wall time).

### 3. Zero-AVI Raw RGB24 FFmpeg Pipe + Zero-Base64 `/media` Endpoint (`-400 to -800 ms`)
- Streams raw `SD_TENSOR_U8` `rgb24` frames directly to `ffmpeg -f rawvideo -pix_fmt rgb24 -i pipe:0` (`libx264 -preset superfast`), killing the ~155 MB intermediate AVI buffer and 51M-pixel RGB→BGR CPU loop.
- Added `?omit_media=1` + raw binary `GET /sdcpp/v1/jobs/{id}/media` (fully backward-compatible with legacy `b64_json` callers) + per-request `no_audio`.

### Final Warm Numbers on RTX PRO 6000 (96 GB, ~$0.00105/s serverless)
- **2.3s 480p + audio**: `1.80s` GPU / `2.15s` server wall (~$0.002)
- **5.2s 480p + audio**: `4.05s` GPU / `4.55s` server wall (~$0.005)
- **5.2s 480p I2VA + audio**: `4.68s` GPU / `5.13s` server wall (~$0.005)
- **10.1s 480p + audio**: `8.71s` GPU / `9.41s` server wall (~$0.010 — faster than real-time)
- **5.2s Native 720p (`1280×704`) + audio**: `9.48s` GPU / `10.12s` server wall (~$0.011)

### Honest Post-Mortem on Blackwell SM120a NVFP4
I also implemented a native `cuBLASLt` SM120a **NVFP4** (`CUDA_R_4F_E2M1` + `SfKMajorAtom` UE4M3 block-16 scales + 8-heuristic autotuner) engine on top of INT8 ConvRot weights. It hit **`1,527 TFLOPS`** in microbenchmarks (`1.82×` over INT8's `841 TFLOPS`), **but I deliberately left it disabled (`SD_CUDA_NVFP4=0`) in production**:
1. Without a register-fused CUTLASS 4.x `blockscaled` EVT epilogue, writing BF16 out of `cuBLASLt` for a separate SwiGLU/gated-residual pass costs ~885 MB of HBM traffic per step, trimming real E2E savings down to `-0.26s` on a 5s clip.
2. On 2-step distilled `pi-H3 1.5`, even FFN-only NVFP4 added subtle fine grain (+12% MP4 bitrate) visible on side-by-side 720p frames.

I'm including the full SM120a NVFP4 code and post-mortem in the repo in case anyone wants to wire it into CUTLASS 4.x fused epilogues or test it on 20–30 step models.

**Repo (MIT)**: `https://github.com/Lomchat/minimax-h3-fast-cpp`
Contains all 3 verified conflict-free patches, the offline Hadamard-256 `INT8 ConvRot` pre-merger (with the `[value,gate] → [gate,value]` fc1 swap!), the Modal serverless builder & GPU snapshot worker, and a lightweight FastAPI UI. Happy to answer any CUDA / `ggml` / `stable-diffusion.cpp` questions!
