# PR 2: 2.3× Faster Sol-H3-VAE (Fused QKV+RMSNorm+RoPE, INT8 Attn, Biased CUTLASS SwiGLU) + Parallel Async Audio VAE

## Summary

Cuts MiniMax-H3's Video+Audio decoding latency by **2.3×** (`2.39 s → 1.05 s` on 5.2s 480p, `4.56 s → 2.08 s` on 10.1s 480p, `3.91 s → 2.10 s` on 5.2s 720p) on RTX PRO 6000 Blackwell, while hiding BigVGAN audio decoding behind video VAE decoding on a dedicated 2nd CUDA stream (`~1 ms` net audio wall overhead).

## Changes (`sd-cpp.patch`)

1. **Fused Sol-H3-VAE QKV Split + Q/K RMSNorm + Non-Interleaved RoPE (`src/core/cuda/sol_vae_qkv_rope.cu`)**
   - Registers `sd.sol_vae_qkv_rope.cuda.v1` (`CAPTURE_SAFE | REPLAY_REUSABLE`).
   - Replaces 192× unfused `chunk + rms_norm(q,k) + rope(q,k) + permute + cont(q,k,v)` sequences in `minimax_h3_vae.hpp` with a single warp-shuffle CUDA kernel writing contiguous `[dim, seq, 3]`.
   - Eliminates **17,760 GGML graph nodes** and **192 `CONT+CONT+CPY` copies** per decode (`-250 ms` @ 5s 480p, `-500 ms` @ 10s / 720p), bit-exact FP32 (`SD_FUSED_SOL_VAE_QKV=0` to disable).
2. **Sol-H3-VAE Window Super-Batching, Attention Dispatch & Unchunked FFN (`minimax_h3_sol_attention.hpp`, `minimax_h3_vae.hpp`)**
   - Makes `max_windows` configurable via `SD_SOL_VAE_MAX_WINDOWS` (default `64` vs hardcoded `4`), dramatically reducing attention kernel launch count on GPU.
   - Adds `SD_SOL_VAE_ATTN={int8,flash,sage2,sage2++,sage3}` to run Sol-H3-VAE window attention in INT8 (`39.6–42.0 dB` PSNR vs FP16 FlashAttention, visually indistinguishable).
   - Adds `SD_SOL_VAE_NO_CHUNK=1` to disable per-frame FFN chunking on high-VRAM GPUs (bit-exact `99.9 dB` PSNR).
3. **CUTLASS Biased INT8 SwiGLU Fusion (`i8_gemm.cu`, `int8.cu`)**
   - Extends `GatedTypes` in `i8_gemm.cu` to support `kBias = !Split`, pairing bias halves alongside weight scales via `pair_scales` in scratch space.
   - Allows `int8.cu` to fuse `i8_matmul(with bias) + GGML_OP_GLU(SWIGLU)` directly into CUTLASS (`SD_I8_GATED_BIAS`, default `1`), covering Sol-H3-VAE's biased `w1` MLP projections.
4. **Parallel Async `audio_vae_prefetch` (`audio_vae.hpp`, `minimax_h3_audio_vae.hpp`, `dgl/`, `video_h3.dgl`)**
   - Adds `AudioVAERunner::start_async_decode` using a dedicated 2nd CUDA backend/stream (`ggml_backend_dev_init`) and separate `ggml_gallocr_t` once all audio weights are verified GPU-resident.
   - Exposes DGL op `audio_vae_prefetch(audio_vae, sound_latent)` and invokes it right before `vae_decode(...)` in `src/api/templates/video_h3.dgl`, then awaits the future in `audio_vae_decode` (`SD_PARALLEL_AUDIO=0` to disable).

## Benchmarks (RTX PRO 6000 Blackwell)

| Workload | Baseline Video VAE | Patched Video VAE | Speedup |
| :--- | :---: | :---: | :---: |
| 5.2s `864×480` (`124f`) | `2.39 s` | **`1.05 s`** (`704 ms` GPU graph) | **2.28×** |
| 10.1s `864×480` (`243f`) | `4.56 s` | **`2.08 s`** | **2.19×** |
| 5.2s `1280×704` (`124f`) | `3.91 s` | **`2.10 s`** | **1.86×** |

## Testing
- Verified `git apply --check` and `git diff --check` cleanly against `0a45f1e` (standalone and stacked with PR 1 & PR 3).
- Measured PSNR across 480p and 720p test scenes (`SD_FUSED_SOL_VAE_QKV=1` bit-exact; `SD_SOL_VAE_NO_CHUNK=1` 99.9 dB; `SD_SOL_VAE_ATTN=int8` 39.6–42.0 dB) and visually inspected side-by-side extracted frames.
- Verified clean fallback to synchronous `audio_vae_decode` whenever `SD_PARALLEL_AUDIO=0`, non-CUDA backends, or host-offloaded weights are used.
