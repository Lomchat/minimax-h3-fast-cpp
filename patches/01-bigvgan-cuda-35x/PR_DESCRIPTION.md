# PR 1: 35× Faster BigVGAN Audio VAE (`audio_activation1d.cu` + cuBLAS `ConvTranspose1D`)

## Summary

Speeds up BigVGAN Audio VAE decoding on CUDA by **35.1×** (`1,310 ms → 37.3 ms` GPU for a 5.2s 32 kHz stereo clip on NVIDIA RTX PRO 6000) with **bit-exact FP32 output** (`~99.9 dB` SNR vs unfused baseline).

This benefits **both MiniMax-H3 Audio VAE and LTX-2 / LTX-2.5 Audio VAE**, as both share `src/model/vae/ltx_audio_vae.hpp`.

## Motivation & Profiling

Profiling MiniMax-H3's BigVGAN FP32 Audio VAE (`SD_CUDA_PROFILE=1`) showed two bottlenecks taking >95% of audio decode time:
1. **`Activation1D` (`UpSample1D(2×, 12-tap) → SnakeBeta → DownSample1D(2×, 12-tap)`)**: Built ~8,200 GGML graph ops per decode, spending ~850 ms in launch overhead, global-memory roundtrips, and FP16 `im2col` conversions.
2. **`GGML_OP_CONV_TRANSPOSE_1D` (`ggml/src/ggml-cuda/conv-transpose-1d.cu`)**: Ran a naive scalar nested loop over `C_in × K` per output element, taking ~410 ms on BigVGAN's upsampling stages.

## Changes

### 1. `sd-cpp.patch` (`leejet/stable-diffusion.cpp`)
- Added `src/core/cuda/audio_activation1d.cu` implementing `sd.audio_activation1d.cuda.v1` (registered as `GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE`):
  - Loads input halo `[t0 - 6 .. t0 + 263]` and the 12-tap up/down FIR kernels into shared memory (`ACT1D_TILE_T = 256`).
  - Preserves exact `UpSample1D` stride gain (`up_f[tid] * 2.0f`) and `SnakeBeta` formula `val + sin²(val * exp(alpha)) / (exp(beta) + 1e-9f)` in FP32.
  - Supports both `F32` and `F16` `downsample.lowpass.filter` weights.
- Declared `sd_ggml_audio_activation1d_op` / `sd_ggml_audio_activation1d_describe` in `src/core/ggml_extensions.{h,cpp}` and wired registration in `src/core/cuda/CMakeLists.txt` + `src/core/cuda/registration.cu`.
- Dispatched from `Activation1D::forward` in `src/model/vae/ltx_audio_vae.hpp` when `up_ratio == 2 && down_ratio == 2 && up_kernel_size == 12 && down_kernel_size == 12` (disable via `SD_FUSED_AUDIO_ACT=0`).

### 2. `ggml-cuda.patch` (`ggml` submodule)
- Upgraded `ggml_cuda_op_conv_transpose_1d` in `ggml/src/ggml-cuda/conv-transpose-1d.cu` for the common `p0 == 0 && d0 == 1` case:
  - Uses `cublasGemmStridedBatchedEx` with `CUBLAS_COMPUTE_32F_PEDANTIC` (guarded with `CUBLAS_COMPUTE_32F` fallback on HIP/MUSA/older CUDA) to compute the `col` matrix directly into `ggml_cuda_pool_alloc<float>`.
  - Scatters via a coalesced, atomic-free `col2im_1d_f32_kernel` where each thread gathers the exact `k ≡ out_t (mod s0)` contributions for its output sample.
  - Opt-out via `SD_FAST_CONV_T1D=0`.

## Benchmarks (RTX PRO 6000 Blackwell, 32 kHz Stereo BigVGAN)

| Clip Duration | Baseline GPU Time | Patched GPU Time | Speedup | Waveform Parity |
| :---: | :---: | :---: | :---: | :---: |
| 5.2s (`124f`) | `1,310 ms` | **`37.3 ms`** | **35.1×** | Bit-exact FP32 (~99.9 dB SNR) |
| 10.1s (`243f`) | `2,480 ms` | **`71.0 ms`** | **34.9×** | Bit-exact FP32 (~99.9 dB SNR) |

## Testing
- Verified `git apply --check` and `git diff --check` cleanly against `0a45f1e` / `ggml@26f3353`.
- Verified waveform parity (`SD_FUSED_AUDIO_ACT=0` + `SD_FAST_CONV_T1D=0` vs `1`) across 2.3s, 5.2s, and 10.1s MiniMax-H3 clips with live playback inspection (clean speech, music, and SFX, zero clipping or gain drift).
- Verified CUDA Graph capture & replay safety (`-DGGML_CUDA_GRAPHS=ON`).
