# Patch 04 — Blackwell SM120a `SageAttention3` (`cp.async` SMEM, 4.87×) + `BandedStreamK` (`SM >= 89`)

Two minimal, zero-dependency CUDA patches targeting NVIDIA Blackwell (`SM120a` / RTX PRO 6000 / RTX 5090) and Hopper (`SM90`), submitted upstream to `leejet/stable-diffusion.cpp`:

- **PR [`#2753`](https://github.com/leejet/stable-diffusion.cpp/pull/2753)** (`sage3-smem-sm120a.patch`) — Double-buffered `cp.async.cg.shared.global` shared-memory Blackwell `SM120a` `fp4_attention` kernel (`src/core/cuda/sage_fp4.cuh`, 1 file):
  - Stages 64-key K/V/scales/`delta` tiles in double-buffered SMEM (`18.9 KB` for `D=128`, `__launch_bounds__(256, 2)`), eliminating 8× redundant global VRAM reads across the 8 warps and halving `scores` register pressure.
  - Fixes non-128-aligned `lk` tail padding (`num_tiles = (p.lk + 63) / 64` + NaN-safe `rescale` guard) and 64-bit tile/delta indexing.
  - **Benchmarks (RTX PRO 6000 Blackwell, CUDA 12.8 `120a-real`)**:
    - `L = 1,024`, `H = 32`, `D = 128`: `0.114 ms → 0.048 ms` (**2.37×**, `356 TFLOPS`)
    - `L = 4,096`, `H = 42`, `D = 128`: `3.093 ms → 0.635 ms` (**4.87×**, `568 TFLOPS`)
    - `L = 16,384`, `H = 32`, `D = 128`: `30.011 ms → 6.562 ms` (**4.57×**, `670 TFLOPS`)
    - `L = 32,768`, `H = 40`, `D = 128`: `148.171 ms → 32.487 ms` (**4.56×**, **`676.9 TFLOPS`**)
  - Verified bit-exact (`max_diff = 0.000e+00`, `nans = 0`) vs direct-GMEM 64-key reference across aligned and non-128-aligned shapes (`D=64` & `D=128`).

- **PR [`#2754`](https://github.com/leejet/stable-diffusion.cpp/pull/2754)** (`banded-streamk-sm120.patch`) — Enable `BandedStreamK` L2 column-banding swizzle on `SM >= 89` (`i8_gemm.cu` & `i8_gated_residual.cu`, 2 lines):
  - Extends `__CUDA_ARCH__ == 890` to `__CUDA_ARCH__ >= 890` so Hopper and Blackwell GPUs with large L2 caches (50–128 MB) reuse INT8 weight tiles across row tiles.
  - Bit-exact (`99.90 dB` PSNR) **`-2.3%` to `-5.1%`** DiT sampling speedup on INT8 ConvRot-256 diffusion models on RTX PRO 6000 Blackwell.

## Applying on `leejet/stable-diffusion.cpp` (`master >= 75c49f85`)

```bash
git apply patches/04-blackwell-sm120a-sage3-banded-streamk/sage3-smem-sm120a.patch
git apply patches/04-blackwell-sm120a-sage3-banded-streamk/banded-streamk-sm120.patch
```
