# Experimental: Native Blackwell SM120a `cuBLASLt` NVFP4 GEMM Engine (Post-Mortem)

This directory contains our standalone Blackwell SM120a (`RTX PRO 6000` / `RTX 5090`) native **NVFP4 (`CUDA_R_4F_E2M1` + block-16 `UE4M3` swizzled scales)** GEMM engine (`nvfp4_gemm.h` & `nvfp4_gemm.cu`), along with an **honest engineering post-mortem** explaining why we kept `INT8 ConvRot-256` enabled (`SD_CUDA_NVFP4=0`) in production for 2-step `pi-H3 1.5`.

## What We Built

- **Zero new checkpoint format**: Lazily quantizes loaded `INT8 ConvRot-256` weights once at `prepare()` time into packed `CUDA_R_4F_E2M1` + exact Blackwell `SfKMajorAtom` (`cutlass/detail/sm100_blockscaled_layout.hpp`) swizzled `UE4M3` block-16 scale factors — 100% CUDA Graph capture-safe.
- **Fast on-the-fly activation quantization (`int8_raw_to_nvfp4_kernel`)**: Converts per-row `int8 [-127..127]` activations directly to `NVFP4` + swizzled `UE4M3` scales (`amax / 6.0f ∈ [0, 21.17]`, zero subnormals, zero global reduction, inline tail-row zeroing with zero `cudaMemsetAsync`) in **`38 µs`** for `K=5376`.
- **8-Heuristic Autotuner + Cached Layouts**: Benchmarks up to 8 `cublasLtMatmulAlgoGetHeuristic` candidates once per `(m_pad, n, k)` shape (with `m_pad` aligned to 128) and caches `cublasLtMatrixLayout_t` + thread-local `cublasLtMatmulDesc_t`.
- **Vectorized 128-bit Epilogues**: `epilogue_mat_vec4`, `epilogue_swiglu_vec8`, and `epilogue_gated_res_vec8` consuming `cuBLASLt`'s BF16 output with per-row/per-col dequantization, optional bias, SwiGLU, and indexed AdaLN gated residuals.

## Microbenchmark vs Real End-to-End Numbers (RTX PRO 6000 SM120a)

| Metric | CUTLASS `INT8 ConvRot-256` | Native `cuBLASLt NVFP4` | Ratio |
| :--- | :---: | :---: | :---: |
| **Isolated GEMM Throughput** (`M=12k, N=28672, K=5376`) | `841 TFLOPS` | **`1,527 TFLOPS`** | **1.82×** |
| **GEMM Numerical Cosine Similarity** | `1.0000` (ref) | `0.9910` | — |
| **5.2s 480p Full Video Wall** (FFN-only NVFP4) | `4.55 s` | `4.29 s` | **`-0.26 s` (-5.7%)** |
| **10.1s 480p / 5.2s 720p Full Video Wall** (FFN-only NVFP4) | `9.41 s` / `10.12 s` | `8.96 s` / `9.67 s` | **`-0.45 s` (-4.5%)** |

## Why We Kept `SD_CUDA_NVFP4=0` in Production (Two Hard Lessons)

1. **Unfused Epilogue HBM Tax**: `cuBLASLt` NVFP4 cannot directly fuse `SwiGLU` or `indexed AdaLN gated residual` into its TensorCore epilogue, forcing an intermediate `BF16` HBM write + read (~885 MB across 50 FFN layers per step). That HBM roundtrip eats more than half of the raw `1.82×` TensorCore GEMM win — leaving only `-0.26 s` on a 5s 480p clip. (To capture the full `1.8×`, one must write a native **CUTLASS 4.x SM120a `blockscaled` EVT epilogue** fusing SwiGLU + gated residual directly in registers!)
2. **2-Step Distillation Sensitivity**: Side-by-side visual inspection of identical-seed 480p and 720p frames showed that even restricting NVFP4 to FFN layers only (`mode=2`) increased output MP4 bitrate by **+12%** (classic high-frequency quantization grain) and softened fine details (fur, feathers, reflections) on 2-step distilled `pi-H3 1.5`, where there are only 2 denoising evaluations to absorb quantization error.

For multi-step (8–30 step) inference or with a true register-fused CUTLASS SM120a blockscaled epilogue, NVFP4 is a much stronger trade-off — so we are sharing the clean working SM120a `SfKMajorAtom` swizzle + `cuBLASLt` implementation here as a reference for anyone pushing Blackwell FP4 further!
