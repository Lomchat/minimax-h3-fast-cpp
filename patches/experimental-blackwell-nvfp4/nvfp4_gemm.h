#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include "ggml.h"

namespace sd_nvfp4 {

bool eligible(int64_t rows, int64_t n, int64_t k, bool is_swiglu, bool is_gated_residual, const char* weight_name);
size_t workspace_bytes(int64_t rows, int64_t n, int64_t k);
bool prewarm(const int8_t* w, int64_t rows, int64_t n, int64_t k);

ggml_status run_i8(
    const int8_t* x,
    const int8_t* w,
    const float* xs,
    const float* ws,
    const float* bias,
    float* out,
    int64_t rows,
    int64_t n,
    int64_t k,
    int64_t out_stride,
    bool swiglu,
    void* scratch,
    cudaStream_t stream);

ggml_status run_gated_residual(
    const int8_t* x,
    const int8_t* w,
    const float* xs,
    const float* ws,
    const float* bias,
    const float* gate,
    const int32_t* indices,
    int64_t gate_stride,
    const float* residual,
    float scale,
    float* out,
    int64_t rows,
    int64_t n,
    int64_t k,
    void* scratch,
    cudaStream_t stream);

}  // namespace sd_nvfp4
