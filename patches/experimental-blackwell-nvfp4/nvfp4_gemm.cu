#include "nvfp4_gemm.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

namespace sd_nvfp4 {

namespace {

static int nvfp4_mode() {
    static const int mode = [] {
        const char* v = std::getenv("SD_CUDA_NVFP4");
        return v ? std::atoi(v) : 0;
    }();
    return mode;
}

static bool nvfp4_keep_edges() {
    static const bool keep = [] {
        const char* v = std::getenv("SD_NVFP4_KEEP_EDGES");
        return v ? (std::atoi(v) != 0) : false;
    }();
    return keep;
}

static bool is_sm120_device() {
    static const bool ok = [] {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess)
            return false;
        cudaDeviceProp p = {};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess)
            return false;
        return p.major >= 12;
    }();
    return ok;
}

static inline int64_t pad_m(int64_t rows) {
    return ((rows + 127) / 128) * 128;
}

static inline size_t align256(size_t x) {
    return (x + 255) & ~size_t(255);
}

static inline size_t sf_buffer_bytes(int64_t rows, int64_t k) {
    const int64_t padded_rows = ((rows + 127) / 128) * 128;
    const int64_t num_k_tiles = ((k / 16) + 3) / 4;
    return size_t(padded_rows / 128) * size_t(num_k_tiles) * 512;
}

// Exact Blackwell SfKMajorAtom (cutlass/detail/sm100_blockscaled_layout.hpp)
static __device__ __forceinline__ size_t sf_offset_sm120(int row, int kb, int num_k_tiles) {
    const int tile_m  = row >> 7;
    const int local_m = row & 127;
    const int m_hi    = local_m >> 5;
    const int m_lo    = local_m & 31;
    const int tile_k  = kb >> 2;
    const int k_lo    = kb & 3;
    return ((size_t)tile_m * num_k_tiles + tile_k) * 512 + m_lo * 16 + m_hi * 4 + k_lo;
}

// Quantize raw int8 [-127..127] directly -> NVFP4 e2m1 + swizzled UE4M3 block-16 scales.
// Also zeros padded tail rows [rows .. m_pad) in-place -> zero cudaMemsetAsync per call.
static __global__ void int8_raw_to_nvfp4_kernel(
    const int8_t* __restrict__ src,
    uint32_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_sf,
    int rows,
    int m_pad,
    int K,
    int num_k_tiles) {
    const int row = blockIdx.y;
    const int kb  = blockIdx.x * blockDim.x + threadIdx.x;
    const int nkb = K >> 4;
    if (row >= m_pad || kb >= nkb)
        return;

    uint32_t* out32 = dst_fp4 + (size_t)row * (K >> 3) + (size_t)kb * 2;
    if (row >= rows) {
        dst_sf[sf_offset_sm120(row, kb, num_k_tiles)] = 0;
        out32[0]                                      = 0;
        out32[1]                                      = 0;
        return;
    }

    const int4 raw4  = reinterpret_cast<const int4*>(src + (size_t)row * K)[kb];
    const int8_t* v8 = reinterpret_cast<const int8_t*>(&raw4);

    int max_i = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int a = abs((int)v8[i]);
        if (a > max_i)
            max_i = a;
    }

    const float sc          = float(max_i) * (1.0f / 6.0f);
    const __nv_fp8_e4m3 sf8 = __nv_fp8_e4m3(sc);
    const float sc_q        = float(sf8);
    const float inv_sc      = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;

    dst_sf[sf_offset_sm120(row, kb, num_k_tiles)] = *reinterpret_cast<const uint8_t*>(&sf8);

    const auto p0 = __nv_fp4x4_e2m1(make_float4(v8[0] * inv_sc, v8[1] * inv_sc, v8[2] * inv_sc, v8[3] * inv_sc));
    const auto p1 = __nv_fp4x4_e2m1(make_float4(v8[4] * inv_sc, v8[5] * inv_sc, v8[6] * inv_sc, v8[7] * inv_sc));
    const auto p2 = __nv_fp4x4_e2m1(make_float4(v8[8] * inv_sc, v8[9] * inv_sc, v8[10] * inv_sc, v8[11] * inv_sc));
    const auto p3 = __nv_fp4x4_e2m1(make_float4(v8[12] * inv_sc, v8[13] * inv_sc, v8[14] * inv_sc, v8[15] * inv_sc));

    out32[0] = uint32_t(p0.__x) | (uint32_t(p1.__x) << 16);
    out32[1] = uint32_t(p2.__x) | (uint32_t(p3.__x) << 16);
}

// Vectorized 128-bit epilogue: out[r, c] = bf16[r, c] * xs[r] * ws[c] + bias[c]
static __global__ void epilogue_mat_vec4(
    const __nv_bfloat16* __restrict__ raw,
    const float* __restrict__ xs,
    const float* __restrict__ ws,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int rows,
    int n4,
    int out_stride4) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int r  = blockIdx.y;
    if (c4 >= n4 || r >= rows)
        return;
    const uint2 b4          = reinterpret_cast<const uint2*>(raw)[(size_t)r * n4 + c4];
    const __nv_bfloat162 h0 = *reinterpret_cast<const __nv_bfloat162*>(&b4.x);
    const __nv_bfloat162 h1 = *reinterpret_cast<const __nv_bfloat162*>(&b4.y);
    const float2 f0         = __bfloat1622float2(h0);
    const float2 f1         = __bfloat1622float2(h1);
    const float s           = xs[r];
    const float4 w          = reinterpret_cast<const float4*>(ws)[c4];
    float4 v                = make_float4(f0.x * s * w.x, f0.y * s * w.y, f1.x * s * w.z, f1.y * s * w.w);
    if (bias) {
        const float4 b = reinterpret_cast<const float4*>(bias)[c4];
        v.x += b.x;
        v.y += b.y;
        v.z += b.z;
        v.w += b.w;
    }
    reinterpret_cast<float4*>(out)[(size_t)r * out_stride4 + c4] = v;
}

static __device__ __forceinline__ float silu_mul(float g, float u) {
    return (g / (1.0f + __expf(-g))) * u;
}

// 128-bit BF16 loads (uint4 = 8 bf16) -> 2x float4 stores for FFN SwiGLU
static __global__ void epilogue_swiglu_vec8(
    const __nv_bfloat16* __restrict__ raw,
    const float* __restrict__ xs,
    const float* __restrict__ ws,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int rows,
    int half8) {
    const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int r  = blockIdx.y;
    if (c8 >= half8 || r >= rows)
        return;
    const int n8    = half8 * 2;
    const uint4 gb  = reinterpret_cast<const uint4*>(raw)[(size_t)r * n8 + c8];
    const uint4 ub  = reinterpret_cast<const uint4*>(raw)[(size_t)r * n8 + half8 + c8];
    const float s   = xs[r];
    const int c4_0  = c8 * 2;
    const int c4_1  = c8 * 2 + 1;
    const int half4 = half8 * 2;

    const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gb.x));
    const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gb.y));
    const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gb.z));
    const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gb.w));
    const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub.x));
    const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub.y));
    const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub.z));
    const float2 u3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub.w));

    const float4 wg0 = reinterpret_cast<const float4*>(ws)[c4_0];
    const float4 wg1 = reinterpret_cast<const float4*>(ws)[c4_1];
    const float4 wu0 = reinterpret_cast<const float4*>(ws)[half4 + c4_0];
    const float4 wu1 = reinterpret_cast<const float4*>(ws)[half4 + c4_1];

    float gx0 = g0.x * s * wg0.x, gy0 = g0.y * s * wg0.y, gz0 = g1.x * s * wg0.z, gw0 = g1.y * s * wg0.w;
    float gx1 = g2.x * s * wg1.x, gy1 = g2.y * s * wg1.y, gz1 = g3.x * s * wg1.z, gw1 = g3.y * s * wg1.w;
    float ux0 = u0.x * s * wu0.x, uy0 = u0.y * s * wu0.y, uz0 = u1.x * s * wu0.z, uw0 = u1.y * s * wu0.w;
    float ux1 = u2.x * s * wu1.x, uy1 = u2.y * s * wu1.y, uz1 = u3.x * s * wu1.z, uw1 = u3.y * s * wu1.w;

    if (bias) {
        const float4 bg0 = reinterpret_cast<const float4*>(bias)[c4_0];
        const float4 bg1 = reinterpret_cast<const float4*>(bias)[c4_1];
        const float4 bu0 = reinterpret_cast<const float4*>(bias)[half4 + c4_0];
        const float4 bu1 = reinterpret_cast<const float4*>(bias)[half4 + c4_1];
        gx0 += bg0.x;
        gy0 += bg0.y;
        gz0 += bg0.z;
        gw0 += bg0.w;
        gx1 += bg1.x;
        gy1 += bg1.y;
        gz1 += bg1.z;
        gw1 += bg1.w;
        ux0 += bu0.x;
        uy0 += bu0.y;
        uz0 += bu0.z;
        uw0 += bu0.w;
        ux1 += bu1.x;
        uy1 += bu1.y;
        uz1 += bu1.z;
        uw1 += bu1.w;
    }

    float4* out4 = reinterpret_cast<float4*>(out) + (size_t)r * half4;
    out4[c4_0]   = make_float4(silu_mul(gx0, ux0), silu_mul(gy0, uy0), silu_mul(gz0, uz0), silu_mul(gw0, uw0));
    out4[c4_1]   = make_float4(silu_mul(gx1, ux1), silu_mul(gy1, uy1), silu_mul(gz1, uz1), silu_mul(gw1, uw1));
}

// 128-bit BF16 loads (uint4 = 8 bf16) -> 2x float4 gated residual epilogue
static __global__ void epilogue_gated_res_vec8(
    const __nv_bfloat16* __restrict__ raw,
    const float* __restrict__ xs,
    const float* __restrict__ ws,
    const float* __restrict__ bias,
    const float* __restrict__ gate,
    const int32_t* __restrict__ indices,
    int64_t gate_stride4,
    const float* __restrict__ residual,
    float scale,
    float* __restrict__ out,
    int rows,
    int n8) {
    const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int r  = blockIdx.y;
    if (c8 >= n8 || r >= rows)
        return;
    const int n4    = n8 * 2;
    const int c4_0  = c8 * 2;
    const int c4_1  = c8 * 2 + 1;
    const uint4 b   = reinterpret_cast<const uint4*>(raw)[(size_t)r * n8 + c8];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.w));
    const float s   = xs[r];
    const float4 w0 = reinterpret_cast<const float4*>(ws)[c4_0];
    const float4 w1 = reinterpret_cast<const float4*>(ws)[c4_1];
    float vx0 = f0.x * s * w0.x, vy0 = f0.y * s * w0.y, vz0 = f1.x * s * w0.z, vw0 = f1.y * s * w0.w;
    float vx1 = f2.x * s * w1.x, vy1 = f2.y * s * w1.y, vz1 = f3.x * s * w1.z, vw1 = f3.y * s * w1.w;
    if (bias) {
        const float4 bi0 = reinterpret_cast<const float4*>(bias)[c4_0];
        const float4 bi1 = reinterpret_cast<const float4*>(bias)[c4_1];
        vx0 += bi0.x;
        vy0 += bi0.y;
        vz0 += bi0.z;
        vw0 += bi0.w;
        vx1 += bi1.x;
        vy1 += bi1.y;
        vz1 += bi1.z;
        vw1 += bi1.w;
    }
    if (scale != 1.0f) {
        vx0 *= scale;
        vy0 *= scale;
        vz0 *= scale;
        vw0 *= scale;
        vx1 *= scale;
        vy1 *= scale;
        vz1 *= scale;
        vw1 *= scale;
    }
    const size_t gbase = indices ? (size_t)indices[r] * gate_stride4 : 0;
    const float4 g0    = reinterpret_cast<const float4*>(gate)[gbase + c4_0];
    const float4 g1    = reinterpret_cast<const float4*>(gate)[gbase + c4_1];
    const float4* res4 = reinterpret_cast<const float4*>(residual) + (size_t)r * n4;
    const float4 r0    = res4[c4_0];
    const float4 r1    = res4[c4_1];
    float4* out4       = reinterpret_cast<float4*>(out) + (size_t)r * n4;
    out4[c4_0]         = make_float4(vx0 * g0.x + r0.x, vy0 * g0.y + r0.y, vz0 * g0.z + r0.z, vw0 * g0.w + r0.w);
    out4[c4_1]         = make_float4(vx1 * g1.x + r1.x, vy1 * g1.y + r1.y, vz1 * g1.z + r1.z, vw1 * g1.w + r1.w);
}

struct WeightEntry {
    uint32_t* fp4 = nullptr;
    uint8_t* sf   = nullptr;
    int64_t n     = 0;
    int64_t k     = 0;
};

struct AlgoKey {
    int64_t m_pad, n, k;
    bool operator==(const AlgoKey& o) const { return m_pad == o.m_pad && n == o.n && k == o.k; }
};
struct AlgoKeyHash {
    size_t operator()(const AlgoKey& a) const {
        return size_t(a.m_pad) * 1315423911ULL ^ (size_t(a.n) << 16) ^ size_t(a.k);
    }
};

struct AlgoEntry {
    cublasLtMatmulAlgo_t algo;
    cublasLtMatrixLayout_t aD = nullptr;
    cublasLtMatrixLayout_t bD = nullptr;
    cublasLtMatrixLayout_t cD = nullptr;
    bool valid                = false;
};

static constexpr size_t LT_WS_BYTES = 64ULL * 1024 * 1024;

struct Context {
    std::mutex mu;
    cublasLtHandle_t lt = nullptr;
    std::unordered_map<const int8_t*, WeightEntry> weights;
    std::unordered_map<AlgoKey, AlgoEntry, AlgoKeyHash> algos;

    cublasLtHandle_t handle() {
        if (!lt) {
            cublasLtCreate(&lt);
        }
        return lt;
    }
};

static Context& ctx() {
    static Context c;
    return c;
}

static cublasLtMatmulDesc_t get_tls_desc() {
    thread_local cublasLtMatmulDesc_t desc = nullptr;
    if (!desc) {
        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
    }
    return desc;
}

static bool get_or_build_weight_and_algo(
    const int8_t* w,
    int64_t rows,
    int64_t n,
    int64_t k,
    WeightEntry& out_w,
    AlgoEntry& out_ae,
    bool allow_create) {
    const int64_t m_pad = pad_m(rows);
    auto& c             = ctx();
    std::lock_guard<std::mutex> lock(c.mu);

    auto wit = c.weights.find(w);
    if (wit == c.weights.end() || wit->second.n != n || wit->second.k != k) {
        if (!allow_create)
            return false;
        WeightEntry e;
        e.n                    = n;
        e.k                    = k;
        const size_t fp4_bytes = size_t(n) * size_t(k / 2);
        const size_t sf_bytes  = sf_buffer_bytes(n, k);
        if (cudaMalloc(&e.fp4, fp4_bytes) != cudaSuccess || cudaMalloc(&e.sf, sf_bytes) != cudaSuccess) {
            if (e.fp4) cudaFree(e.fp4);
            if (e.sf) cudaFree(e.sf);
            return false;
        }
        cudaMemset(e.sf, 0, sf_bytes);
        const int nkb         = int(k / 16);
        const int num_k_tiles = (nkb + 3) / 4;
        dim3 block(128);
        dim3 grid((nkb + 127) / 128, int(n));
        int8_raw_to_nvfp4_kernel<<<grid, block, 0, 0>>>(w, e.fp4, e.sf, int(n), int(n), int(k), num_k_tiles);
        if (cudaStreamSynchronize(0) != cudaSuccess) {
            cudaFree(e.fp4);
            cudaFree(e.sf);
            return false;
        }
        wit = c.weights.insert_or_assign(w, e).first;
    }
    out_w = wit->second;

    const AlgoKey key{m_pad, n, k};
    auto ait = c.algos.find(key);
    if (ait == c.algos.end()) {
        if (!allow_create)
            return false;
        AlgoEntry ae;
        cublasLtHandle_t lt             = c.handle();
        cublasLtMatmulDesc_t desc       = get_tls_desc();
        cublasLtMatmulPreference_t pref = nullptr;

        void* dummy_s = out_w.sf;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_s, sizeof(dummy_s));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_s, sizeof(dummy_s));

        if (cublasLtMatrixLayoutCreate(&ae.aD, CUDA_R_4F_E2M1, uint64_t(k), uint64_t(n), k) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&ae.bD, CUDA_R_4F_E2M1, uint64_t(k), uint64_t(m_pad), k) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&ae.cD, CUDA_R_16BF, uint64_t(n), uint64_t(m_pad), n) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
            size_t ws_sz = LT_WS_BYTES;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
            cublasLtMatmulHeuristicResult_t heur[16];
            int nret = 0;
            if (cublasLtMatmulAlgoGetHeuristic(lt, desc, ae.aD, ae.bD, ae.cD, ae.cD, pref, 16, heur, &nret) == CUBLAS_STATUS_SUCCESS && nret > 0) {
                ae.algo  = heur[0].algo;
                ae.valid = true;

                // Autotune top heuristics ONCE per unique (m_pad, n, k) shape
                const size_t x_fp4_sz  = align256(size_t(m_pad) * size_t(k / 2));
                const size_t x_sf_sz   = align256(sf_buffer_bytes(m_pad, k));
                const size_t c_bf16_sz = align256(size_t(m_pad) * size_t(n) * sizeof(__nv_bfloat16));
                const size_t tot_sz    = x_fp4_sz + x_sf_sz + c_bf16_sz + LT_WS_BYTES;
                char* tmp              = nullptr;
                if (nret > 1 && cudaMalloc(&tmp, tot_sz) == cudaSuccess) {
                    auto* dB  = tmp;
                    auto* dSb = tmp + x_fp4_sz;
                    auto* dC  = tmp + x_fp4_sz + x_sf_sz;
                    auto* dWs = tmp + x_fp4_sz + x_sf_sz + c_bf16_sz;
                    cudaMemset(dB, 0x22, x_fp4_sz);
                    cudaMemset(dSb, 0x38, x_sf_sz);
                    void* ptr_sa = out_w.sf;
                    void* ptr_sb = dSb;
                    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ptr_sa, sizeof(ptr_sa));
                    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &ptr_sb, sizeof(ptr_sb));
                    const float alpha = 1.0f, beta = 0.0f;
                    cudaEvent_t ev0, ev1;
                    cudaEventCreate(&ev0);
                    cudaEventCreate(&ev1);
                    float best_ms = 1e9f;
                    const int lim = std::min(nret, 8);
                    for (int h = 0; h < lim; ++h) {
                        if (cublasLtMatmul(lt, desc, &alpha, out_w.fp4, ae.aD, dB, ae.bD, &beta, dC, ae.cD, dC, ae.cD, &heur[h].algo, dWs, LT_WS_BYTES, 0) != CUBLAS_STATUS_SUCCESS)
                            continue;
                        cudaDeviceSynchronize();
                        cudaEventRecord(ev0, 0);
                        for (int it = 0; it < 4; ++it) {
                            cublasLtMatmul(lt, desc, &alpha, out_w.fp4, ae.aD, dB, ae.bD, &beta, dC, ae.cD, dC, ae.cD, &heur[h].algo, dWs, LT_WS_BYTES, 0);
                        }
                        cudaEventRecord(ev1, 0);
                        cudaEventSynchronize(ev1);
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, ev0, ev1);
                        if (ms > 0.0f && ms < best_ms) {
                            best_ms = ms;
                            ae.algo = heur[h].algo;
                        }
                    }
                    cudaEventDestroy(ev0);
                    cudaEventDestroy(ev1);
                    cudaFree(tmp);
                }
            }
        }
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (!ae.valid) {
            if (ae.aD) {
                cublasLtMatrixLayoutDestroy(ae.aD);
                ae.aD = nullptr;
            }
            if (ae.bD) {
                cublasLtMatrixLayoutDestroy(ae.bD);
                ae.bD = nullptr;
            }
            if (ae.cD) {
                cublasLtMatrixLayoutDestroy(ae.cD);
                ae.cD = nullptr;
            }
        }
        ait = c.algos.emplace(key, ae).first;
    }
    if (!ait->second.valid)
        return false;
    out_ae = ait->second;
    return true;
}

static bool launch_matmul_bf16(
    const int8_t* x,
    const int8_t* w,
    int64_t rows,
    int64_t n,
    int64_t k,
    void* scratch,
    cudaStream_t stream,
    __nv_bfloat16** out_c_bf16) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap);
    const bool allow_create = (cap == cudaStreamCaptureStatusNone);

    WeightEntry we;
    AlgoEntry ae;
    if (!get_or_build_weight_and_algo(w, rows, n, k, we, ae, allow_create))
        return false;

    const int64_t m_pad    = pad_m(rows);
    const size_t x_fp4_sz  = align256(size_t(m_pad) * size_t(k / 2));
    const size_t x_sf_sz   = align256(sf_buffer_bytes(m_pad, k));
    const size_t c_bf16_sz = align256(size_t(m_pad) * size_t(n) * sizeof(__nv_bfloat16));

    char* base   = static_cast<char*>(scratch);
    auto* x_fp4  = reinterpret_cast<uint32_t*>(base);
    auto* x_sf   = reinterpret_cast<uint8_t*>(base + x_fp4_sz);
    auto* c_bf16 = reinterpret_cast<__nv_bfloat16*>(base + x_fp4_sz + x_sf_sz);
    void* lt_ws  = base + x_fp4_sz + x_sf_sz + c_bf16_sz;

    const int nkb         = int(k / 16);
    const int num_k_tiles = (nkb + 3) / 4;
    dim3 qblk(128);
    dim3 qgrd((nkb + 127) / 128, int(m_pad));
    int8_raw_to_nvfp4_kernel<<<qgrd, qblk, 0, stream>>>(x, x_fp4, x_sf, int(rows), int(m_pad), int(k), num_k_tiles);

    cublasLtMatmulDesc_t desc = get_tls_desc();
    void* ptr_sa              = we.sf;
    void* ptr_sb              = x_sf;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ptr_sa, sizeof(ptr_sa));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &ptr_sb, sizeof(ptr_sb));

    const float alpha       = 1.0f;
    const float beta        = 0.0f;
    const cublasStatus_t st = cublasLtMatmul(
        ctx().handle(), desc,
        &alpha,
        we.fp4, ae.aD,
        x_fp4, ae.bD,
        &beta,
        c_bf16, ae.cD,
        c_bf16, ae.cD,
        &ae.algo,
        lt_ws, LT_WS_BYTES,
        stream);

    if (st != CUBLAS_STATUS_SUCCESS)
        return false;
    *out_c_bf16 = c_bf16;
    return true;
}

}  // namespace

bool eligible(int64_t rows, int64_t n, int64_t k, bool is_swiglu, bool is_gated_residual, const char* weight_name) {
    const int mode = nvfp4_mode();
    if (mode <= 0 || !is_sm120_device())
        return false;
    if (rows < 1024 || rows > 65535 || n < 2048 || k < 2048 || (k % 64) != 0 || (n % 128) != 0)
        return false;
    if (is_swiglu && (n % 256) != 0)
        return false;
    if (nvfp4_keep_edges() && weight_name) {
        if (std::strstr(weight_name, "blocks.0.") || std::strstr(weight_name, "blocks.41.") ||
            std::strstr(weight_name, "blocks.49."))
            return false;
    }
    if (mode == 1) {
        return n >= 5376 && k >= 5376;
    }
    if (mode == 2) {
        return (is_swiglu && n >= 20000) || (is_gated_residual && k >= 10000);
    }
    if (mode == 3) {
        return n >= 20000 || k >= 10000;
    }
    if (mode == 4) {
        return true;
    }
    if (mode == 5) {
        return is_swiglu || (is_gated_residual && k >= 8192);
    }
    return false;
}

size_t workspace_bytes(int64_t rows, int64_t n, int64_t k) {
    const int64_t m_pad = pad_m(rows);
    return align256(size_t(m_pad) * size_t(k / 2)) +
           align256(sf_buffer_bytes(m_pad, k)) +
           align256(size_t(m_pad) * size_t(n) * sizeof(__nv_bfloat16)) +
           LT_WS_BYTES;
}

bool prewarm(const int8_t* w, int64_t rows, int64_t n, int64_t k) {
    if (!w)
        return false;
    WeightEntry we;
    AlgoEntry ae;
    return get_or_build_weight_and_algo(w, rows, n, k, we, ae, true);
}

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
    cudaStream_t stream) {
    __nv_bfloat16* c_bf16 = nullptr;
    if (!launch_matmul_bf16(x, w, rows, n, k, scratch, stream, &c_bf16))
        return GGML_STATUS_FAILED;

    if (swiglu) {
        const int half8 = int(n / 16);
        dim3 blk(256);
        dim3 grd((half8 + 255) / 256, int(rows));
        epilogue_swiglu_vec8<<<grd, blk, 0, stream>>>(c_bf16, xs, ws, bias, out, int(rows), half8);
    } else {
        const int n4          = int(n / 4);
        const int out_stride4 = int(out_stride / 4);
        dim3 blk(256);
        dim3 grd((n4 + 255) / 256, int(rows));
        epilogue_mat_vec4<<<grd, blk, 0, stream>>>(c_bf16, xs, ws, bias, out, int(rows), n4, out_stride4);
    }
    return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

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
    cudaStream_t stream) {
    __nv_bfloat16* c_bf16 = nullptr;
    if (!launch_matmul_bf16(x, w, rows, n, k, scratch, stream, &c_bf16))
        return GGML_STATUS_FAILED;

    const int n8 = int(n / 8);
    dim3 blk(256);
    dim3 grd((n8 + 255) / 256, int(rows));
    epilogue_gated_res_vec8<<<grd, blk, 0, stream>>>(
        c_bf16, xs, ws, bias, gate, indices, gate_stride / 4, residual, scale, out, int(rows), n8);
    return cudaGetLastError() == cudaSuccess ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

}  // namespace sd_nvfp4
