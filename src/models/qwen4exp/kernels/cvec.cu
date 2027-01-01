// src/models/qwen4exp/kernels/cvec.cu - see include/basalt/models/qwen4exp/kernels/cvec.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int MAXK = 16;   // n_embd up to 4096, held in registers between the dot and the update

Cvec g_cvec;                 // the description; its device pointers are the uploading device's
bool g_on_host = false;
// the tables on every device that holds them (a layer split applies the vector on several)
constexpr int kDevices = 64;
struct DevTables { float* dir = nullptr; float* s = nullptr; int* on = nullptr; };
DevTables g_dev[kDevices];
std::vector<float> g_dir_host, g_s_host;

// The rank-2 writer projection is independent of residual control vectors and their global switch.  The covered layers and
// the width are set by the artifact's upload (Qwen4: 8..33 x 2048; Flash-Next: every layer x 2560).
int g_ucen_first = 8, g_ucen_last = 33, g_ucen_width = 2048;
std::vector<float> g_ucen_host;
const float2* g_ucen_dev[kDevices]{};   // process lifetime; never changed after capture

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}
bool upload_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (t.dir != nullptr) return true;
    const int flag = g_on_host ? 1 : 0;
    if (cudaMalloc(&t.dir, g_dir_host.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&t.s, g_s_host.size() * sizeof(float)) != cudaSuccess || cudaMalloc(&t.on, sizeof(int)) != cudaSuccess ||
        basalt::core::device_copy(t.dir, g_dir_host.data(), g_dir_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        basalt::core::device_copy(t.s, g_s_host.data(), g_s_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        basalt::core::device_copy(t.on, &flag, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
        if (t.dir != nullptr) cudaFree(t.dir);
        if (t.s != nullptr) cudaFree(t.s);
        if (t.on != nullptr) cudaFree(t.on);
        err = "control vector: device allocation failed";
        t = DevTables{};
        return false;
    }
    return true;
}

// the fused hyper-connection read's gate (fused_gr.cu), so a write done here is bitwise the one it would have folded
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

// one block per (token, stream): the pending write, then h . v over the stream, then the update.  The tokens ride the
// grid's x, whose limit is 2^31 - 1: grid y stops at 65535, a prompt chunk of 65536 rows and more.
__global__ void cvec_kernel(float* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l,
                            const int* __restrict__ on, int mode, int64_t layer, int n, int hc, int64_t r_ld,
                            const float* __restrict__ bo, int64_t bo_ld, const float* __restrict__ inj,
                            int64_t inj_ld, int write) {
    const int64_t t = blockIdx.x;
    const int c = blockIdx.y;
    float* r = R + t * r_ld + (int64_t) c * n;
    const float s = s_l[layer];
    const bool steer = *on != 0 && s != 0.0f;   // uniform over the block
    if (!steer && !write) return;
    const float* v = dir + layer * n;
    const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
    const float* b = write ? bo + t * bo_ld : nullptr;
    float x[MAXK];
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = r[d];
            if (write) xv = fmaf(b[d], w, xv);
            x[k] = xv;
            if (steer && mode == 0) dot = fmaf(xv, v[d], dot);
        }
    }
    if (steer && mode == 0) {
        __shared__ float part[THREADS / 32];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < THREADS / 32 ? part[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (threadIdx.x == 0) part[0] = p;
        }
        __syncthreads();
        dot = part[0] * s;   // s (h . v)
    }
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = x[k];
            if (steer) xv = mode == 0 ? fmaf(-dot, v[d], xv) : xv + v[d];
            r[d] = xv;
        }
    }
}

__device__ __forceinline__ float2 ucen_warp_sum(float2 d) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        d.x += __shfl_xor_sync(0xffffffffu, d.x, o);
        d.y += __shfl_xor_sync(0xffffffffu, d.y, o);
    }
    return d;
}

// One block per writer row. Both dots use the original row; no loads or stores to base rows.
template <typename E>
__device__ __forceinline__ float ucen_load(const E* h, int i);
template <>
__device__ __forceinline__ float ucen_load<float>(const float* h, int i) { return h[i]; }
template <>
__device__ __forceinline__ float ucen_load<uint16_t>(const uint16_t* h, int i) { return __uint_as_float((uint32_t) h[i] << 16); }
__device__ __forceinline__ void ucen_store(float* h, int i, float v) { h[i] = v; }
__device__ __forceinline__ void ucen_store(uint16_t* h, int i, float v) {
    h[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

// E: float (the decode window's FP32 rows) or uint16_t (the prompt path's BF16 rows)
template <typename E>
__global__ void ucen_kernel(E* bo, const float2* basis, const uint8_t* row_flags, int width) {
    const unsigned row = blockIdx.x;
    if (row_flags != nullptr && row_flags[row] == 0) return;
    E* h = bo + (size_t) row * width;
    __shared__ float2 part[THREADS / 32];
    float2 d = make_float2(0.0f, 0.0f);
#pragma unroll 4
    for (int i = threadIdx.x; i < width; i += THREADS) {
        const float2 b = basis[i];
        const float x = ucen_load<E>(h, i);
        d.x = fmaf(x, b.x, d.x);
        d.y = fmaf(x, b.y, d.y);
    }
    d = ucen_warp_sum(d);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = d;
    __syncthreads();
    if (threadIdx.x < 32) {
        d = threadIdx.x < THREADS / 32 ? part[threadIdx.x] : make_float2(0.0f, 0.0f);
        d = ucen_warp_sum(d);
        if (threadIdx.x == 0) part[0] = make_float2(-1.5f * d.x, -1.5f * d.y);
    }
    __syncthreads();
    d = part[0];
#pragma unroll 4
    for (int i = threadIdx.x; i < width; i += THREADS) {
        const float2 b = basis[i];
        ucen_store(h, i, fmaf(d.y, b.y, fmaf(d.x, b.x, ucen_load<E>(h, i))));
    }
}

// One block per writer row (the grid's x: a prompt chunk may hold more rows than grid y takes).
template <typename E>
__global__ void run_gain_kernel(E* bo, const float* gains, int64_t stride, float gain, int width) {
    const int64_t row = blockIdx.x;
    const float f = gains != nullptr ? gains[row * stride] : gain;
    if (f == 1.0f) return;
    E* h = bo + row * width;
    for (int i = threadIdx.x; i < width; i += THREADS) ucen_store(h, i, f == 0.0f ? 0.0f : f * ucen_load<E>(h, i));
}

template <typename E>
void run_gain_rows(E* bo, int64_t rows, int64_t width, const float* gains, int64_t stride, float gain, cudaStream_t stream) {
    if (rows < 1) return;
    // A plain launch, as ucen's: it waits for the mixer or the combined experts.
    run_gain_kernel<E><<<(unsigned) rows, THREADS, 0, stream>>>(bo, gains, stride, gain, (int) width);
    const auto st = cudaGetLastError();
    if (st != cudaSuccess) throw std::runtime_error(std::string("run gain: launch: ") + cudaGetErrorString(st));
}

int ucen_device() {
    int d = -1;
    return cudaGetDevice(&d) == cudaSuccess && d >= 0 && d < kDevices ? d : -1;
}

}  // namespace

const Cvec& cvec() { return g_cvec; }

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1 || n_embd > (int64_t) THREADS * MAXK) { err = "control vector: unsupported n_embd"; return false; }
    if (s.empty() || dir.size() != s.size() * (size_t) n_embd) { err = "control vector: bad table sizes"; return false; }
    int prev = 0;   // a new vector replaces the old one on every device
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].dir == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        cudaFree(g_dev[d].dir);
        cudaFree(g_dev[d].s);
        cudaFree(g_dev[d].on);
        g_dev[d] = DevTables{};
    }
    cudaSetDevice(prev);
    g_cvec = Cvec{};
    g_dir_host = dir;
    g_s_host = s;
    g_on_host = true;
    if (!upload_here(err)) {
        g_dir_host.clear();
        g_s_host.clear();
        g_on_host = false;
        return false;
    }
    const DevTables& t = g_dev[cur_device()];
    g_cvec.dir = t.dir;
    g_cvec.s = t.s;
    g_cvec.on = t.on;
    g_cvec.mode = mode;
    g_cvec.first = first;
    g_cvec.last = last;
    g_cvec.n_embd = n_embd;
    g_cvec.hc = hc;
    g_cvec.steered.assign(s.size(), false);
    for (size_t l = 0; l < s.size(); ++l) g_cvec.steered[l] = s[l] != 0.0f;
    return true;
}

bool cvec_replicate(std::string& err) { return !g_cvec.loaded() || upload_here(err); }

void cvec_set_enabled(bool on) {
    if (!g_cvec.loaded() || on == g_on_host) return;
    int prev = 0;
    cudaGetDevice(&prev);
    const int v = on ? 1 : 0;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].on == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();   // nothing in flight may still read the flag
        basalt::core::device_copy(g_dev[d].on, &v, sizeof(int), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
    g_on_host = on;
}

bool cvec_enabled() { return g_cvec.loaded() && g_on_host; }

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream) {
    if (!g_cvec.loaded() || T < 1) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    const dim3 grid((unsigned) T, (unsigned) g_cvec.hc);
    cvec_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(R, t.dir, t.s, t.on, g_cvec.mode, layer,
                                                            (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, bo, bo_ld,
                                                            inj, inj_ld, write ? 1 : 0);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("cvec_apply: launch failed");
}

bool ucen_loaded() { return !g_ucen_host.empty(); }

bool ucen_covers(int64_t layer, int64_t n_embd) {
    return n_embd == g_ucen_width && layer >= g_ucen_first && layer <= g_ucen_last && ucen_loaded();
}

bool ucen_upload(const std::vector<float>& basis, int first, int last, int width, std::string& err) {
    if (ucen_loaded()) { err = "ucen: basis already loaded"; return false; }
    if (first < 0 || last < first || width < 1 || width > THREADS * MAXK ||
        basis.size() != (size_t) (last - first + 1) * (size_t) width * 2) {
        err = "ucen: expected " + std::to_string(last - first + 1) + " x " + std::to_string(width) + " x 2 FP32 basis";
        return false;
    }
    for (float v : basis) if (!std::isfinite(v)) { err = "ucen: non-finite basis"; return false; }
    g_ucen_first = first;
    g_ucen_last = last;
    g_ucen_width = width;
    g_ucen_host = basis;
    if (ucen_replicate(err)) return true;
    g_ucen_host.clear();
    return false;
}

bool ucen_replicate(std::string& err) {
    if (!ucen_loaded()) return true;
    const int d = ucen_device();
    if (d < 0) { err = "ucen: unsupported CUDA device"; return false; }
    if (g_ucen_dev[d] != nullptr) return true;
    float2* table = nullptr;
    const size_t bytes = g_ucen_host.size() * sizeof(float);
    auto st = cudaMalloc(&table, bytes);
    if (st == cudaSuccess)
        st = basalt::core::device_copy(table, g_ucen_host.data(), bytes, cudaMemcpyHostToDevice);
    if (st != cudaSuccess) {
        if (table != nullptr) cudaFree(table);
        err = std::string("ucen: basis upload: ") + cudaGetErrorString(st);
        return false;
    }
    g_ucen_dev[d] = table;
    return true;
}

namespace {
template <typename E>
void ucen_project_rows(E* bo, int64_t layer, int64_t rows, const uint8_t* row_flags, cudaStream_t stream) {
    if (rows < 1 || !ucen_covers(layer, g_ucen_width)) return;
    const int d = ucen_device();
    if (d < 0 || g_ucen_dev[d] == nullptr)
        throw std::runtime_error("ucen: basis not on this device (ucen_replicate)");
    const float2* basis = g_ucen_dev[d] + (layer - g_ucen_first) * g_ucen_width;
    // A plain launch: wait for the mixer/combined experts, even if the producer used PDL.
    ucen_kernel<E><<<(unsigned) rows, THREADS, 0, stream>>>(bo, basis, row_flags, g_ucen_width);
    const auto st = cudaGetLastError();
    if (st != cudaSuccess) throw std::runtime_error(std::string("ucen: projection launch: ") + cudaGetErrorString(st));
}
}  // namespace

void ucen_project(float* bo, int64_t layer, int64_t rows, const uint8_t* row_flags, cudaStream_t stream) {
    ucen_project_rows<float>(bo, layer, rows, row_flags, stream);
}

void ucen_project_bf16(uint16_t* bo, int64_t layer, int64_t rows, const uint8_t* row_flags, cudaStream_t stream) {
    ucen_project_rows<uint16_t>(bo, layer, rows, row_flags, stream);
}

void run_gain(float* bo, int64_t rows, int64_t width, const float* gains, int64_t stride, cudaStream_t stream) {
    run_gain_rows<float>(bo, rows, width, gains, stride, 1.0f, stream);
}

void run_gain_bf16(uint16_t* bo, int64_t rows, int64_t width, float gain, cudaStream_t stream) {
    run_gain_rows<uint16_t>(bo, rows, width, nullptr, 0, gain, stream);
}

}  // namespace basalt::kernels
