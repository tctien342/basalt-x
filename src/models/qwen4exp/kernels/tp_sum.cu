// src/models/qwen4exp/kernels/tp_sum.cu - see include/basalt/models/qwen4exp/kernels/tp_sum.hpp.
#include "basalt/models/qwen4exp/kernels/tp_sum.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;
constexpr unsigned long long kTimeoutNs = 200000000ull;   // a peer that has not arrived after 200 ms is given up on

__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ unsigned bf_bits(float x) { return (unsigned) __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint2 pack4(float4 v) {
    return make_uint2(bf_bits(v.x) | (bf_bits(v.y) << 16), bf_bits(v.z) | (bf_bits(v.w) << 16));
}
__device__ __forceinline__ float4 unpack4(uint2 u) {
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16),
                       __uint_as_float(u.y & 0xffff0000u));
}
__device__ __forceinline__ float4 add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }

__global__ void epoch_kernel(unsigned* e) { ++*e; }

// Block b of nb: its slice of `in` goes to the peer's receive buffer (P2P stores), fence, release the peer's flag b; then spin on the
// own flag b (200 ms cap: set *err, leave) and out = own + received.  A single add, so a + b == b + a on the two cards.
template <bool BF>
__global__ void __launch_bounds__(kThreads) sum_rows_kernel(const float* in, float* out, int n4, TpSumSide c, int idx, int per) {
    const unsigned seq = (__ldcg(c.epoch) - 1) * (unsigned) per + (unsigned) idx + 1;
    const int par = (int) (seq & 1u), b = (int) blockIdx.x, nb = (int) gridDim.x;
    const int per_b = (n4 + nb - 1) / nb, lo = b * per_b, hi = min(n4, lo + per_b);
    for (int i = lo + (int) threadIdx.x; i < hi; i += blockDim.x) {
        const float4 v = reinterpret_cast<const float4*>(in)[i];
        if (BF) reinterpret_cast<uint2*>(c.peer_recv[par])[i] = pack4(v);
        else reinterpret_cast<float4*>(c.peer_recv[par])[i] = v;
    }
    __threadfence_system();
    __syncthreads();
    __shared__ int s_ok;
    if (threadIdx.x == 0) {
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(c.peer_flag + b), "r"(seq) : "memory");
        const unsigned long long t0 = gtimer();
        unsigned f = 0;
        int ok = __ldcg(c.err) == 0;   // an earlier sum of this card has already timed out: do not wait again
        while (ok) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(f) : "l"(c.flag + b) : "memory");
            if ((int) (f - seq) >= 0) break;
            if (gtimer() - t0 > kTimeoutNs) {
                atomicExch(c.err, seq);
                ok = 0;
                break;
            }
        }
        s_ok = ok;
    }
    __syncthreads();
    if (!s_ok) return;
    for (int i = lo + (int) threadIdx.x; i < hi; i += blockDim.x) {
        const float4 a = reinterpret_cast<const float4*>(in)[i];
        float4 r, o;
        if (BF) {
            r = unpack4(__ldcg(reinterpret_cast<const uint2*>(c.recv[par]) + i));
            o = add4(unpack4(pack4(a)), r);
        } else {
            r = __ldcg(reinterpret_cast<const float4*>(c.recv[par]) + i);
            o = add4(a, r);
        }
        reinterpret_cast<float4*>(out)[i] = o;
    }
}

__global__ void pack_kernel(const float4* in, uint2* out, size_t n4) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) out[i] = pack4(in[i]);
}
// out = bf16(own) + bf16(peer): `own` is the already packed wire buffer, so both cards add the same two bf16 values
__global__ void add_kernel(const uint2* own, const uint2* rx, float4* out, size_t n4) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x)
        out[i] = add4(unpack4(own[i]), unpack4(rx[i]));
}
unsigned grid_for(size_t n4) { return (unsigned) std::min<size_t>((n4 + kThreads - 1) / kThreads, 1024); }

struct DevGuard {   // the caller's current device comes back
    int saved = 0;
    explicit DevGuard(int dev) {
        cudaGetDevice(&saved);
        cudaSetDevice(dev);
    }
    ~DevGuard() { cudaSetDevice(saved); }
};
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("tp_sum: ") + what + ": " + cudaGetErrorString(e));
}

// the rows [k * per, (k + 1) * per) of a chunk, clamped: sub-chunk k starts at row r0 and has rk rows
void sub_rows(int rows, int sub, int k, int& r0, int& rk) {
    const int per = (rows + sub - 1) / sub;
    r0 = std::min(rows, k * per);
    rk = std::min(rows, (k + 1) * per) - r0;
}
void check_chunk(const TpSumSide& s, int rows, int width, int sub) {
    if (s.max_chunk_rows == 0) throw std::invalid_argument("tp_sum: chunk path not initialized");
    if (rows < 1 || rows > s.max_chunk_rows || width < 4 || width % 4 != 0 || width > s.width || sub < 1 || sub > kTpSumMaxSub)
        throw std::invalid_argument("tp_sum: chunk size does not fit");
}

void free_side(TpSumSide& s) {
    if (s.dev < 0) return;
    cudaSetDevice(s.dev);
    for (void* p : {s.recv[0], s.recv[1], (void*) s.flag, s.chunk_wire, s.chunk_rx}) cudaFree(p);
    if (s.copy) cudaStreamDestroy(s.copy);
    for (cudaEvent_t e : {s.ready, s.done}) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : s.sent) if (e) cudaEventDestroy(e);
    s = TpSumSide{};
}

}   // namespace

bool tp_sum_init(TpSumSide& a, TpSumSide& b, int dev_a, int dev_b, int max_rows, int width, TpSumWire wire, int max_chunk_rows,
                 std::string& err) {
    a = TpSumSide{};
    b = TpSumSide{};
    int ndev = 0, saved = 0;
    cudaGetDevice(&saved);
    if (cudaGetDeviceCount(&ndev) != cudaSuccess) ndev = 0;
    if (dev_a < 0 || dev_b < 0 || dev_a >= ndev || dev_b >= ndev || dev_a == dev_b || max_rows < 1 || width < 4 || width % 4 != 0 ||
        max_chunk_rows < 0) {
        err = "tp_sum: bad device or size";
        return false;
    }
    auto fail = [&](const char* what, cudaError_t e) {
        err = std::string("tp_sum: ") + what + ": " + cudaGetErrorString(e);
        cudaGetLastError();
        tp_sum_free(a, b);
        cudaSetDevice(saved);
        return false;
    };
    for (int pair = 0; pair < 2; ++pair) {
        const int x = pair ? dev_b : dev_a, y = pair ? dev_a : dev_b;
        int ok = 0;
        cudaError_t e = cudaDeviceCanAccessPeer(&ok, x, y);
        if (e != cudaSuccess) return fail("peer query", e);
        if (!ok) {
            err = "tp_sum: no P2P between devices " + std::to_string(x) + " and " + std::to_string(y);
            cudaSetDevice(saved);
            return false;
        }
        cudaSetDevice(x);
        e = cudaDeviceEnablePeerAccess(y, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) return fail("peer access", e);
        cudaGetLastError();
    }
    const size_t recv_bytes = (size_t) max_rows * width * (wire == TpSumWire::F32 ? 4 : 2), chunk_bytes = (size_t) max_chunk_rows * width * 2;
    TpSumSide* sides[2] = {&a, &b};
    for (int i = 0; i < 2; ++i) {
        TpSumSide& s = *sides[i];
        s.dev = i ? dev_b : dev_a;
        s.peer_dev = i ? dev_a : dev_b;
        s.wire = wire;
        s.max_rows = max_rows;
        s.width = width;
        s.max_chunk_rows = max_chunk_rows;
        cudaSetDevice(s.dev);
        cudaError_t e = cudaSuccess;
        for (int k = 0; k < 2 && e == cudaSuccess; ++k) {
            e = cudaMalloc(&s.recv[k], recv_bytes);
            if (e == cudaSuccess) e = cudaMemset(s.recv[k], 0, recv_bytes);
        }
        if (e == cudaSuccess) e = cudaMalloc(&s.flag, (kTpSumMaxBlocks + 2) * sizeof(unsigned));   // flags, epoch, err
        if (e == cudaSuccess) e = cudaMemset(s.flag, 0, (kTpSumMaxBlocks + 2) * sizeof(unsigned));
        if (e != cudaSuccess) return fail("allocate", e);
        s.epoch = s.flag + kTpSumMaxBlocks;
        s.err = s.epoch + 1;
        if (max_chunk_rows > 0) {
            e = cudaMalloc(&s.chunk_wire, chunk_bytes);
            if (e == cudaSuccess) e = cudaMalloc(&s.chunk_rx, chunk_bytes);
            if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&s.copy, cudaStreamNonBlocking);
            for (cudaEvent_t* ev : {&s.ready, &s.done}) if (e == cudaSuccess) e = cudaEventCreateWithFlags(ev, cudaEventDisableTiming);
            for (cudaEvent_t& ev : s.sent) if (e == cudaSuccess) e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            if (e != cudaSuccess) return fail("chunk setup", e);
        }
    }
    for (int i = 0; i < 2; ++i) {   // the peer's end
        TpSumSide &s = *sides[i], &p = *sides[1 - i];
        s.peer_flag = p.flag;
        for (int k = 0; k < 2; ++k) s.peer_recv[k] = p.recv[k];
        s.peer_chunk_rx = p.chunk_rx;
        s.peer_done = p.done;
        for (int k = 0; k < kTpSumMaxSub; ++k) s.peer_sent[k] = p.sent[k];
    }
    cudaSetDevice(saved);
    return true;
}

void tp_sum_free(TpSumSide& a, TpSumSide& b) {
    int saved = 0;
    cudaGetDevice(&saved);
    free_side(a);
    free_side(b);
    cudaSetDevice(saved);
}

void tp_sum_epoch(const TpSumSide& s, cudaStream_t stream) {
    epoch_kernel<<<1, 1, 0, stream>>>(s.epoch);
    ck(cudaGetLastError(), "epoch launch");
}

void tp_sum_rows(const TpSumSide& s, const float* partial, float* out, int rows, int width, int idx, int per, int blocks,
                 cudaStream_t stream) {
    const long long n = (long long) rows * width;
    if (rows < 1 || width < 4 || n % 4 != 0 || n > (long long) s.max_rows * s.width || blocks < 1 || blocks > kTpSumMaxBlocks || idx < 0 ||
        idx >= per)
        throw std::invalid_argument("tp_sum: rows / width / blocks / idx do not fit");
    if (s.wire == TpSumWire::BF16) sum_rows_kernel<true><<<blocks, kThreads, 0, stream>>>(partial, out, (int) (n / 4), s, idx, per);
    else sum_rows_kernel<false><<<blocks, kThreads, 0, stream>>>(partial, out, (int) (n / 4), s, idx, per);
    ck(cudaGetLastError(), "sum launch");
}

unsigned tp_sum_error(const TpSumSide& s) {
    DevGuard g(s.dev);
    unsigned v = 0;
    ck(cudaMemcpy(&v, s.err, sizeof v, cudaMemcpyDeviceToHost), "read err");
    return v;
}

void tp_sum_chunk_send(TpSumSide& s, const float* partial, int rows, int width, int sub, cudaStream_t stream) {
    check_chunk(s, rows, width, sub);
    DevGuard g(s.dev);
    ck(cudaEventRecord(s.ready, stream), "ready");
    for (cudaEvent_t e : {s.ready, s.done, s.peer_done}) ck(cudaStreamWaitEvent(s.copy, e, 0), "wait before send");   // data, own wire free, peer's rx free
    for (int k = 0; k < sub; ++k) {
        int r0, rk;
        sub_rows(rows, sub, k, r0, rk);
        const size_t off = (size_t) r0 * width, n = (size_t) rk * width;
        if (n > 0) {
            pack_kernel<<<grid_for(n / 4), kThreads, 0, s.copy>>>(reinterpret_cast<const float4*>(partial + off),
                                                                  reinterpret_cast<uint2*>(static_cast<uint16_t*>(s.chunk_wire) + off), n / 4);
            ck(cudaGetLastError(), "pack launch");
            ck(cudaMemcpyPeerAsync(static_cast<uint16_t*>(s.peer_chunk_rx) + off, s.peer_dev, static_cast<uint16_t*>(s.chunk_wire) + off, s.dev,
                                   n * 2, s.copy),
               "peer copy");
        }
        ck(cudaEventRecord(s.sent[k], s.copy), "sent");
    }
}

void tp_sum_chunk_add(TpSumSide& s, float* out, int rows, int width, int sub, cudaStream_t stream) {
    check_chunk(s, rows, width, sub);
    DevGuard g(s.dev);
    for (int k = 0; k < sub; ++k) {
        int r0, rk;
        sub_rows(rows, sub, k, r0, rk);
        const size_t off = (size_t) r0 * width, n = (size_t) rk * width;
        if (n == 0) continue;
        ck(cudaStreamWaitEvent(stream, s.sent[k], 0), "wait own pack");
        ck(cudaStreamWaitEvent(stream, s.peer_sent[k], 0), "wait peer copy");
        add_kernel<<<grid_for(n / 4), kThreads, 0, stream>>>(reinterpret_cast<const uint2*>(static_cast<uint16_t*>(s.chunk_wire) + off),
                                                             reinterpret_cast<const uint2*>(static_cast<uint16_t*>(s.chunk_rx) + off),
                                                             reinterpret_cast<float4*>(out + off), n / 4);
        ck(cudaGetLastError(), "add launch");
    }
    ck(cudaEventRecord(s.done, stream), "done");
}

}   // namespace basalt::kernels
