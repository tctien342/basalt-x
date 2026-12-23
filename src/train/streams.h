/* src/train/streams.h - the C ABI of libbasalt_train.so for the read of a block's input from the residual streams (the hyper-connection).
 *
 * A row is S streams of n FP32 values, h [T][S * n].  With r = 1 / sqrt(mean(h_s^2) + eps) for each stream s and w [S * n]:
 *   x = h r w,   read = mean_s(sigmoid(mix_s) x_s)
 * mix, x and their gradients are FP32 (bf16 = 0) or bfloat16 (1).  `device`: a CUDA ordinal, the work is queued on `stream` (a CUstream of
 * the caller's) and the call returns; -1: host memory, computed on return.  A call returns 0 or a cudaError_t. */
#pragma once
#include <stdint.h>

#define BT_API __attribute__((visibility("default")))

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int64_t T;
    int32_t S, n;
    float eps;
    int32_t bf16, device;
    void* stream;
} bt_rows;

/* x from h */
BT_API int bt_streams_norm(const bt_rows* of, const float* h, const float* w, void* x);
/* read [T][n] from h and mix */
BT_API int bt_streams_read(const bt_rows* of, const float* h, const float* w, const void* mix, float* read);
/* the gradient of mix from that of read */
BT_API int bt_streams_mix_back(const bt_rows* of, const float* h, const float* w, const void* mix, const float* g_read, void* g_mix);
/* the gradient of h from that of read and up to two more of x (g_x1 may be NULL) */
BT_API int bt_streams_back(const bt_rows* of, const float* h, const float* w, const void* mix, const float* g_read, const void* g_x0,
                           const void* g_x1, float* g_h);

#ifdef __cplusplus
}
#endif
