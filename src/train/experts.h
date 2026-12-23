/* src/train/experts.h - the C ABI of libbasalt_train.so: a pack's frozen routed experts with a backward pass.
 *
 * One engine per process, one call at a time (calls lock).  A call returns 0, or -1 with the reason in bt_error.  Every call is
 * synchronous: the inputs must be complete on entry and the outputs are complete on return.  `device` names where x, y, g_y and g_x live:
 * -1 host memory, else a CUDA ordinal given to bt_attach.  All are contiguous FP32; ids, weights and g_w are always host memory. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#define BT_API __attribute__((visibility("default")))

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bt_engine bt_engine;

/* Maps the pack.  `threads` CPU workers, calls of at most `max_tokens` tokens with at most `max_k` experts each.  NULL on failure. */
BT_API bt_engine* bt_open(const char* pack, int threads, int64_t max_tokens, int64_t max_k, char* err, size_t err_bytes);
/* Reads the experts from now on out of the engine's RAM copy, `file` = /proc/<engine>/fd/<its INFO experts_fd>, once every checksum is
 * right.  -1: it is not this pack's or not whole; the experts then come from the pack as before. */
BT_API int bt_ram(bt_engine* e, const char* file);
BT_API void bt_close(bt_engine* e);
BT_API const char* bt_error(const bt_engine* e);
/* out = {layers, experts a layer, n_embd, n_ff} */
BT_API int bt_shape(const bt_engine* e, int64_t out[4]);
/* out = {ggml type of gate and up, ggml type of down, bytes of one expert} */
BT_API int bt_layer(const bt_engine* e, int64_t layer, int64_t out[3]);

/* Loads the experts with home[layer * n_expert + expert] == c into the memory of devices[c]; the others (home < 0) stay in the file's
 * mapping and are computed by the CPU or streamed to a card.  bt_release frees every byte of device and pinned memory; calls then run on
 * the CPU alone until the next bt_attach. */
BT_API int bt_attach(bt_engine* e, int n_cards, const int* devices, const int8_t* home);
BT_API int bt_release(bt_engine* e);

/* `then`: the layer of the call after this one, -1: not known.  The cards stream the experts it is expected to want while the caller computes. */
/* y[t] = sum_j weights[t, j] * E(ids[t, j])(x[t]),  E(x) = down . (silu(gate . x) * (up . x)) */
BT_API int bt_forward(bt_engine* e, int64_t layer, int64_t T, int64_t k, const int32_t* ids, const float* weights, const float* x,
                      float* y, int device, int64_t then);
/* The vector-Jacobian product: g_x[t] = (dy[t] / dx[t])^T g_y[t],  g_w[t, j] = <g_y[t], E(ids[t, j])(x[t])> */
BT_API int bt_backward(bt_engine* e, int64_t layer, int64_t T, int64_t k, const int32_t* ids, const float* weights, const float* x,
                       const float* g_y, float* g_x, float* g_w, int device, int64_t then);

/* A watch over the process, once: when no bt_beat follows a bt_beat(1) for `seconds`, every thread's native stack goes to stderr (after
 * SIGUSR1, where the caller may print its own) and the process starts its command again, the third time it ends with code 1.  Neither
 * call needs a lock of the caller's.  bt_beat(0): nothing runs. */
BT_API void bt_guard(double seconds);
BT_API void bt_beat(int running);

/* One expert's weights as FP32: gate_up [2 * n_ff][n_embd] (gate rows first), down [n_embd][n_ff]. */
BT_API int bt_weights(bt_engine* e, int64_t layer, int64_t expert, float* gate_up, float* down);
/* Counters since bt_open: out[2 * i] seconds, out[2 * i + 1] rows or bytes, for i = CPU experts (rows), then for each of two cards its
 * run (rows), its streamed experts (bytes), and whole calls (tokens).  n = doubles written. */
BT_API int bt_stats(const bt_engine* e, double* out, int n);

#ifdef __cplusplus
}
#endif
