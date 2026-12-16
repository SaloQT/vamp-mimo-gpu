/* Clean-room cross-vendor GPU MIMO detector C ABI (Vulkan / DX12 / Metal). */
#ifndef VAMP_MIMO_GPU_H
#define VAMP_MIMO_GPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VampMimoHandle VampMimoHandle;

/* Constellation IDs */
#define VAMP_CONST_BPSK   0u
#define VAMP_CONST_QPSK   1u
#define VAMP_CONST_16QAM  2u
#define VAMP_CONST_64QAM  3u
#define VAMP_CONST_256QAM 4u

/* Solver Backend IDs */
#define VAMP_BACKEND_CG_VAMP    0u /* Matrix-free Lanczos+PCG (N <= 256) */
#define VAMP_BACKEND_EIGEN_VAMP 1u /* Exact Jacobi eigensolver + Local-ML (even N <= 128) */
#define VAMP_BACKEND_SLOT_VAMP  2u /* Channel-pinned 14-symbol LDS-GEMM VAMP (even N <= 64) */
#define VAMP_BACKEND_EP         3u /* In-place LDS Cholesky Expectation Propagation (N <= 64) */

VampMimoHandle* vamp_mimo_create(void);
void vamp_mimo_destroy(VampMimoHandle* handle);

size_t vamp_mimo_device_name(
    const VampMimoHandle* handle,
    char* out_buf,
    size_t buf_len
);

/*
 * Batched GPU detection on real-equivalent channels:
 *   a_mats: [num_channels, m_real, n_real] float32 row-major
 *   y_vecs: [num_channels * syms_per_channel, m_real] float32 row-major
 *   out_bits: [num_symbols * n_real * bits_per_real] uint8 (0 or 1)
 *   out_llrs: [num_symbols * n_real * bits_per_real] float32 (log(P(b=1)/P(b=0)))
 *   out_compute_ms: optional pointer receiving pure GPU compute milliseconds
 * Returns 0 on success, negative error code on failure.
 */
int32_t vamp_mimo_detect_batch(
    const VampMimoHandle* handle,
    const float* a_mats,
    const float* y_vecs,
    uint32_t m_real,
    uint32_t n_real,
    uint32_t num_channels,
    uint32_t syms_per_channel,
    float sigma_w2,
    uint32_t constellation_id,
    uint32_t subcube_k,
    uint32_t backend_id,
    uint8_t* out_bits,
    float* out_llrs,
    double* out_compute_ms
);

#ifdef __cplusplus
}
#endif

#endif /* VAMP_MIMO_GPU_H */
