/*
 * SPDX-License-Identifier: MIT OR Apache-2.0 OR LGPL-3.0-or-later
 *
 * Clean-room cross-vendor GPU 5G NR PHY C ABI header (Vulkan / DX12 / Metal).
 *
 * This C ABI header is permissively dual-licensed under MIT, Apache-2.0, or
 * LGPL-3.0-or-later so external projects (including OpenAirInterface, srsRAN,
 * GNU Radio, and proprietary C/C++ stacks via dynamic shared-library loading
 * or dlopen) may freely include it and dynamically link against libvamp_mimo_gpu.
 *
 * The library implementation itself is dual-licensed under GNU LGPL-3.0-or-later
 * (see LICENSE and COPYING) and commercial licenses (see COMMERCIAL.md).
 */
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

/* Fused PHY Detector IDs (for vamp_mimo_phy_slot_rx) */
#define VAMP_PHY_DET_SLOT_MMSE 0u
#define VAMP_PHY_DET_SLOT_VAMP 1u
#define VAMP_PHY_DET_EP        2u

/* 3GPP TS 38.212 Sec 5.1 CRC types */
#define VAMP_CRC_NONE 0u
#define VAMP_CRC_24A  1u
#define VAMP_CRC_24B  2u
#define VAMP_CRC_16   3u

/* Output bit-packing flags for vamp_mimo_decode_nr_ldpc_harq_slot */
#define VAMP_HARQ_OUT_LSB32       0u /* [num_cbs * ceil(k_prime / 32)] little-endian uint32_t */
#define VAMP_HARQ_OUT_OAI_MSB8    1u /* [num_cbs * (K / 8)] MSB-first bytes (OAI layout) */
#define VAMP_HARQ_ZERO_FAILED_CB  2u /* Zero failed CB output bytes (OAI convention) */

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

/*
 * Batched GPU Normalized Min-Sum LDPC Belief-Propagation decoder.
 *   check_ptr: [m + 1], edge_var: [num_edges], var_ptr: [n + 1], var_edges: [num_edges]
 *   in_llrs: [num_codewords * n] float32 (log(P(b=1)/P(b=0)))
 *   out_bits: [num_codewords * n] uint8 (0 or 1)
 *   out_converged: optional [num_codewords] uint8 (0 or 1)
 */
int32_t vamp_mimo_decode_ldpc_batch(
    const VampMimoHandle* handle,
    const uint32_t* check_ptr,
    const uint32_t* edge_var,
    const uint32_t* var_ptr,
    const uint32_t* var_edges,
    uint32_t n,
    uint32_t m,
    uint32_t num_edges,
    const float* in_llrs,
    uint32_t num_codewords,
    uint32_t max_iters,
    float norm_factor,
    uint8_t* out_bits,
    uint8_t* out_converged,
    double* out_compute_ms
);

/*
 * Native 3GPP TS 38.212 5G NR Layered Quasi-Cyclic LDPC decoder (BG1 & BG2, float32 LLRs).
 * Accepts compact rate-matched in_llrs ([num_codewords * n_tx], log(P(b=1)/P(b=0))) directly
 * with zero host 2*Z / filler expansion and writes decoded info bits ([num_codewords * k]).
 * bg_id: 0 = auto (TS 38.212 Sec 5.2.2), 1 = BG1, 2 = BG2.
 */
int32_t vamp_mimo_decode_nr_ldpc_f32(
    const VampMimoHandle* handle,
    uint32_t bg_id,
    uint32_t k,
    uint32_t n_tx,
    const float* in_llrs,
    uint32_t num_codewords,
    uint32_t max_iters,
    float norm_factor,
    uint8_t* out_info_bits,
    uint8_t* out_converged,
    double* out_compute_ms
);

/*
 * Native 3GPP TS 38.212 5G NR Layered Quasi-Cyclic LDPC decoder (BG1 & BG2, 8-bit int8 LLRs).
 * Accepts compact 8-bit quantized rate-matched in_llrs_i8 (llr_f32 = i8 * llr_scale, 4x less
 * PCIe & VRAM bandwidth) and writes decoded info bits ([num_codewords * k]).
 */
int32_t vamp_mimo_decode_nr_ldpc_i8(
    const VampMimoHandle* handle,
    uint32_t bg_id,
    uint32_t k,
    uint32_t n_tx,
    const int8_t* in_llrs_i8,
    float llr_scale,
    uint32_t num_codewords,
    uint32_t max_iters,
    float norm_factor,
    uint8_t* out_info_bits,
    uint8_t* out_converged,
    double* out_compute_ms
);

/*
 * Native 3GPP TS 38.212 5G NR Layered Quasi-Cyclic LDPC decoder (BG1 & BG2, 8-bit int8 LLRs,
 * 32-bit packed output bits, zero CPU bit-unpacking).
 * Writes [num_codewords * ((k + 31) / 32)] little-endian uint32_t words into out_packed_words.
 */
int32_t vamp_mimo_decode_nr_ldpc_i8_packed(
    const VampMimoHandle* handle,
    uint32_t bg_id,
    uint32_t k,
    uint32_t n_tx,
    const int8_t* in_llrs_i8,
    float llr_scale,
    uint32_t num_codewords,
    uint32_t max_iters,
    float norm_factor,
    uint32_t* out_packed_words,
    uint8_t* out_converged,
    double* out_compute_ms
);

/*
 * Fused 1-submit GPU 3GPP TS 38.212 HARQ slot decoder:
 *   Bit De-Interleave (Q_m) -> Circular-Buffer RV0-RV3 HARQ Soft Combining (persistent VRAM per
 *   harq_pid) -> JIT Layered QC-LDPC -> Inline GPU CRC-24A/B/16 -> LSB32 or OAI MSB-first bytes.
 *
 * in_f_i16: [first_r_e2 * e1 + (num_cbs - first_r_e2) * e2] interleaved int16_t channel LLRs.
 * sign_scale: -1.0f for OAI/3GPP (positive = bit 0), +1.0f for Sionna (positive = bit 1).
 * out_bytes_or_u32: [num_cbs * (K / 8)] uint8_t if VAMP_HARQ_OUT_OAI_MSB8, else
 *   [num_cbs * ceil(k_prime / 32)] uint32_t.
 */
int32_t vamp_mimo_decode_nr_ldpc_harq_slot(
    const VampMimoHandle* handle,
    uint32_t bg_id,
    uint32_t z,
    uint32_t k_prime,
    uint32_t num_cbs,
    uint32_t first_r_e2,
    uint32_t e1,
    uint32_t e2,
    uint32_t q_m,
    uint32_t rv_index,
    uint32_t tbs_lbrm,
    uint32_t harq_pid,
    uint32_t clear_harq,
    const int16_t* in_f_i16,
    float sign_scale,
    float llr_scale,
    uint32_t max_iters,
    float norm_factor,
    uint32_t crc_type,
    uint32_t flags,
    void* out_bytes_or_u32,
    uint8_t* out_crc_pass,
    uint32_t* out_passed_cbs,
    double* out_compute_ms
);

/*
 * Batched GPU OFDM DMRS Channel Estimator (Orthogonal DFT LS + Frequency Wiener/LMMSE or Linear).
 * All complex buffers use interleaved [re, im] float32 layout (binary-compatible with complex64).
 * out_h_est_c and out_a_est_real may individually be NULL.
 */
int32_t vamp_mimo_estimate_channel_ofdm(
    const VampMimoHandle* handle,
    const float* y_pilots,
    const float* pilot_mat,
    const float* w_freq,
    uint32_t m_rx,
    uint32_t n_tx,
    uint32_t l_pilots,
    uint32_t n_pilots,
    uint32_t n_sc,
    uint32_t num_slots,
    float inv_pilot_energy,
    float real_scale,
    float* out_h_est_c,
    float* out_a_est_real,
    double* out_compute_ms
);

/*
 * Fused end-to-end GPU-resident 5G OFDM PHY receiver (zero host round-trips):
 *   DMRS ChEst -> Soft-Output MIMO -> Wideband Frequency Deinterleave -> LDPC BP.
 * override_a_real, out_converged, out_h_est_c, out_cw_llrs, and out_stage_ms ([3] double:
 * [chest_ms, mimo_ms, ldpc_ms]) may individually be NULL.
 */
int32_t vamp_mimo_phy_slot_rx(
    const VampMimoHandle* handle,
    const float* y_pilots,
    const float* pilot_mat,
    const float* w_freq,
    const float* y_data_real,
    const float* override_a_real,
    const uint32_t* check_ptr,
    const uint32_t* edge_var,
    const uint32_t* var_ptr,
    const uint32_t* var_edges,
    uint32_t n_code,
    uint32_t m_checks,
    uint32_t num_edges,
    uint32_t m_rx,
    uint32_t n_tx,
    uint32_t l_pilots,
    uint32_t n_pilots,
    uint32_t n_sc,
    uint32_t syms_per_slot,
    uint32_t num_slots,
    uint32_t sc_per_cw,
    float inv_pilot_energy,
    float real_scale,
    float sigma_w2,
    uint32_t constellation_id,
    uint32_t phy_detector_id,
    uint32_t ldpc_iters,
    float ldpc_norm,
    uint8_t* out_decoded_bits,
    uint8_t* out_converged,
    float* out_h_est_c,
    float* out_cw_llrs,
    double* out_stage_ms
);

#ifdef __cplusplus
}
#endif

#endif /* VAMP_MIMO_GPU_H */
