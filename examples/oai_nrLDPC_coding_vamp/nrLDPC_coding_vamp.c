/*
 * SPDX-License-Identifier: MIT OR Apache-2.0 OR LGPL-3.0-or-later
 *
 * OpenAirInterface (OAI) `nrLDPC_coding` shared-library plugin backed by `vamp-mimo-gpu`
 * (cross-vendor Vulkan / Apple Metal / DX12 GPU offload, zero CUDA lock-in).
 *
 * Build as `libldpc_vamp.so` and load into OAI via:
 *   ldpctest -v _vamp -l8448 -n300 -S64 -s10
 *   nr_ulsim  ... --loader.ldpc.shlibversion _vamp
 *   nr_dlsim  ... --loader.ldpc.shlibversion _vamp
 *   nr-softmodem ... --loader.ldpc.shlibversion _vamp
 *
 * Offloads ALL 3GPP TS 38.212 BG1 & BG2 lifting sizes (Z = 2..384) in a single GPU submit per TB:
 *   Bit De-Interleave (Q_m) -> Circular-Buffer RV0-RV3 HARQ Combining (VRAM per harq_unique_pid)
 *   -> JIT Layered QC-LDPC -> Inline GPU CRC-24A/B/16 -> OAI MSB-first byte output (`tbp->c`).
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#include "vamp_mimo_gpu.h"

#ifdef VAMP_OAI_STANDALONE_MOCK
#include "oai_abi_stub.h"
#else
#include "openair1/PHY/CODING/coding_defs.h"
#include "openair1/PHY/CODING/nrLDPC_coding/nrLDPC_coding_interface.h"
#include "openair1/PHY/CODING/nrLDPC_decoder/nrLDPCdecoder_defs.h"
#include "common/utils/LOG/log.h"
#endif

#ifndef VAMP_LOG_I
#ifdef LOG_I
#define VAMP_LOG_I(fmt, ...) LOG_I(PHY, "[ldpc_vamp] " fmt "\n", ##__VA_ARGS__)
#define VAMP_LOG_W(fmt, ...) LOG_W(PHY, "[ldpc_vamp] " fmt "\n", ##__VA_ARGS__)
#define VAMP_LOG_E(fmt, ...) LOG_E(PHY, "[ldpc_vamp] " fmt "\n", ##__VA_ARGS__)
#else
#define VAMP_LOG_I(fmt, ...) fprintf(stderr, "[ldpc_vamp] INFO: " fmt "\n", ##__VA_ARGS__)
#define VAMP_LOG_W(fmt, ...) fprintf(stderr, "[ldpc_vamp] WARN: " fmt "\n", ##__VA_ARGS__)
#define VAMP_LOG_E(fmt, ...) fprintf(stderr, "[ldpc_vamp] ERR : " fmt "\n", ##__VA_ARGS__)
#endif
#endif

static VampMimoHandle* g_vamp_handle = NULL;
static float g_vamp_llr_scale = 0.25f;
static float g_vamp_nms_alpha = 0.75f;

#if !defined(_WIN32) && !defined(VAMP_OAI_STANDALONE_MOCK)
static void* g_cpu_ldpc_so = NULL;
static nrLDPC_coding_interface_t g_cpu_ldpc_itf = {0};

static void load_cpu_fallback_once(int max_num_pxsch) {
    if (g_cpu_ldpc_so != NULL) {
        return;
    }
    g_cpu_ldpc_so = dlopen("libldpc.so", RTLD_LAZY | RTLD_LOCAL);
    if (!g_cpu_ldpc_so) {
        VAMP_LOG_W("Could not dlopen libldpc.so for encoder/fallback: %s", dlerror());
        return;
    }
    g_cpu_ldpc_itf.nrLDPC_coding_init =
        (nrLDPC_coding_init_t*)dlsym(g_cpu_ldpc_so, "nrLDPC_coding_init");
    g_cpu_ldpc_itf.nrLDPC_coding_shutdown =
        (nrLDPC_coding_shutdown_t*)dlsym(g_cpu_ldpc_so, "nrLDPC_coding_shutdown");
    g_cpu_ldpc_itf.nrLDPC_coding_decoder =
        (nrLDPC_coding_decoder_t*)dlsym(g_cpu_ldpc_so, "nrLDPC_coding_decoder");
    g_cpu_ldpc_itf.nrLDPC_coding_encoder =
        (nrLDPC_coding_encoder_t*)dlsym(g_cpu_ldpc_so, "nrLDPC_coding_encoder");
    if (g_cpu_ldpc_itf.nrLDPC_coding_init) {
        (void)g_cpu_ldpc_itf.nrLDPC_coding_init(max_num_pxsch);
    }
}
#endif

static uint8_t reverse_byte(uint8_t b) {
    b = (uint8_t)(((b & 0xF0u) >> 4) | ((b & 0x0Fu) << 4));
    b = (uint8_t)(((b & 0xCCu) >> 2) | ((b & 0x33u) << 2));
    b = (uint8_t)(((b & 0xAAu) >> 1) | ((b & 0x55u) << 1));
    return b;
}

static uint32_t vamp_crc_for_tb(uint32_t c_cbs, uint32_t tbs_a) {
    if (c_cbs > 1u) {
        return VAMP_CRC_24B;
    }
    return (tbs_a > 3824u) ? VAMP_CRC_24A : VAMP_CRC_16;
}

static int32_t ensure_vamp_initialized(void) {
    if (g_vamp_handle != NULL) {
        return 0;
    }
    const char* env_scale = getenv("VAMP_OAI_LLR_SCALE");
    if (env_scale && env_scale[0] != '\0') {
        float v = strtof(env_scale, NULL);
        if (v > 0.0f) {
            g_vamp_llr_scale = v;
        }
    }
    const char* env_alpha = getenv("VAMP_OAI_NMS_ALPHA");
    if (env_alpha && env_alpha[0] != '\0') {
        float v = strtof(env_alpha, NULL);
        if (v > 0.0f && v <= 1.0f) {
            g_vamp_nms_alpha = v;
        }
    }
    g_vamp_handle = vamp_mimo_create();
    if (!g_vamp_handle) {
        VAMP_LOG_E("vamp_mimo_create() failed (no Vulkan/Metal/DX12 GPU available)");
        return -1;
    }
    char dev_name[256] = {0};
    (void)vamp_mimo_device_name(g_vamp_handle, dev_name, sizeof(dev_name));
    VAMP_LOG_I("Initialized GPU 5G NR LDPC offload on: %s (llr_scale=%.3f, alpha=%.2f)",
               dev_name, g_vamp_llr_scale, g_vamp_nms_alpha);
    return 0;
}

/* =========================== OAI Slot-Wise Interface =========================== */

int32_t nrLDPC_coding_init(int max_num_pxsch) {
    (void)max_num_pxsch;
    if (ensure_vamp_initialized() != 0) {
        return -1;
    }
#if !defined(_WIN32) && !defined(VAMP_OAI_STANDALONE_MOCK)
    load_cpu_fallback_once(max_num_pxsch);
#endif
    return 0;
}

int32_t nrLDPC_coding_shutdown(void) {
    if (g_vamp_handle != NULL) {
        vamp_mimo_destroy(g_vamp_handle);
        g_vamp_handle = NULL;
    }
#if !defined(_WIN32) && !defined(VAMP_OAI_STANDALONE_MOCK)
    if (g_cpu_ldpc_so != NULL) {
        if (g_cpu_ldpc_itf.nrLDPC_coding_shutdown) {
            (void)g_cpu_ldpc_itf.nrLDPC_coding_shutdown();
        }
        dlclose(g_cpu_ldpc_so);
        g_cpu_ldpc_so = NULL;
        memset(&g_cpu_ldpc_itf, 0, sizeof(g_cpu_ldpc_itf));
    }
#endif
    return 0;
}

int32_t nrLDPC_coding_decoder(nrLDPC_slot_decoding_parameters_t* slot_params) {
    if (!slot_params) {
        return -1;
    }
    if (ensure_vamp_initialized() != 0) {
        return -1;
    }

    for (int pusch_id = 0; pusch_id < slot_params->nb_TBs; pusch_id++) {
        nrLDPC_TB_decoding_parameters_t* tbp = &slot_params->TBs[pusch_id];
        if (!tbp || tbp->C == 0 || !tbp->llr || !tbp->c || !tbp->processedSegments) {
            continue;
        }
        const uint32_t k_prime = tbp->K - tbp->F;
        const uint32_t first_r_e2 =
            (tbp->first_rE2 < 0) ? 0u : ((uint32_t)tbp->first_rE2 > tbp->C ? tbp->C : (uint32_t)tbp->first_rE2);
        const uint32_t e1 = (tbp->E > 0) ? (uint32_t)tbp->E : 0u;
        const uint32_t e2 = (tbp->E2 > 0) ? (uint32_t)tbp->E2 : e1;
        const uint32_t crc_type = vamp_crc_for_tb(tbp->C, tbp->A);

        uint8_t cb_pass[NR_LDPC_MAX_NUM_CB];
        uint32_t passed_cbs = 0;
        double gpu_ms = 0.0;

        int32_t rc = vamp_mimo_decode_nr_ldpc_harq_slot(
            g_vamp_handle,
            (uint32_t)tbp->BG,
            tbp->Z,
            k_prime,
            tbp->C,
            first_r_e2,
            e1,
            e2,
            (uint32_t)tbp->Qm,
            (uint32_t)(tbp->rv_index & 3u),
            tbp->tbslbrm,
            tbp->harq_unique_pid,
            tbp->d_to_be_cleared ? 1u : 0u,
            (const int16_t*)tbp->llr,
            -1.0f, /* OAI convention: positive LLR = bit 0 -> negate for Sionna-sign GPU kernel */
            g_vamp_llr_scale,
            (uint32_t)(tbp->max_ldpc_iterations > 0 ? tbp->max_ldpc_iterations : 12u),
            g_vamp_nms_alpha,
            crc_type,
            VAMP_HARQ_OUT_OAI_MSB8 | VAMP_HARQ_ZERO_FAILED_CB,
            tbp->c,
            cb_pass,
            &passed_cbs,
            &gpu_ms);

        if (rc == 0) {
            *tbp->processedSegments = passed_cbs;
            for (uint32_t r = 0; r < tbp->C && r < NR_LDPC_MAX_NUM_CB; r++) {
                tbp->decodeSuccess[r] = (cb_pass[r] != 0);
            }
        } else {
            VAMP_LOG_W("GPU HARQ decode returned %d for BG%u Z=%u K'=%u C=%u; falling back/zeroing",
                       rc, (unsigned)tbp->BG, tbp->Z, k_prime, tbp->C);
#if !defined(_WIN32) && !defined(VAMP_OAI_STANDALONE_MOCK)
            if (g_cpu_ldpc_itf.nrLDPC_coding_decoder) {
                nrLDPC_slot_decoding_parameters_t single_slot = *slot_params;
                single_slot.nb_TBs = 1;
                single_slot.TBs = tbp;
                (void)g_cpu_ldpc_itf.nrLDPC_coding_decoder(&single_slot);
                continue;
            }
#endif
            *tbp->processedSegments = 0;
            for (uint32_t r = 0; r < tbp->C && r < NR_LDPC_MAX_NUM_CB; r++) {
                tbp->decodeSuccess[r] = false;
            }
            memset(tbp->c, 0, (size_t)tbp->C * (size_t)(tbp->K >> 3));
        }
    }
    return 0;
}

int32_t nrLDPC_coding_encoder(nrLDPC_slot_encoding_parameters_t* slot_params) {
#if !defined(_WIN32) && !defined(VAMP_OAI_STANDALONE_MOCK)
    if (g_cpu_ldpc_itf.nrLDPC_coding_encoder) {
        return g_cpu_ldpc_itf.nrLDPC_coding_encoder(slot_params);
    }
#endif
    (void)slot_params;
    return -1;
}

/* ========================= OAI Segment-Wise Interface (ldpctest) ========================= */

int32_t LDPCinit(void) {
    return ensure_vamp_initialized();
}

int32_t LDPCshutdown(void) {
    if (g_vamp_handle != NULL) {
        vamp_mimo_destroy(g_vamp_handle);
        g_vamp_handle = NULL;
    }
    return 0;
}

int32_t LDPCdecoder(
    t_nrLDPC_dec_params* p_decParams,
    int8_t* p_llr,
    uint8_t* p_out,
    t_nrLDPC_time_stats* p_profiler,
    decode_abort_t* ab
) {
    (void)p_profiler;
    (void)ab;
    if (!p_decParams || !p_llr || !p_out) {
        return -1;
    }
    if (ensure_vamp_initialized() != 0) {
        return -1;
    }

    const uint32_t bg = (uint32_t)p_decParams->BG;
    const uint32_t z = (uint32_t)p_decParams->Z;
    const uint32_t kc = (bg == 2u) ? 52u : 68u;
    const uint32_t kb = (bg == 2u) ? 10u : 22u;
    const uint32_t k_full = kb * z;
    const uint32_t k_prime = (p_decParams->Kprime > 0 && p_decParams->Kprime <= (int)k_full)
                                 ? (uint32_t)p_decParams->Kprime
                                 : k_full;
    if (k_prime <= 2u * z) {
        return p_decParams->numMaxIter;
    }
    const uint32_t sys_tx = k_prime - 2u * z;
    const uint32_t par_tx = (kc - kb) * z;
    const uint32_t n_tx = sys_tx + par_tx;

    /* Compact OAI mother buffer [0..2Z punctured | 2Z..K' sys | K'..K filler | K..Kc*Z parity]
     * into vamp-mimo-gpu compact TX LLRs [sys | parity] with sign flip (OAI + = 0 -> Sionna + = 1). */
    int8_t compact_llr[68 * 384];
    for (uint32_t i = 0; i < sys_tx; i++) {
        int v = -(int)p_llr[2u * z + i];
        compact_llr[i] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
    }
    for (uint32_t i = 0; i < par_tx; i++) {
        int v = -(int)p_llr[k_full + i];
        compact_llr[sys_tx + i] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
    }

    const uint32_t words_per_cw = (k_prime + 31u) / 32u;
    uint32_t packed_lsb[272];
    uint8_t converged = 0;
    double gpu_ms = 0.0;

    int32_t rc = vamp_mimo_decode_nr_ldpc_i8_packed(
        g_vamp_handle,
        bg,
        k_prime,
        n_tx,
        compact_llr,
        g_vamp_llr_scale,
        1u,
        (uint32_t)p_decParams->numMaxIter,
        g_vamp_nms_alpha,
        packed_lsb,
        &converged,
        &gpu_ms);
    if (rc != 0) {
        return p_decParams->numMaxIter;
    }

    if (p_decParams->outMode == nrLDPC_outMode_BIT) {
        const uint32_t n_bytes = (k_full + 7u) / 8u;
        memset(p_out, 0, n_bytes);
        for (uint32_t w = 0; w < words_per_cw; w++) {
            uint32_t val = packed_lsb[w];
            for (uint32_t b = 0; b < 4u; b++) {
                uint32_t bi = w * 4u + b;
                if (bi >= n_bytes) {
                    break;
                }
                p_out[bi] = reverse_byte((uint8_t)((val >> (8u * b)) & 0xffu));
            }
        }
    } else {
        for (uint32_t i = 0; i < k_prime; i++) {
            p_out[i] = (uint8_t)((packed_lsb[i >> 5] >> (i & 31u)) & 1u);
        }
    }

    if (p_decParams->check_crc) {
        bool ok = p_decParams->check_crc(p_out, p_decParams->Kprime, p_decParams->crc_type);
        return ok ? 1 : p_decParams->numMaxIter;
    }
    return converged ? 1 : p_decParams->numMaxIter;
}
