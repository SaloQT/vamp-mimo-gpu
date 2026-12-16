/*
 * SPDX-License-Identifier: MIT OR Apache-2.0 OR LGPL-3.0-or-later
 *
 * Minimal ABI-compatible standalone stub replicating upstream OpenAirInterface
 * `openair1/PHY/CODING/nrLDPC_coding/nrLDPC_coding_interface.h` for offline C compilation
 * and hardware smoke testing without cloning the full OAI tree.
 */
#ifndef VAMP_OAI_ABI_STUB_H
#define VAMP_OAI_ABI_STUB_H

#include <stdbool.h>
#include <stdint.h>

#define NR_LDPC_MAX_NUM_CB 152

typedef struct { int _unused; } tpool_t;
typedef struct { int _unused; } decode_abort_t;
typedef struct { uint64_t diff; } time_single_t;
typedef struct { int _unused; } t_nrLDPC_time_stats;

typedef enum {
    nrLDPC_outMode_BIT = 0,
    nrLDPC_outMode_BITINT8 = 1,
    nrLDPC_outMode_LLRINT8 = 2
} e_nrLDPC_outMode;

typedef struct {
    uint8_t BG;
    uint16_t Z;
    uint8_t R;
    uint8_t numMaxIter;
    e_nrLDPC_outMode outMode;
    int Kprime;
    uint8_t crc_type;
    bool (*check_crc)(uint8_t* decoded_bytes, uint32_t n, uint8_t crc_type);
} t_nrLDPC_dec_params;

typedef struct nrLDPC_TB_decoding_parameters_s {
    uint32_t harq_unique_pid;
    uint32_t* processedSegments;

    uint16_t nb_rb;
    uint8_t Qm;
    uint8_t mcs;
    uint8_t nb_layers;

    uint8_t BG;
    uint8_t rv_index;
    uint8_t max_ldpc_iterations;
    decode_abort_t* abort_decode;

    uint32_t G;
    uint32_t tbslbrm;
    uint32_t A;
    uint32_t K;
    uint32_t Z;
    uint32_t F;

    uint32_t C;
    int E;
    uint8_t R;
    int E2;
    uint8_t R2;
    int first_rE2;
    short* llr;
    uint8_t* c;
    int16_t* d;
    bool d_to_be_cleared;
    bool decodeSuccess[NR_LDPC_MAX_NUM_CB];
    time_single_t ts_ldpc_decode[NR_LDPC_MAX_NUM_CB];
} nrLDPC_TB_decoding_parameters_t;

typedef struct nrLDPC_slot_decoding_parameters_s {
    int frame;
    int slot;
    int nb_TBs;
    tpool_t* threadPool;
    nrLDPC_TB_decoding_parameters_t* TBs;
} nrLDPC_slot_decoding_parameters_t;

typedef struct nrLDPC_slot_encoding_parameters_s {
    int frame;
    int slot;
    int nb_TBs;
    tpool_t* threadPool;
    void* TBs;
} nrLDPC_slot_encoding_parameters_t;

int32_t nrLDPC_coding_init(int max_num_pxsch);
int32_t nrLDPC_coding_shutdown(void);
int32_t nrLDPC_coding_decoder(nrLDPC_slot_decoding_parameters_t* slot_params);
int32_t nrLDPC_coding_encoder(nrLDPC_slot_encoding_parameters_t* slot_params);

int32_t LDPCinit(void);
int32_t LDPCshutdown(void);
int32_t LDPCdecoder(
    t_nrLDPC_dec_params* p_decParams,
    int8_t* p_llr,
    uint8_t* p_out,
    t_nrLDPC_time_stats* p_profiler,
    decode_abort_t* ab
);

#endif /* VAMP_OAI_ABI_STUB_H */
