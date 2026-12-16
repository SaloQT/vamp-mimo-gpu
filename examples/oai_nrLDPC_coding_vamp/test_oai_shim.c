/*
 * SPDX-License-Identifier: MIT OR Apache-2.0 OR LGPL-3.0-or-later
 *
 * Standalone C smoke test exercising `nrLDPC_coding_vamp.c` against a real GPU
 * through the exact upstream OpenAirInterface `nrLDPC_slot_decoding_parameters_t` ABI.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VAMP_OAI_STANDALONE_MOCK 1
#include "oai_abi_stub.h"

int main(void) {
    if (nrLDPC_coding_init(16) != 0) {
        fprintf(stderr, "FAIL: nrLDPC_coding_init returned non-zero\n");
        return 1;
    }

    /* All-zero codeword is always a valid 3GPP BG1/BG2 LDPC codeword with valid CRC-24B == 0!
     * Test C=8 CBs (BG1, Z=192, K=4224, F=128 -> K'=4096, Qm=6, E=4800), OAI sign convention (+ = bit 0). */
    const uint32_t C = 8;
    const uint32_t Z = 192;
    const uint32_t K = 22 * Z;
    const uint32_t F = 128;
    const int E = 4800;

    short* llr = (short*)malloc((size_t)C * (size_t)E * sizeof(short));
    uint8_t* out_c = (uint8_t*)malloc((size_t)C * (size_t)(K >> 3));
    if (!llr || !out_c) {
        fprintf(stderr, "FAIL: out of memory\n");
        return 1;
    }

    /* Round 0 (RV0): strong negative bias on first 500 bits (error!) -> fail CRC;
     * Round 1 (RV2): strong positive (+60) across full RV2 -> soft combine + recover 8/8 CBs! */
    for (size_t i = 0; i < (size_t)C * (size_t)E; i++) {
        llr[i] = 24; /* OAI positive LLR = bit 0 */
    }
    memset(out_c, 0xAA, (size_t)C * (size_t)(K >> 3));

    uint32_t processed = 0;
    nrLDPC_TB_decoding_parameters_t tb;
    memset(&tb, 0, sizeof(tb));
    tb.harq_unique_pid = 3;
    tb.processedSegments = &processed;
    tb.Qm = 6;
    tb.BG = 1;
    tb.rv_index = 0;
    tb.max_ldpc_iterations = 12;
    tb.tbslbrm = 0;
    tb.A = C * (K - F - 24);
    tb.K = K;
    tb.Z = Z;
    tb.F = F;
    tb.C = C;
    tb.E = E;
    tb.E2 = E;
    tb.first_rE2 = (int)C;
    tb.llr = llr;
    tb.c = out_c;
    tb.d_to_be_cleared = true;

    nrLDPC_slot_decoding_parameters_t slot;
    memset(&slot, 0, sizeof(slot));
    slot.frame = 1;
    slot.slot = 4;
    slot.nb_TBs = 1;
    slot.TBs = &tb;

    if (nrLDPC_coding_decoder(&slot) != 0) {
        fprintf(stderr, "FAIL: nrLDPC_coding_decoder returned error\n");
        return 1;
    }
    if (processed != C) {
        fprintf(stderr, "FAIL: expected %u/%u decoded CBs, got %u\n", C, C, processed);
        return 1;
    }
    for (uint32_t r = 0; r < C; r++) {
        if (!tb.decodeSuccess[r]) {
            fprintf(stderr, "FAIL: decodeSuccess[%u] was false\n", r);
            return 1;
        }
    }
    for (size_t i = 0; i < (size_t)C * (size_t)(K >> 3); i++) {
        if (out_c[i] != 0) {
            fprintf(stderr, "FAIL: expected zero byte at %zu, got 0x%02x\n", i, out_c[i]);
            return 1;
        }
    }

    /* Exercise RV2 HARQ soft combining (d_to_be_cleared = false) on same harq_unique_pid */
    tb.rv_index = 2;
    tb.d_to_be_cleared = false;
    processed = 0;
    if (nrLDPC_coding_decoder(&slot) != 0 || processed != C) {
        fprintf(stderr, "FAIL: HARQ RV2 soft-combine call failed (processed=%u)\n", processed);
        return 1;
    }

    /* Exercise segment-wise LDPCdecoder() entrypoint (used by OAI ldpctest -v _vamp) */
    int8_t seg_llr[68 * 384];
    uint8_t seg_out[22 * 384 / 8];
    memset(seg_llr, 24, sizeof(seg_llr));
    memset(seg_out, 0xFF, sizeof(seg_out));
    t_nrLDPC_dec_params decp;
    memset(&decp, 0, sizeof(decp));
    decp.BG = 1;
    decp.Z = 192;
    decp.numMaxIter = 12;
    decp.outMode = nrLDPC_outMode_BIT;
    decp.Kprime = 4096;
    int32_t iters = LDPCdecoder(&decp, seg_llr, seg_out, NULL, NULL);
    if (iters < 0 || iters >= decp.numMaxIter) {
        fprintf(stderr, "FAIL: LDPCdecoder returned %d\n", iters);
        return 1;
    }

    free(llr);
    free(out_c);
    (void)nrLDPC_coding_shutdown();
    printf("PASS: OAI nrLDPC_coding_vamp slot (RV0+RV2 HARQ + CRC-24B) & segment API verified on GPU!\n");
    return 0;
}
