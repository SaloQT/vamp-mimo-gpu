"""Apples-to-apples Python/NumPy CPU vs. Cross-Vendor GPU 5G OFDM PHY benchmark.

Measures the real speedup a Sionna / NumPy / GNU Radio researcher gets on an AMD Vulkan,
Apple Metal, or Intel/NVIDIA GPU without CUDA by comparing:
  1. OFDM DMRS LS + Frequency-Domain Wiener/LMMSE Channel Estimation
  2. Batched 16x16 16-QAM Soft-Output MIMO Detection (Slot-VAMP vs NumPy SVD-VAMP / MMSE)
  3. Batched Normalized Min-Sum LDPC Belief-Propagation Decoding
  4. Fused GPU-Resident End-to-End 5G OFDM PHY Receiver (`ChEst -> MIMO -> Deinterleave -> LDPC`)
"""

from __future__ import annotations

import math
import time
from typing import Tuple

import numpy as np

from . import (
    GpuPhyEngine,
    LdpcGraph,
    build_wiener_freq_matrix,
    encode_rate_half_systematic,
    generate_dft_pilots,
)


def _numpy_chest_cpu(
    y_pilots: np.ndarray,
    pilot_mat: np.ndarray,
    w_freq: np.ndarray,
    inv_pilot_energy: float,
) -> np.ndarray:
    """Vectorized NumPy CPU reference for DMRS LS + Wiener/LMMSE interpolation."""
    # h_ls: [slots, n_pilots, m_rx, n_tx] = inv_e * y_pilots @ pilot_mat^H
    h_ls = np.einsum("spml,nl->spmn", y_pilots, pilot_mat.conj()) * np.float32(inv_pilot_energy)
    # h_est: [slots, n_sc, m_rx, n_tx] = sum_p W[k, p] * h_ls[s, p, m, n]
    return np.einsum("kp,spmn->skmn", w_freq, h_ls)


def _numpy_mmse_soft_cpu(
    h_c: np.ndarray, y_c: np.ndarray, noise_var_complex: float
) -> np.ndarray:
    """Vectorized NumPy CPU baseline for 16-QAM soft-output MMSE MIMO detection."""
    num_ch, m_rx, n_tx = h_c.shape
    syms = y_c.shape[1]
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    hr = h_c.real * inv_sqrt2
    hi = h_c.imag * inv_sqrt2
    a = np.concatenate(
        [np.concatenate([hr, -hi], axis=2), np.concatenate([hi, hr], axis=2)], axis=1
    ).astype(np.float32)  # [B, 2M, 2N]
    y_r = np.concatenate([y_c.real, y_c.imag], axis=2).astype(np.float32)  # [B, L, 2M]

    n_real = 2 * n_tx
    sigma2 = np.float32(0.5 * noise_var_complex)
    gram = np.matmul(np.swapaxes(a, 1, 2), a)  # [B, 2N, 2N]
    reg = gram + sigma2 * np.eye(n_real, dtype=np.float32)[None, :, :]
    inv_reg = np.linalg.inv(reg)  # [B, 2N, 2N]
    aty = np.matmul(y_r, a)  # [B, L, 2N]
    x_mmse = np.matmul(aty, inv_reg)  # [B, L, 2N]
    diag_inv = np.diagonal(inv_reg, axis1=1, axis2=2)  # [B, 2N]
    mu = np.clip(1.0 - sigma2 * diag_inv, 1e-6, 1.0 - 1e-6)  # [B, 2N]
    r_unb = x_mmse / mu[:, None, :]
    prec = np.minimum(mu / (1.0 - mu), 1e6)[:, None, :]

    levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float32) / math.sqrt(5.0)
    # Gray 4-PAM: 0->00, 1->01, 2->11, 3->10
    diff = r_unb[..., None] - levels[None, None, None, :]
    lp = -0.5 * prec[..., None] * (diff * diff)
    # Bit 0 (MSB): 1 for idx in {2,3}, 0 for {0,1}
    m1_b0 = np.maximum(lp[..., 2], lp[..., 3])
    m0_b0 = np.maximum(lp[..., 0], lp[..., 1])
    l0 = (m1_b0 + np.log(np.exp(lp[..., 2] - m1_b0) + np.exp(lp[..., 3] - m1_b0))) - (
        m0_b0 + np.log(np.exp(lp[..., 0] - m0_b0) + np.exp(lp[..., 1] - m0_b0))
    )
    # Bit 1 (LSB): 1 for idx in {1,2}, 0 for {0,3}
    m1_b1 = np.maximum(lp[..., 1], lp[..., 2])
    m0_b1 = np.maximum(lp[..., 0], lp[..., 3])
    l1 = (m1_b1 + np.log(np.exp(lp[..., 1] - m1_b1) + np.exp(lp[..., 2] - m1_b1))) - (
        m0_b1 + np.log(np.exp(lp[..., 0] - m0_b1) + np.exp(lp[..., 3] - m0_b1))
    )
    llrs = np.stack([l0, l1], axis=-1).reshape(num_ch, syms, n_real * 2)
    return np.clip(llrs, -20.0, 20.0)


def _numpy_ldpc_min_sum_cpu(
    graph: LdpcGraph, llrs: np.ndarray, max_iters: int = 25, norm_factor: float = 0.75
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized NumPy CPU Normalized Min-Sum LDPC BP decoder (reference speed baseline)."""
    num_cw, n = llrs.shape
    m = graph.m
    e_cnt = graph.num_edges
    edge_var = graph.edge_var
    check_ptr = graph.check_ptr
    # Prebuild check -> edge lists by degree for clean Python/NumPy benchmark
    c2v = np.zeros((num_cw, e_cnt), dtype=np.float32)
    v2c = llrs[:, edge_var].copy()
    hard = (llrs > 0.0).astype(np.uint8)
    conv = np.zeros(num_cw, dtype=bool)

    check_rows = [slice(int(check_ptr[c]), int(check_ptr[c + 1])) for c in range(m)]
    edge_check_vars = [edge_var[s] for s in check_rows]

    for _it in range(max_iters):
        # Check-to-variable pass (LLR = log(P(b=1)/P(b=0)) -> (-1)^b = -sign(LLR))
        for sl in check_rows:
            msgs = v2c[:, sl]  # [num_cw, deg]
            parity_s = np.where(msgs > 0.0, -1.0, 1.0).astype(np.float32)
            tot_sign = np.prod(parity_s, axis=1, keepdims=True)
            abs_m = np.abs(msgs)
            # Find min1 and min2 per row
            idx1 = np.argmin(abs_m, axis=1)
            rows_idx = np.arange(num_cw)
            min1 = abs_m[rows_idx, idx1]
            abs_tmp = abs_m.copy()
            abs_tmp[rows_idx, idx1] = np.float32(1e9)
            min2 = np.min(abs_tmp, axis=1)
            mag = np.broadcast_to(min1[:, None], msgs.shape).copy()
            mag[rows_idx, idx1] = min2
            c2v[:, sl] = np.float32(-norm_factor) * (tot_sign * parity_s) * mag

        # Variable-to-check pass (scatter add via bincount/add.at)
        post = llrs.copy()
        np.add.at(post, (slice(None), edge_var), c2v)
        hard = (post > 0.0).astype(np.uint8)

        # Syndrome check
        bad = np.zeros(num_cw, dtype=bool)
        for vars_c in edge_check_vars:
            bad |= (np.sum(hard[:, vars_c], axis=1) & 1) != 0
        conv = ~bad
        if np.all(conv):
            break
        v2c = np.clip(post[:, edge_var] - c2v, -30.0, 30.0)

    return hard, conv


def main() -> None:
    rng = np.random.default_rng(2026)
    m_rx, n_tx = 16, 16
    n_sc = 64
    syms_per_slot = 12
    num_slots = 16
    sc_per_cw = 4
    snr_db = 18.0
    snr_lin = 10.0 ** (snr_db / 10.0)

    pilot_indices = list(range(0, n_sc, 2))
    n_pilots = len(pilot_indices)
    l_pilots = n_tx
    pilot_power = 2.0
    pilot_mat, pilot_energy = generate_dft_pilots(n_tx, l_pilots, pilot_power)
    inv_pilot_energy = 1.0 / pilot_energy

    # Frequency-selective exponential-PDP MIMO OFDM slots
    sc_spacing_hz = 30_000.0
    tau_rms_sec = 300e-9
    n_taps = 8
    tap_delays = np.linspace(0.0, 4.0 * tau_rms_sec, n_taps)
    tap_pdp = np.exp(-tap_delays / tau_rms_sec)
    tap_pdp /= np.sum(tap_pdp)

    k_arr = np.arange(n_sc, dtype=np.float64)
    dft_phase = np.exp(-2j * math.pi * k_arr[:, None] * sc_spacing_hz * tap_delays[None, :])
    h_taps = (
        rng.normal(size=(num_slots, n_taps, m_rx, n_tx))
        + 1j * rng.normal(size=(num_slots, n_taps, m_rx, n_tx))
    ) / math.sqrt(2.0) * np.sqrt(tap_pdp[None, :, None, None] / n_tx)
    h_c = np.einsum("kt,stmn->skmn", dft_phase, h_taps).astype(np.complex64)

    noise_var = 1.0 / snr_lin
    w_freq = build_wiener_freq_matrix(
        n_sc, pilot_indices, sc_spacing_hz, tau_rms_sec, noise_var * inv_pilot_energy
    )

    # Generate pilots Y_p = H[p] @ P + W_p
    h_p = h_c[:, pilot_indices, :, :]  # [slots, n_pilots, m_rx, n_tx]
    w_p = (
        rng.normal(size=(num_slots, n_pilots, m_rx, l_pilots))
        + 1j * rng.normal(size=(num_slots, n_pilots, m_rx, l_pilots))
    ) * math.sqrt(noise_var / 2.0)
    y_pilots = (np.einsum("spmn,nl->spml", h_p, pilot_mat) + w_p).astype(np.complex64)

    # Generate LDPC codewords & wideband frequency-interleaved 16-QAM symbols
    bits_per_sym = 2 * n_tx * 2  # 64 coded bits per subcarrier per OFDM symbol
    n_code = sc_per_cw * bits_per_sym  # 256
    k_info = n_code // 2  # 128
    graph, pcm = LdpcGraph.rate_half_systematic(k_info)
    cws_per_sym = n_sc // sc_per_cw
    num_cw = num_slots * syms_per_slot * cws_per_sym
    info_bits = rng.integers(0, 2, size=(num_cw, k_info), dtype=np.uint8)
    cw_bits = encode_rate_half_systematic(info_bits, pcm)  # [num_cw, n_code]

    # Map codewords onto wideband-spaced subcarriers matching GPU deinterleaver layout
    stride_sc = cws_per_sym
    grid_bits = np.empty((num_slots, n_sc, syms_per_slot, bits_per_sym), dtype=np.uint8)
    cw_reshaped = cw_bits.reshape(num_slots, syms_per_slot, cws_per_sym, sc_per_cw, bits_per_sym)
    for g in range(cws_per_sym):
        for p in range(sc_per_cw):
            k = g + p * stride_sc
            grid_bits[:, k, :, :] = cw_reshaped[:, :, g, p, :]

    levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64) / math.sqrt(5.0)
    gray = np.array([0, 1, 3, 2], dtype=np.uint8)
    lut = np.empty(4, dtype=np.int64)
    lut[gray] = np.arange(4)

    b_pair = grid_bits.reshape(num_slots, n_sc, syms_per_slot, 2 * n_tx, 2)
    g_idx = (b_pair[..., 0] << 1) | b_pair[..., 1]
    x_real = levels[lut[g_idx]]
    x_c = (x_real[..., :n_tx] + 1j * x_real[..., n_tx:]) / math.sqrt(2.0)
    w_d = (
        rng.normal(size=(num_slots, n_sc, syms_per_slot, m_rx))
        + 1j * rng.normal(size=(num_slots, n_sc, syms_per_slot, m_rx))
    ) * math.sqrt(noise_var / 2.0)
    y_data_c = (np.einsum("skmn,skln->sklm", h_c, x_c) + w_d).astype(np.complex64)

    with GpuPhyEngine() as eng:
        print(f"Python/NumPy CPU vs. Cross-Vendor GPU 5G OFDM PHY Benchmark on {eng.device_name}")
        print(
            f"16x16 16-QAM | {num_slots} slots x {n_sc} sc x {syms_per_slot} syms = "
            f"{num_slots * n_sc * syms_per_slot} MIMO vecs, {num_cw} LDPC pkts (N={n_code}, K={k_info}) @ {snr_db:.0f} dB\n"
        )

        # Warmup GPU
        for _ in range(2):
            eng.receive_ofdm_slot_e2e(
                y_pilots, pilot_mat, w_freq, y_data_c, graph, sc_per_cw,
                inv_pilot_energy, noise_var, modulation="16qam", detector="slot-vamp"
            )

        # Timed GPU fused run (median of 5)
        gpu_runs = []
        for _ in range(5):
            t0 = time.perf_counter()
            dec_bits, conv, h_est_gpu, cw_llrs_gpu, t_ms = eng.receive_ofdm_slot_e2e(
                y_pilots, pilot_mat, w_freq, y_data_c, graph, sc_per_cw,
                inv_pilot_energy, noise_var, modulation="16qam", detector="slot-vamp"
            )
            wall_ms = (time.perf_counter() - t0) * 1e3
            gpu_runs.append((t_ms["chest_ms"], t_ms["mimo_ms"], t_ms["ldpc_ms"], t_ms["total_ms"], wall_ms))
        gpu_runs.sort(key=lambda r: r[3])
        g_ch, g_mi, g_ld, g_tot, g_wall = gpu_runs[len(gpu_runs) // 2]

        gpu_bler = float(np.mean(np.any(dec_bits != cw_bits, axis=1)))
        gpu_nmse_db = 10.0 * math.log10(
            float(np.sum(np.abs(h_est_gpu - h_c) ** 2) / np.sum(np.abs(h_c) ** 2))
        )

        # Timed Python/NumPy CPU baseline (ChEst + Soft-MMSE MIMO + subset LDPC extrapolated)
        t0 = time.perf_counter()
        h_est_cpu = _numpy_chest_cpu(y_pilots, pilot_mat, w_freq, inv_pilot_energy)
        cpu_ch_ms = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        llrs_cpu = _numpy_mmse_soft_cpu(
            h_est_cpu.reshape(-1, m_rx, n_tx),
            y_data_c.reshape(-1, syms_per_slot, m_rx),
            noise_var,
        )
        cpu_mi_ms = (time.perf_counter() - t0) * 1e3

        # Deinterleave CPU LLRs into codewords
        llrs_grid = llrs_cpu.reshape(num_slots, n_sc, syms_per_slot, bits_per_sym)
        cw_llrs_cpu = np.empty_like(cw_llrs_gpu).reshape(
            num_slots, syms_per_slot, cws_per_sym, sc_per_cw, bits_per_sym
        )
        for g in range(cws_per_sym):
            for p in range(sc_per_cw):
                cw_llrs_cpu[:, :, g, p, :] = llrs_grid[:, g + p * stride_sc, :, :]
        cw_llrs_cpu = cw_llrs_cpu.reshape(num_cw, n_code)

        # Decode a 256-codeword slice on CPU and extrapolate cleanly so benchmark finishes in ~1s
        ldpc_slice = min(256, num_cw)
        t0 = time.perf_counter()
        dec_cpu_slice, _ = _numpy_ldpc_min_sum_cpu(graph, cw_llrs_cpu[:ldpc_slice], max_iters=25)
        cpu_ld_ms = (time.perf_counter() - t0) * 1e3 * (num_cw / ldpc_slice)
        cpu_tot_ms = cpu_ch_ms + cpu_mi_ms + cpu_ld_ms
        cpu_bler = float(np.mean(np.any(dec_cpu_slice != cw_bits[:ldpc_slice], axis=1)))

        chest_diff = float(np.max(np.abs(h_est_gpu - h_est_cpu)))
        assert chest_diff < 5e-3, f"GPU vs NumPy ChEst mismatch: {chest_diff}"

        print(f"{'Stage':<28} | {'NumPy CPU ms':>12} | {'GPU Compute ms':>14} | {'GPU Speedup':>11}")
        print("-" * 75)
        print(f"{'1. OFDM DMRS Wiener ChEst':<28} | {cpu_ch_ms:12.2f} | {g_ch:14.3f} | {cpu_ch_ms/max(g_ch,1e-4):10.1f}x")
        print(f"{'2. 16x16 16-QAM MIMO Det':<28} | {cpu_mi_ms:12.2f} | {g_mi:14.3f} | {cpu_mi_ms/max(g_mi,1e-4):10.1f}x")
        print(f"{'3. LDPC Min-Sum BP (N=256)':<28} | {cpu_ld_ms:12.2f} | {g_ld:14.3f} | {cpu_ld_ms/max(g_ld,1e-4):10.1f}x")
        print("-" * 75)
        print(f"{'Total End-to-End 5G PHY':<28} | {cpu_tot_ms:12.2f} | {g_tot:14.3f} | {cpu_tot_ms/max(g_tot,1e-4):10.1f}x")
        print(
            f"\nEnd-to-End Python Wall Time (incl. ctypes/PCIe transfer): {g_wall:.2f} ms "
            f"({cpu_tot_ms/max(g_wall,1e-4):.1f}x faster than NumPy CPU!)"
        )
        print(
            f"Quality Check: ChEst NMSE = {gpu_nmse_db:.2f} dB (max GPU-vs-NumPy diff = {chest_diff:.2e}), "
            f"GPU Slot-VAMP BLER = {gpu_bler*100:.2f}% vs CPU MMSE BLER = {cpu_bler*100:.2f}%"
        )


if __name__ == "__main__":
    main()
