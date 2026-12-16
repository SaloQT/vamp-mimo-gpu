"""End-to-end Python package self-test covering all GPU 5G PHY blocks + Sionna + GNU Radio."""

from __future__ import annotations

import math
import numpy as np

from . import (
    CONSTELLATION_IDS,
    GpuPhyEngine,
    LdpcGraph,
    build_wiener_freq_matrix,
    encode_rate_half_systematic,
    generate_dft_pilots,
)
from .gnuradio_block import _smoke_test as gnuradio_smoke_test
from .sionna import (
    SionnaGpuChannelEstimator,
    SionnaGpuLdpcDecoder,
    SionnaGpuMimoDetector,
    SionnaGpuPhyReceiver,
)


def main() -> None:
    rng = np.random.default_rng(2026)
    with GpuPhyEngine() as eng:
        print(f"Loaded vamp-mimo-gpu native library on: {eng.device_name}")

        # 1. MIMO detectors (Slot-VAMP, Cholesky-EP, CG-VAMP)
        for mod, m_rx, n_tx, snr_db, syms_per_ch, backend in [
            ("16qam", 32, 32, 18.0, 14, "slot-vamp"),
            ("16qam", 32, 32, 18.0, 14, "ep"),
            ("256qam", 64, 32, 27.0, 14, "slot-vamp"),
            ("256qam", 64, 32, 27.0, 14, "cg-vamp"),
        ]:
            num_ch = 128
            _, bpr, _ = CONSTELLATION_IDS[mod]
            pam = 1 << bpr
            levels = (
                np.array([-3, -1, 1, 3], dtype=np.float64) / math.sqrt(5.0)
                if pam == 4
                else np.arange(-15, 16, 2, dtype=np.float64) / math.sqrt(85.0)
            )
            gray = np.array([i ^ (i >> 1) for i in range(pam)], dtype=np.uint8)
            lut = np.empty(pam, dtype=np.int64)
            lut[gray] = np.arange(pam)

            snr_lin = 10.0 ** (snr_db / 10.0)
            hc = (
                rng.normal(size=(num_ch, m_rx, n_tx))
                + 1j * rng.normal(size=(num_ch, m_rx, n_tx))
            ) / math.sqrt(2.0) * math.sqrt(snr_lin / n_tx)
            bits = rng.integers(0, 2, size=(num_ch, syms_per_ch, 2 * n_tx, bpr), dtype=np.uint8)
            g_idx = np.zeros((num_ch, syms_per_ch, 2 * n_tx), dtype=np.int64)
            for b in range(bpr):
                g_idx = (g_idx << 1) | bits[..., b]
            x_real = levels[lut[g_idx]]
            x_c = (x_real[..., :n_tx] + 1j * x_real[..., n_tx:]) / math.sqrt(2.0)
            w_c = (
                rng.normal(size=(num_ch, syms_per_ch, m_rx))
                + 1j * rng.normal(size=(num_ch, syms_per_ch, m_rx))
            ) / math.sqrt(2.0)
            y_c = np.einsum("bmn,bln->blm", hc, x_c) + w_c

            out_bits, out_llrs, gpu_ms = eng.detect_complex(
                hc, y_c, noise_var_complex=1.0, modulation=mod, subcube_k=8, backend=backend
            )
            true_flat = bits.reshape(num_ch, syms_per_ch, -1)
            ber = float(np.mean(out_bits != true_flat))
            s = np.where(true_flat == 1, 1.0, -1.0)
            gmi = float(1.0 - np.mean(np.logaddexp(0.0, -s * out_llrs) / math.log(2.0)))
            print(
                f"  [MIMO OK] {m_rx}x{n_tx} {mod.upper():<6} [{backend:<9}] @ {snr_db:.0f} dB: "
                f"BER={ber*100:.3f}%, GMI={gmi:.4f}, GPU={gpu_ms:.2f} ms"
            )
            assert ber < 0.03 and gmi > 0.85

        # 2. GPU LDPC BP (both All-LDS N=256 AND Global-path N=1200)
        for k_info, tag in [(128, "All-LDS"), (600, "Global-5G-BG")]:
            graph, pcm = LdpcGraph.rate_half_systematic(k_info)
            info = rng.integers(0, 2, size=(128, k_info), dtype=np.uint8)
            cw = encode_rate_half_systematic(info, pcm)
            bpsk = np.where(cw == 1, 1.0, -1.0)
            sigma = 0.55
            llrs = (2.0 / (sigma * sigma)) * (bpsk + rng.normal(0.0, sigma, size=cw.shape))
            dec, conv, ms = eng.decode_ldpc(graph, llrs, max_iters=25, norm_factor=0.75)
            bler = float(np.mean(np.any(dec != cw, axis=1)))
            print(
                f"  [LDPC OK] {tag:<12} N={graph.n}, M={graph.m}, E={graph.num_edges}: "
                f"BLER={bler*100:.2f}%, conv={conv.mean()*100:.1f}%, GPU={ms:.2f} ms"
            )
            assert bler < 0.02

        # 3. GPU OFDM DMRS Channel Estimator + Sionna wrappers + Fused E2E Receiver
        m_rx, n_tx, n_sc, syms_per_slot, num_slots = 12, 8, 32, 6, 4
        pilot_indices = list(range(0, n_sc, 2))
        pilot_mat, pilot_energy = generate_dft_pilots(n_tx, n_tx, 2.0)
        inv_pe = 1.0 / pilot_energy
        sc_spacing_hz = 30_000.0
        tau_rms_sec = 300e-9
        tap_delays = np.linspace(0.0, 4.0 * tau_rms_sec, 8)
        tap_pdp = np.exp(-tap_delays / tau_rms_sec)
        tap_pdp /= np.sum(tap_pdp)
        k_arr = np.arange(n_sc, dtype=np.float64)
        dft_phase = np.exp(-2j * math.pi * k_arr[:, None] * sc_spacing_hz * tap_delays[None, :])
        h_taps = (
            rng.normal(size=(num_slots, 8, m_rx, n_tx))
            + 1j * rng.normal(size=(num_slots, 8, m_rx, n_tx))
        ) / math.sqrt(2.0) * np.sqrt(tap_pdp[None, :, None, None] / n_tx)
        h_c = np.einsum("kt,stmn->skmn", dft_phase, h_taps).astype(np.complex64)

        no = 0.01
        y_p = np.einsum("spmn,nl->spml", h_c[:, pilot_indices], pilot_mat) + (
            rng.normal(size=(num_slots, len(pilot_indices), m_rx, n_tx))
            + 1j * rng.normal(size=(num_slots, len(pilot_indices), m_rx, n_tx))
        ) * math.sqrt(no / 2.0)

        ch_est = SionnaGpuChannelEstimator(n_sc, pilot_indices, engine=eng)
        h_hat = ch_est(y_p.astype(np.complex64), pilot_mat, inv_pe, ls_noise_var=no * inv_pe)
        nmse_db = 10.0 * math.log10(float(np.sum(np.abs(h_hat - h_c) ** 2) / np.sum(np.abs(h_c) ** 2)))
        print(f"  [Sionna ChEst OK] 12x8 OFDM DMRS Wiener-LMMSE NMSE = {nmse_db:.2f} dB")
        assert nmse_db < -15.0

        # Fused SionnaGpuPhyReceiver check
        sc_per_cw = 4
        n_code = sc_per_cw * 2 * n_tx * 2  # 128
        graph_e2e, pcm_e2e = LdpcGraph.rate_half_systematic(n_code // 2)
        cws_per_sym = n_sc // sc_per_cw
        num_cw = num_slots * syms_per_slot * cws_per_sym
        info_e2e = rng.integers(0, 2, size=(num_cw, n_code // 2), dtype=np.uint8)
        cw_e2e = encode_rate_half_systematic(info_e2e, pcm_e2e)
        grid_bits = np.empty((num_slots, n_sc, syms_per_slot, 2 * n_tx * 2), dtype=np.uint8)
        cw_r = cw_e2e.reshape(num_slots, syms_per_slot, cws_per_sym, sc_per_cw, 2 * n_tx * 2)
        for g in range(cws_per_sym):
            for p in range(sc_per_cw):
                grid_bits[:, g + p * cws_per_sym, :, :] = cw_r[:, :, g, p, :]
        levels4 = np.array([-3.0, -1.0, 1.0, 3.0]) / math.sqrt(5.0)
        lut4 = np.array([0, 1, 3, 2])
        bp = grid_bits.reshape(num_slots, n_sc, syms_per_slot, 2 * n_tx, 2)
        xr = levels4[lut4[(bp[..., 0] << 1) | bp[..., 1]]]
        xc = (xr[..., :n_tx] + 1j * xr[..., n_tx:]) / math.sqrt(2.0)
        y_d = (
            np.einsum("skmn,skln->sklm", h_c, xc)
            + (
                rng.normal(size=(num_slots, n_sc, syms_per_slot, m_rx))
                + 1j * rng.normal(size=(num_slots, n_sc, syms_per_slot, m_rx))
            )
            * math.sqrt(no / 2.0)
        ).astype(np.complex64)

        rx = SionnaGpuPhyReceiver(
            pcm_e2e, n_sc=n_sc, pilot_indices=pilot_indices, sc_per_cw=sc_per_cw,
            modulation="16qam", detector="slot-vamp", engine=eng
        )
        out = rx(y_p.astype(np.complex64), pilot_mat, y_d, inv_pe, no=no)
        bler_e2e = float(np.mean(np.any(out["bits"] != cw_e2e, axis=1)))
        print(
            f"  [Sionna Fused E2E OK] 12x8 16-QAM ({num_cw} LDPC pkts): BLER={bler_e2e*100:.2f}%, "
            f"GPU={out['timings_ms']['total_ms']:.2f} ms"
        )
        assert bler_e2e < 0.02

        # SionnaGpuLdpcDecoder & SionnaGpuMimoDetector quick sanity
        det_w = SionnaGpuMimoDetector(modulation="16qam", backend="slot-vamp", engine=eng)
        llrs_w = det_w(y_d[:, 0], h_c[:, 0], no=no)
        assert llrs_w.shape == (num_slots, syms_per_slot, 2 * n_tx * 2)
        dec_w = SionnaGpuLdpcDecoder(pcm_e2e, sionna_sign_convention=True, return_info_bits=n_code // 2, engine=eng)
        info_hat = dec_w(-out["llrs"])
        assert info_hat.shape == (num_cw, n_code // 2)
        assert float(np.mean(info_hat.astype(np.uint8) != info_e2e)) < 0.01

    # 4. GNU Radio sync_block streaming test
    gnuradio_smoke_test()
    print("ALL PYTHON / SIONNA / GNU RADIO GPU PHY TESTS PASSED!")


if __name__ == "__main__":
    main()
