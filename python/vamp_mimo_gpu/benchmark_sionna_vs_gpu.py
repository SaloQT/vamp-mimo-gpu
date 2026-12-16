"""Reproducible head-to-head benchmark: Official NVIDIA Sionna 2.x (CPU) vs. vamp-mimo-gpu (Vulkan/Metal/DX12).

Compares unmodified NVIDIA Sionna blocks running across all CPU threads against
`vamp-mimo-gpu` drop-in GPU blocks on identical inputs and identical 3GPP TS 38.212
5G NR BG1/BG2 codewords:
  1. MIMO Soft Detection: Sionna `LinearDetector("lmmse")` & `EPDetector(l=10)` vs
     `vamp-mimo-gpu` `Slot-VAMP` & `Cholesky-EP` (14-symbol OFDM slots).
  2. Real 3GPP TS 38.212 5G NR LDPC (BG2 & BG1 up to K=4096, N=8192): Sionna
     `LDPC5GDecoder` (both default `boxplus-phi` AND `minsum`) vs 1-line drop-in
     `SionnaGpuLdpcDecoder(enc)` on GPU.

Requires `sionna` (or `sionna-no-rt`) in the active Python environment.
"""

from __future__ import annotations

import math
import time

import numpy as np

from . import GpuPhyEngine
from .sionna import SionnaGpuLdpcDecoder


def main() -> None:
    try:
        import sionna
        import torch
        from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
        from sionna.phy.mimo import EPDetector, LinearDetector
    except ImportError as exc:
        raise SystemExit(
            "Install `sionna-no-rt` (or `sionna`) in your Python environment to run this comparison."
        ) from exc

    rng = np.random.default_rng(2026)
    with GpuPhyEngine() as eng:
        print("=" * 104)
        print(
            f"HEAD-TO-HEAD: NVIDIA Sionna {sionna.__version__} "
            f"(PyTorch {torch.__version__}, {torch.get_num_threads()} CPU threads) "
            f"vs. vamp-mimo-gpu on {eng.device_name}"
        )
        print("=" * 104)

        # ------------------------------------------------------------------
        # 1. Soft-Output MIMO Detection (14-symbol OFDM slots)
        # ------------------------------------------------------------------
        print("\n[1] Soft-Output MIMO Detection (identical complex channels & noisy vectors)")
        for label, m_rx, n_tx, mod, bps, snr_db, num_ch, syms_per_ch in [
            ("16x16 16-QAM", 16, 16, "16qam", 4, 18.0, 256, 14),
            ("32x16 64-QAM", 32, 16, "64qam", 6, 22.0, 256, 14),
            ("32x32 16-QAM", 32, 32, "16qam", 4, 18.0, 128, 14),
        ]:
            n_vecs = num_ch * syms_per_ch
            bpr = bps // 2
            pam = 1 << bpr
            levels = (
                np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float64) / math.sqrt(5.0)
                if pam == 4
                else np.array([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0], dtype=np.float64)
                / math.sqrt(21.0)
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

            y_t = torch.from_numpy(y_c.reshape(n_vecs, m_rx).astype(np.complex64))
            h_t = torch.from_numpy(np.repeat(hc.astype(np.complex64), syms_per_ch, axis=0))
            s_t = (
                torch.eye(m_rx, dtype=torch.complex64)
                .unsqueeze(0)
                .expand(n_vecs, m_rx, m_rx)
                .contiguous()
            )

            s_lmmse = LinearDetector(
                "lmmse", "bit", "app", constellation_type="qam", num_bits_per_symbol=bps
            )
            with torch.no_grad():
                _ = s_lmmse(y_t[:64], h_t[:64], s_t[:64])
                t0 = time.perf_counter()
                _ = s_lmmse(y_t, h_t, s_t)
                lmmse_ms = (time.perf_counter() - t0) * 1e3

            s_ep = EPDetector("bit", num_bits_per_symbol=bps, l=10, beta=0.75)
            ep_slice = min(n_vecs, 512)
            with torch.no_grad():
                _ = s_ep(y_t[:32], h_t[:32], s_t[:32])
                t0 = time.perf_counter()
                _ = s_ep(y_t[:ep_slice], h_t[:ep_slice], s_t[:ep_slice])
                ep_cpu_ms = (time.perf_counter() - t0) * 1e3 * (n_vecs / ep_slice)

            for _ in range(2):
                eng.detect_complex(hc, y_c, 1.0, modulation=mod, backend="slot-vamp")
                eng.detect_complex(hc, y_c, 1.0, modulation=mod, backend="ep")

            sv_g_l, sv_w_l, ep_g_l, ep_w_l = [], [], [], []
            for _ in range(5):
                t0 = time.perf_counter()
                b_sv, _, gms = eng.detect_complex(hc, y_c, 1.0, modulation=mod, backend="slot-vamp")
                sv_w_l.append((time.perf_counter() - t0) * 1e3)
                sv_g_l.append(gms)
                t0 = time.perf_counter()
                b_ep, _, gms = eng.detect_complex(hc, y_c, 1.0, modulation=mod, backend="ep")
                ep_w_l.append((time.perf_counter() - t0) * 1e3)
                ep_g_l.append(gms)

            sv_g, sv_w = sorted(sv_g_l)[2], sorted(sv_w_l)[2]
            ep_g, ep_w = sorted(ep_g_l)[2], sorted(ep_w_l)[2]
            true_flat = bits.reshape(num_ch, syms_per_ch, -1)
            ber_sv = float(np.mean(b_sv != true_flat)) * 100.0
            ber_ep = float(np.mean(b_ep != true_flat)) * 100.0
            print(f"\n  {label} ({n_vecs} vecs @ {snr_db:.0f} dB):")
            print(f"    Sionna LMMSE (CPU):        {lmmse_ms:8.2f} ms")
            print(f"    Sionna EP(10) (CPU):       {ep_cpu_ms:8.2f} ms")
            print(
                f"    vamp-mimo Slot-VAMP (GPU): {sv_g:8.2f} ms GPU / {sv_w:6.2f} ms wall "
                f"(BER={ber_sv:.2f}%) -> {lmmse_ms/sv_w:5.1f}x vs LMMSE, {ep_cpu_ms/sv_w:5.1f}x vs EP (wall)"
            )
            print(
                f"    vamp-mimo CholeskyEP(GPU): {ep_g:8.2f} ms GPU / {ep_w:6.2f} ms wall "
                f"(BER={ber_ep:.2f}%) -> {ep_cpu_ms/ep_w:5.1f}x vs Sionna EP (wall)"
            )

        # ------------------------------------------------------------------
        # 2. Real 3GPP TS 38.212 5G NR BG2 & BG1 LDPC (1-line Sionna drop-in!)
        # ------------------------------------------------------------------
        print("\n[2] Real 3GPP TS 38.212 5G NR LDPC (1-line drop-in `SionnaGpuLdpcDecoder(enc)`)")
        for label, k, n_tx, num_cw, ebno_db in [
            ("5G NR BG2 (K=240,  N=480,  R=1/2)", 240, 480, 2048, 3.0),
            ("5G NR BG2 (K=640,  N=1280, R=1/2)", 640, 1280, 1024, 2.5),
            ("5G NR BG1 (K=1920, N=2560, R=3/4)", 1920, 2560, 512, 3.8),
            ("5G NR BG1 (K=4096, N=8192, R=1/2)", 4096, 8192, 256, 2.0),
            ("5G NR BG1 (K=8448, N=16896,R=1/2)", 8448, 16896, 128, 2.0),
        ]:
            enc = LDPC5GEncoder(k=k, n=n_tx)
            dec_bp = LDPC5GDecoder(enc, cn_update="boxplus-phi", num_iter=25, hard_out=True, return_infobits=True)
            dec_ms = LDPC5GDecoder(enc, cn_update="minsum", num_iter=25, hard_out=True, return_infobits=True)
            dec_gpu = SionnaGpuLdpcDecoder(enc, max_iters=12, norm_factor=0.75, engine=eng)

            u_np = rng.integers(0, 2, size=(num_cw, k), dtype=np.uint8)
            with torch.no_grad():
                c_np = enc(torch.from_numpy(u_np.astype(np.float32))).numpy()
            rate = k / n_tx
            sigma2 = 1.0 / (2.0 * rate * (10.0 ** (ebno_db / 10.0)))
            x_bpsk = np.where(c_np > 0.5, 1.0, -1.0)
            y_awgn = x_bpsk + math.sqrt(sigma2) * rng.normal(size=x_bpsk.shape)
            llrs_np = (2.0 * y_awgn / sigma2).astype(np.float32)
            llrs_t = torch.from_numpy(llrs_np)

            with torch.no_grad():
                _ = dec_ms(llrs_t[:16])
                t0 = time.perf_counter()
                u_ms = dec_ms(llrs_t).numpy()
                ms_cpu_ms = (time.perf_counter() - t0) * 1e3

                _ = dec_bp(llrs_t[:16])
                t0 = time.perf_counter()
                u_bp = dec_bp(llrs_t).numpy()
                bp_cpu_ms = (time.perf_counter() - t0) * 1e3

            # Warmup + median of 5 for 1-line SionnaGpuLdpcDecoder(enc)
            for _ in range(2):
                _ = dec_gpu(llrs_t)
            w_list = []
            for _ in range(5):
                t0 = time.perf_counter()
                u_gpu = dec_gpu(llrs_t).numpy()
                w_list.append((time.perf_counter() - t0) * 1e3)
            gpu_wall_ms = sorted(w_list)[2]

            bler_ms = float(np.mean(np.any((u_ms > 0.5) != u_np, axis=1))) * 100.0
            bler_bp = float(np.mean(np.any((u_bp > 0.5) != u_np, axis=1))) * 100.0
            bler_gpu = float(np.mean(np.any((u_gpu > 0.5) != u_np, axis=1))) * 100.0
            mbps_wall = (num_cw * k / 1e6) / (gpu_wall_ms / 1e3)

            print(
                f"\n  {label} | Z={enc.z}, bg={enc._bg}, native Layered QC-LDPC | {num_cw} pkts @ {ebno_db} dB:"
            )
            print(f"    Sionna LDPC5G boxplus-phi (CPU): {bp_cpu_ms:8.2f} ms | BLER={bler_bp:5.2f}%")
            print(f"    Sionna LDPC5G minsum      (CPU): {ms_cpu_ms:8.2f} ms | BLER={bler_ms:5.2f}%")
            print(
                f"    SionnaGpuLdpcDecoder      (GPU): {gpu_wall_ms:8.2f} ms wall | BLER={bler_gpu:5.2f}% "
                f"({mbps_wall:5.1f} Mbps info wall) -> {ms_cpu_ms/gpu_wall_ms:5.1f}x vs minsum, {bp_cpu_ms/gpu_wall_ms:5.1f}x vs boxplus-phi"
            )


if __name__ == "__main__":
    main()
