"""Drop-in Python / NumPy / NVIDIA Sionna / GNU Radio wrapper for vamp-mimo-gpu.

Loads the compiled native Rust+wgpu shared library (`vamp_mimo_gpu.dll` / `.so` / `.dylib`)
via ctypes so any Python wireless simulation stack gets cross-vendor GPU acceleration
(AMD Vulkan, NVIDIA Vulkan/DX12, Apple Metal) with zero CUDA lock-in.
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Tuple

import numpy as np


CONSTELLATION_IDS = {
    "bpsk": (0, 1, False),
    "qpsk": (1, 1, True),
    "16qam": (2, 2, True),
    "qam16": (2, 2, True),
    "64qam": (3, 3, True),
    "qam64": (3, 3, True),
    "256qam": (4, 4, True),
    "qam256": (4, 4, True),
}

BACKEND_IDS = {
    "cg-vamp": 0,
    "cg": 0,
    "eigen-vamp": 1,
    "eigen": 1,
    "slot-vamp": 2,
    "slot": 2,
    "ep": 3,
}


def _default_lib_path() -> Path:
    root = Path(__file__).resolve().parent.parent
    for name in ("vamp_mimo_gpu.dll", "libvamp_mimo_gpu.so", "libvamp_mimo_gpu.dylib"):
        p = root / "target" / "release" / name
        if p.exists():
            return p
        p_dbg = root / "target" / "debug" / name
        if p_dbg.exists():
            return p_dbg
    raise FileNotFoundError(
        f"Could not find vamp_mimo_gpu shared library under {root / 'target'}. "
        "Run `cargo build --release` first."
    )


class GpuMimoDetector:
    """Cross-vendor GPU MIMO detector (Lanczos-PCG-VAMP / Eigen-VAMP + local-ML + soft LLRs)."""

    def __init__(self, lib_path: str | Path | None = None):
        path = Path(lib_path) if lib_path is not None else _default_lib_path()
        self._lib = ctypes.CDLL(str(path))
        self._configure_abi()
        self._handle = self._lib.vamp_mimo_create()
        if not self._handle:
            raise RuntimeError("vamp_mimo_create() failed: no compatible Vulkan/DX12/Metal GPU")

    def _configure_abi(self) -> None:
        self._lib.vamp_mimo_create.argtypes = []
        self._lib.vamp_mimo_create.restype = ctypes.c_void_p

        self._lib.vamp_mimo_destroy.argtypes = [ctypes.c_void_p]
        self._lib.vamp_mimo_destroy.restype = None

        self._lib.vamp_mimo_device_name.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self._lib.vamp_mimo_device_name.restype = ctypes.c_size_t

        self._lib.vamp_mimo_detect_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.vamp_mimo_detect_batch.restype = ctypes.c_int32

    @property
    def device_name(self) -> str:
        buf = ctypes.create_string_buffer(256)
        n = self._lib.vamp_mimo_device_name(self._handle, buf, len(buf))
        return buf.raw[:n].decode("utf-8", errors="replace")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.vamp_mimo_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "GpuMimoDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def detect_complex(
        self,
        h_complex: np.ndarray,
        y_complex: np.ndarray,
        noise_var_complex: float,
        modulation: str = "16qam",
        subcube_k: int = 8,
        backend: str = "cg-vamp",
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Detect a batch of complex MIMO observations on GPU.

        Args:
            h_complex: Complex channel tensor of shape `(B_ch, M_rx, N_tx)`.
                Model: `y_c = H_c @ x_c + w_c`, where `E[|x_c|^2] = 1` per stream
                and `w_c ~ CN(0, noise_var_complex * I)`.
            y_complex: Complex observations of shape `(B_ch, L_sym, M_rx)` or `(B_ch, M_rx)`.
            noise_var_complex: Total complex noise variance `N_0` (`E[|w_c|^2] = N_0`).
            modulation: `'qpsk'`, `'16qam'`, `'64qam'`, or `'256qam'`.
            subcube_k: Local-ML subcube search size `K` (0..10, evaluates `2^K` words).
            backend: `'slot-vamp'` (14-sym LDS-GEMM, N<=64), `'ep'` (Cholesky EP, N<=64),
                `'cg-vamp'` (matrix-free, N<=256), or `'eigen-vamp'`.

        Returns:
            `(bits, llrs, gpu_compute_ms)` where `bits` has shape `(B_ch, L_sym, N_tx, 2*bpr)`
            (real-part bits followed by imag-part bits per real dimension, flattened to `(..., 2*N_tx*bpr)`).
        """
        cid, bpr, is_complex = CONSTELLATION_IDS[modulation.lower()]
        if not is_complex:
            raise ValueError("Use detect_real() for BPSK")
        bid = BACKEND_IDS[backend.lower()]

        h = np.asarray(h_complex, dtype=np.complex64)
        y = np.asarray(y_complex, dtype=np.complex64)
        if h.ndim == 2:
            h = h[None, :, :]
        if y.ndim == 1:
            y = y[None, None, :]
        elif y.ndim == 2:
            y = y[:, None, :]

        num_ch, m_rx, n_tx = h.shape
        b_y, syms_per_ch, m_y = y.shape
        if b_y != num_ch or m_y != m_rx:
            raise ValueError(f"Shape mismatch: H={h.shape}, y={y.shape}")

        # Convert to real-equivalent system with unit-variance real PAM x_real:
        #   x_c = (x_r + j x_i) / sqrt(2) -> A_real = (1/sqrt(2)) * [[Hr, -Hi], [Hi, Hr]]
        #   w_real = [Re(w_c), Im(w_c)] -> sigma_w2 = noise_var_complex / 2
        inv_sqrt2 = np.float32(1.0 / math.sqrt(2.0))
        hr = h.real * inv_sqrt2
        hi = h.imag * inv_sqrt2
        top = np.concatenate([hr, -hi], axis=2)
        bot = np.concatenate([hi, hr], axis=2)
        a_real = np.ascontiguousarray(np.concatenate([top, bot], axis=1), dtype=np.float32)

        y_real = np.ascontiguousarray(
            np.concatenate([y.real, y.imag], axis=2).reshape(num_ch * syms_per_ch, 2 * m_rx),
            dtype=np.float32,
        )

        m_real = 2 * m_rx
        n_real = 2 * n_tx
        total_bits = num_ch * syms_per_ch * n_real * bpr
        out_bits = np.empty(total_bits, dtype=np.uint8)
        out_llrs = np.empty(total_bits, dtype=np.float32)
        compute_ms = ctypes.c_double(0.0)

        rc = self._lib.vamp_mimo_detect_batch(
            self._handle,
            a_real.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_real.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            m_real,
            n_real,
            num_ch,
            syms_per_ch,
            ctypes.c_float(float(noise_var_complex) * 0.5),
            cid,
            int(subcube_k),
            bid,
            out_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_llrs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(compute_ms),
        )
        if rc != 0:
            raise RuntimeError(f"vamp_mimo_detect_batch failed with code {rc}")

        bits_out = out_bits.reshape(num_ch, syms_per_ch, n_real * bpr)
        llrs_out = out_llrs.reshape(num_ch, syms_per_ch, n_real * bpr)
        return bits_out, llrs_out, float(compute_ms.value)


class SionnaMimoDetector:
    """Drop-in NVIDIA Sionna / GNU Radio compatible adapter wrapping GpuMimoDetector.

    Accepts NumPy arrays (or TensorFlow / PyTorch tensors via `.numpy()`) with
    standard MIMO layout `y: [B, L, M_rx]`, `h: [B, M_rx, N_tx]`, noise variance `no`,
    returning soft bit LLRs `[B, L, 2 * N_tx * bits_per_real]` ready for an LDPC decoder.
    """

    def __init__(
        self,
        modulation: str = "16qam",
        subcube_k: int = 8,
        backend: str = "cg-vamp",
        lib_path: str | Path | None = None,
    ):
        self.modulation = modulation
        self.subcube_k = subcube_k
        self.backend = backend
        self.detector = GpuMimoDetector(lib_path=lib_path)

    def __call__(self, y, h, no: float):
        y_np = y.numpy() if hasattr(y, "numpy") else np.asarray(y)
        h_np = h.numpy() if hasattr(h, "numpy") else np.asarray(h)
        _, llrs, _ = self.detector.detect_complex(
            h_np,
            y_np,
            noise_var_complex=float(no),
            modulation=self.modulation,
            subcube_k=self.subcube_k,
            backend=self.backend,
        )
        return llrs


def _self_test() -> None:
    """End-to-end Python -> C DLL -> GPU smoke test on 32x32 16-QAM & 64x32 256-QAM."""
    rng = np.random.default_rng(2026)
    with GpuMimoDetector() as det:
        print(f"Loaded native GPU DLL on: {det.device_name}")

        for mod, m_rx, n_tx, snr_db, syms_per_ch, backend in [
            ("16qam", 32, 32, 18.0, 14, "slot-vamp"),
            ("16qam", 32, 32, 18.0, 14, "ep"),
            ("256qam", 64, 32, 27.0, 14, "slot-vamp"),
            ("256qam", 64, 32, 27.0, 14, "cg-vamp"),
        ]:
            num_ch = 256
            _, bpr, _ = CONSTELLATION_IDS[mod]
            pam = 1 << bpr
            # Unit-variance Gray PAM levels
            if pam == 4:
                levels = np.array([-3, -1, 1, 3], dtype=np.float64) / math.sqrt(5.0)
            else:
                levels = np.arange(-15, 16, 2, dtype=np.float64) / math.sqrt(85.0)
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

            out_bits, out_llrs, gpu_ms = det.detect_complex(
                hc, y_c, noise_var_complex=1.0, modulation=mod, subcube_k=8, backend=backend
            )
            true_flat = bits.reshape(num_ch, syms_per_ch, -1)
            ber = float(np.mean(out_bits != true_flat))
            s = np.where(true_flat == 1, 1.0, -1.0)
            gmi = float(1.0 - np.mean(np.logaddexp(0.0, -s * out_llrs) / math.log(2.0)))
            mbps = (true_flat.size / 1e6) / (gpu_ms / 1e3)
            print(
                f"  {m_rx}x{n_tx} {mod.upper():<6} [{backend:<9}] @ {snr_db:.0f} dB "
                f"({num_ch * syms_per_ch} vecs): BER={ber*100:.3f}%, GMI={gmi:.4f}, "
                f"GPU={gpu_ms:.2f} ms ({mbps:.1f} Mbps)"
            )
            assert ber < 0.03, f"Unexpectedly high BER on {mod}/{backend}: {ber}"
            assert gmi > 0.85, f"Unexpectedly low GMI on {mod}/{backend}: {gmi}"


if __name__ == "__main__":
    _self_test()
