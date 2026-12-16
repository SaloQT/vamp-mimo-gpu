"""Cross-vendor GPU 5G/6G PHY accelerator for Python, NumPy, NVIDIA Sionna, and GNU Radio.

Loads the native Rust + wgpu shared library (`vamp_mimo_gpu.dll` / `.so` / `.dylib`)
to run OFDM DMRS channel estimation, soft-output MIMO detection (Slot-MMSE, Slot-VAMP,
Cholesky-EP, CG-VAMP), wideband deinterleaving, and Normalized Min-Sum LDPC BP decoding
on AMD Vulkan, Apple Metal, Intel Vulkan/DX12, or NVIDIA GPUs with zero CUDA lock-in.
"""

from __future__ import annotations

import ctypes
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


CONSTELLATION_IDS: Dict[str, Tuple[int, int, bool]] = {
    "bpsk": (0, 1, False),
    "qpsk": (1, 1, True),
    "16qam": (2, 2, True),
    "qam16": (2, 2, True),
    "64qam": (3, 3, True),
    "qam64": (3, 3, True),
    "256qam": (4, 4, True),
    "qam256": (4, 4, True),
}

BACKEND_IDS: Dict[str, int] = {
    "cg-vamp": 0,
    "cg": 0,
    "eigen-vamp": 1,
    "eigen": 1,
    "slot-vamp": 2,
    "slot": 2,
    "ep": 3,
}

PHY_DETECTOR_IDS: Dict[str, int] = {
    "slot-mmse": 0,
    "mmse": 0,
    "slot-vamp": 1,
    "vamp": 1,
    "ep": 2,
    "cholesky-ep": 2,
}


def _default_lib_path() -> Path:
    env_override = os.environ.get("VAMP_MIMO_GPU_LIB")
    if env_override:
        p = Path(env_override)
        if p.exists():
            return p
        raise FileNotFoundError(f"VAMP_MIMO_GPU_LIB points to missing file: {p}")

    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    names = ("vamp_mimo_gpu.dll", "libvamp_mimo_gpu.so", "libvamp_mimo_gpu.dylib")
    candidates = []
    for name in names:
        candidates.append(pkg_dir / name)
        candidates.append(repo_root / "target" / "release" / name)
        candidates.append(repo_root / "target" / "debug" / name)
    for cand in candidates:
        if cand.exists():
            return cand

    raise FileNotFoundError(
        "Could not locate vamp_mimo_gpu native library. "
        "Run `cargo build --release` in the repo root or set VAMP_MIMO_GPU_LIB."
    )


@dataclass
class LdpcGraph:
    """Sparse CSR + CSC Tanner graph ready for GPU Normalized Min-Sum LDPC decoding."""

    n: int
    m: int
    check_ptr: np.ndarray  # uint32[m + 1]
    edge_var: np.ndarray   # uint32[num_edges]
    var_ptr: np.ndarray    # uint32[n + 1]
    var_edges: np.ndarray  # uint32[num_edges]

    @property
    def num_edges(self) -> int:
        return int(self.edge_var.size)

    @classmethod
    def from_parity_check_matrix(cls, pcm) -> "LdpcGraph":
        """Build a GPU-ready CSR+CSC graph from any binary parity-check matrix H (M x N).

        Accepts a dense NumPy array or a SciPy sparse matrix (including NVIDIA Sionna's
        `LDPC5GEncoder._pcm` / `LDPC5GDecoder._pcm`).
        """
        if hasattr(pcm, "tocsr"):
            csr = pcm.tocsr()
            m, n = csr.shape
            check_ptr = np.ascontiguousarray(csr.indptr, dtype=np.uint32)
            edge_var = np.ascontiguousarray(csr.indices, dtype=np.uint32)
        else:
            h = np.asarray(pcm)
            if h.ndim != 2:
                raise ValueError(f"Expected 2D parity-check matrix, got shape {h.shape}")
            m, n = h.shape
            rows, cols = np.nonzero(h)
            counts = np.bincount(rows, minlength=m)
            check_ptr = np.zeros(m + 1, dtype=np.uint32)
            np.cumsum(counts, out=check_ptr[1:])
            edge_var = np.ascontiguousarray(cols, dtype=np.uint32)

        num_edges = int(edge_var.size)
        order = np.argsort(edge_var, kind="stable")
        var_counts = np.bincount(edge_var, minlength=n)
        var_ptr = np.zeros(n + 1, dtype=np.uint32)
        np.cumsum(var_counts, out=var_ptr[1:])
        var_edges = np.ascontiguousarray(order, dtype=np.uint32)
        if int(check_ptr[-1]) != num_edges or int(var_ptr[-1]) != num_edges:
            raise ValueError("Invalid sparse parity-check matrix pointers")

        return cls(
            n=int(n),
            m=int(m),
            check_ptr=check_ptr,
            edge_var=edge_var,
            var_ptr=var_ptr,
            var_edges=var_edges,
        )

    @classmethod
    def rate_half_systematic(cls, k_info: int, seed: int = 0x51A0CAFE) -> Tuple["LdpcGraph", np.ndarray]:
        """Build a reproducible systematic rate-1/2 dual-diagonal LDPC code (N = 2*K, M = K).

        Returns `(graph, pcm_dense_uint8)` where `[H_info | H_dual_diag]` allows linear-time
        systematic encoding via `encode_rate_half_systematic(info_bits, pcm)`.
        """
        m = int(k_info)
        n = 2 * m
        rng = np.random.default_rng(seed)
        h = np.zeros((m, n), dtype=np.uint8)
        # Dual-diagonal parity submatrix (rows 0..m-1, cols m..2m-1)
        for r in range(m):
            h[r, m + r] = 1
            if r > 0:
                h[r, m + r - 1] = 1
        # Regular-ish column-weight-3 info part with permutation avoiding duplicates
        for _pass in range(3):
            perm = rng.permutation(m)
            for c in range(m):
                r = int(perm[c])
                while h[r, c] != 0:
                    r = (r + 1) % m
                h[r, c] = 1
        return cls.from_parity_check_matrix(h), h


def encode_rate_half_systematic(info_bits: np.ndarray, pcm: np.ndarray) -> np.ndarray:
    """Linear-time systematic encoder for `LdpcGraph.rate_half_systematic` (matches H_dual_diag)."""
    info = np.asarray(info_bits, dtype=np.uint8)
    single = info.ndim == 1
    if single:
        info = info[None, :]
    num_cw, k = info.shape
    h_info = pcm[:, :k]
    rhs = (info @ h_info.T) & 1  # [num_cw, k]
    parity = np.cumsum(rhs, axis=1) & 1
    cw = np.concatenate([info, parity.astype(np.uint8)], axis=1)
    return cw[0] if single else cw


def generate_dft_pilots(
    n_tx: int, l_pilots: int, pilot_power: float = 2.0
) -> Tuple[np.ndarray, float]:
    """Generate orthogonal DFT DMRS pilot matrix `P` of shape `(n_tx, l_pilots)` (`complex64`).

    Satisfies `P @ P^H = (pilot_power * l_pilots) * I_{n_tx}` when `l_pilots >= n_tx`.
    Returns `(pilot_mat_complex64, pilot_energy)`.
    """
    if l_pilots < n_tx:
        raise ValueError(f"l_pilots ({l_pilots}) must be >= n_tx ({n_tx}) for orthogonal DMRS")
    amp = math.sqrt(float(pilot_power))
    tx = np.arange(n_tx, dtype=np.float64)[:, None]
    t = np.arange(l_pilots, dtype=np.float64)[None, :]
    phase = -2.0 * math.pi * (tx * t) / float(l_pilots)
    p = (amp * (np.cos(phase) + 1j * np.sin(phase))).astype(np.complex64)
    return np.ascontiguousarray(p), float(pilot_power) * float(l_pilots)


def build_wiener_freq_matrix(
    n_sc: int,
    pilot_indices: np.ndarray | list[int],
    sc_spacing_hz: float,
    tau_rms_sec: float,
    ls_noise_var: float,
) -> np.ndarray:
    """Build exact 1D frequency-domain Wiener/LMMSE interpolation matrix `W_freq` (`[n_sc, n_pilots]`, `complex64`).

    Uses the exponential power delay profile correlation:
        `R(df) = 1 / (1 + j * 2 * pi * df * tau_rms)`
    and solves `W = R_{dp} @ (R_{pp} + ls_noise_var * I)^{-1}`.
    """
    pilots = np.asarray(pilot_indices, dtype=np.float64)
    all_k = np.arange(n_sc, dtype=np.float64)
    df_dp = (all_k[:, None] - pilots[None, :]) * float(sc_spacing_hz)
    df_pp = (pilots[:, None] - pilots[None, :]) * float(sc_spacing_hz)

    r_dp = 1.0 / (1.0 + 1j * 2.0 * math.pi * df_dp * float(tau_rms_sec))
    r_pp = 1.0 / (1.0 + 1j * 2.0 * math.pi * df_pp * float(tau_rms_sec))
    r_pp_reg = r_pp + max(float(ls_noise_var), 1e-6) * np.eye(pilots.size, dtype=np.complex128)
    # Solve W @ R_pp_reg = R_dp  <=>  R_pp_reg^T @ W^T = R_dp^T
    w = np.linalg.solve(r_pp_reg.T, r_dp.T).T
    return np.ascontiguousarray(w.astype(np.complex64))


def build_linear_ls_freq_matrix(
    n_sc: int, pilot_indices: np.ndarray | list[int]
) -> np.ndarray:
    """Build piecewise-linear frequency interpolation matrix `W_lin` (`[n_sc, n_pilots]`, `complex64`)."""
    pilots = [int(p) for p in pilot_indices]
    n_p = len(pilots)
    w = np.zeros((n_sc, n_p), dtype=np.complex64)
    for k in range(n_sc):
        if k <= pilots[0]:
            w[k, 0] = 1.0
        elif k >= pilots[-1]:
            w[k, n_p - 1] = 1.0
        else:
            for p in range(n_p - 1):
                if pilots[p] <= k <= pilots[p + 1]:
                    alpha = float(k - pilots[p]) / float(pilots[p + 1] - pilots[p])
                    w[k, p] = 1.0 - alpha
                    w[k, p + 1] = alpha
                    break
    return np.ascontiguousarray(w)


def _as_interleaved_f32(arr_c: np.ndarray) -> np.ndarray:
    c = np.ascontiguousarray(arr_c, dtype=np.complex64)
    return c.view(np.float32)


def _complex_h_to_real_equiv(h_c: np.ndarray, scale: float) -> np.ndarray:
    h = np.asarray(h_c, dtype=np.complex64)
    sc = np.float32(scale)
    hr = h.real * sc
    hi = h.imag * sc
    top = np.concatenate([hr, -hi], axis=-1)
    bot = np.concatenate([hi, hr], axis=-1)
    return np.ascontiguousarray(np.concatenate([top, bot], axis=-2), dtype=np.float32)


class GpuPhyEngine:
    """Cross-vendor GPU 5G/6G PHY engine (OFDM DMRS ChEst + MIMO Detection + LDPC BP)."""

    def __init__(self, lib_path: str | Path | None = None):
        path = Path(lib_path) if lib_path is not None else _default_lib_path()
        self._lib = ctypes.CDLL(str(path))
        self._configure_abi()
        self._handle = self._lib.vamp_mimo_create()
        if not self._handle:
            raise RuntimeError(
                "vamp_mimo_create() failed: no compatible Vulkan, Metal, or DX12 GPU found"
            )

    def _configure_abi(self) -> None:
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        c_i16_p = ctypes.POINTER(ctypes.c_int16)
        c_f64_p = ctypes.POINTER(ctypes.c_double)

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
            c_f32_p,
            c_f32_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            c_u8_p,
            c_f32_p,
            c_f64_p,
        ]
        self._lib.vamp_mimo_detect_batch.restype = ctypes.c_int32

        self._lib.vamp_mimo_decode_ldpc_batch.argtypes = [
            ctypes.c_void_p,
            c_u32_p,
            c_u32_p,
            c_u32_p,
            c_u32_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            c_f32_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            c_u8_p,
            c_u8_p,
            c_f64_p,
        ]
        self._lib.vamp_mimo_decode_ldpc_batch.restype = ctypes.c_int32

        self._lib.vamp_mimo_decode_nr_ldpc_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            c_f32_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            c_u8_p,
            c_u8_p,
            c_f64_p,
        ]
        self._lib.vamp_mimo_decode_nr_ldpc_f32.restype = ctypes.c_int32

        self._lib.vamp_mimo_decode_nr_ldpc_i8.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            c_i8_p,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            c_u8_p,
            c_u8_p,
            c_f64_p,
        ]
        self._lib.vamp_mimo_decode_nr_ldpc_i8.restype = ctypes.c_int32

        self._lib.vamp_mimo_decode_nr_ldpc_i8_packed.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            c_i8_p,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            c_u32_p,
            c_u8_p,
            c_f64_p,
        ]
        self._lib.vamp_mimo_decode_nr_ldpc_i8_packed.restype = ctypes.c_int32

        self._lib.vamp_mimo_decode_nr_ldpc_harq_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            c_i16_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            c_u8_p,
            c_u32_p,
            c_f64_p,
        ]
        self._lib.vamp_mimo_decode_nr_ldpc_harq_slot.restype = ctypes.c_int32

        self._lib.vamp_mimo_estimate_channel_ofdm.argtypes = [
            ctypes.c_void_p,
            c_f32_p,
            c_f32_p,
            c_f32_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            c_f32_p,
            c_f32_p,
            c_f64_p,
        ]
        self._lib.vamp_mimo_estimate_channel_ofdm.restype = ctypes.c_int32

        self._lib.vamp_mimo_phy_slot_rx.argtypes = [
            ctypes.c_void_p,
            c_f32_p,
            c_f32_p,
            c_f32_p,
            c_f32_p,
            c_f32_p,
            c_u32_p,
            c_u32_p,
            c_u32_p,
            c_u32_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            c_u8_p,
            c_u8_p,
            c_f32_p,
            c_f32_p,
            c_f64_p,
        ]
        self._lib.vamp_mimo_phy_slot_rx.restype = ctypes.c_int32

    @property
    def device_name(self) -> str:
        buf = ctypes.create_string_buffer(256)
        n = self._lib.vamp_mimo_device_name(self._handle, buf, len(buf))
        return buf.raw[:n].decode("utf-8", errors="replace")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.vamp_mimo_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "GpuPhyEngine":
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
        backend: str = "slot-vamp",
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Detect a batch of complex MIMO observations on GPU.

        Args:
            h_complex: Complex channel tensor `(B_ch, M_rx, N_tx)`.
            y_complex: Complex observations `(B_ch, L_sym, M_rx)` or `(B_ch, M_rx)`.
            noise_var_complex: Complex noise variance `N_0` (`E[|w_c|^2] = N_0`).
            modulation: `'qpsk'`, `'16qam'`, `'64qam'`, or `'256qam'`.
            subcube_k: Local-ML subcube search size `K` (0..10, for `cg-vamp` / `eigen-vamp`).
            backend: `'slot-vamp'`, `'ep'`, `'cg-vamp'`, or `'eigen-vamp'`.

        Returns:
            `(bits, llrs, gpu_compute_ms)` with shape `(B_ch, L_sym, 2 * N_tx * bpr)`.
        """
        cid, bpr, is_complex = CONSTELLATION_IDS[modulation.lower()]
        if not is_complex:
            raise ValueError("BPSK is real-valued; pass complex modulation or use QPSK+")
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

        a_real = _complex_h_to_real_equiv(h, 1.0 / math.sqrt(2.0))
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

    def decode_ldpc(
        self,
        graph: LdpcGraph,
        llrs: np.ndarray,
        max_iters: int = 25,
        norm_factor: float = 0.75,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Run batched GPU Normalized Min-Sum LDPC Belief-Propagation decoding.

        Args:
            graph: `LdpcGraph` built from any sparse/dense parity-check matrix (e.g. 5G NR BG1/BG2).
            llrs: Input channel LLRs of shape `(..., N)` (`log(P(b=1)/P(b=0))`).
            max_iters: Maximum BP iterations (default 25).
            norm_factor: Normalized Min-Sum alpha scaling (default 0.75).

        Returns:
            `(decoded_bits, converged_mask, gpu_compute_ms)` preserving leading batch shape.
        """
        llr_arr = np.ascontiguousarray(llrs, dtype=np.float32)
        orig_shape = llr_arr.shape
        if orig_shape[-1] != graph.n:
            raise ValueError(f"LLR last dim {orig_shape[-1]} != LDPC N={graph.n}")
        flat = llr_arr.reshape(-1, graph.n)
        num_cw = int(flat.shape[0])

        out_bits = np.empty(num_cw * graph.n, dtype=np.uint8)
        out_conv = np.empty(num_cw, dtype=np.uint8)
        compute_ms = ctypes.c_double(0.0)

        rc = self._lib.vamp_mimo_decode_ldpc_batch(
            self._handle,
            graph.check_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            graph.edge_var.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            graph.var_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            graph.var_edges.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            graph.n,
            graph.m,
            graph.num_edges,
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            num_cw,
            int(max_iters),
            ctypes.c_float(float(norm_factor)),
            out_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(compute_ms),
        )
        if rc != 0:
            raise RuntimeError(f"vamp_mimo_decode_ldpc_batch failed with code {rc}")

        bits_shaped = out_bits.reshape(orig_shape)
        conv_shaped = out_conv.astype(bool).reshape(orig_shape[:-1])
        return bits_shaped, conv_shaped, float(compute_ms.value)

    def decode_nr_ldpc(
        self,
        k: int,
        n_tx: int,
        llrs: np.ndarray,
        bg: str | int = "auto",
        max_iters: int = 12,
        norm_factor: float = 0.75,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Run native 3GPP TS 38.212 5G NR Layered Quasi-Cyclic LDPC decoding (`f32` LLRs).

        Accepts compact rate-matched transmitted LLRs `(..., n_tx)` (`log(P(b=1)/P(b=0))`)
        directly on GPU with zero host `2*Z` / filler expansion and returns `(info_bits, converged, ms)`.
        """
        bg_map = {"auto": 0, "bg1": 1, "bg2": 2}
        bg_id = bg_map[bg.lower()] if isinstance(bg, str) else int(bg)
        llr_arr = np.ascontiguousarray(llrs, dtype=np.float32)
        orig_shape = llr_arr.shape
        if orig_shape[-1] != int(n_tx):
            raise ValueError(f"LLR last dim {orig_shape[-1]} != n_tx={n_tx}")
        flat = llr_arr.reshape(-1, int(n_tx))
        num_cw = int(flat.shape[0])

        out_bits = np.empty(num_cw * int(k), dtype=np.uint8)
        out_conv = np.empty(num_cw, dtype=np.uint8)
        compute_ms = ctypes.c_double(0.0)

        rc = self._lib.vamp_mimo_decode_nr_ldpc_f32(
            self._handle,
            bg_id,
            int(k),
            int(n_tx),
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            num_cw,
            int(max_iters),
            ctypes.c_float(float(norm_factor)),
            out_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(compute_ms),
        )
        if rc != 0:
            raise RuntimeError(f"vamp_mimo_decode_nr_ldpc_f32 failed with code {rc}")

        bits_shaped = out_bits.reshape(*orig_shape[:-1], int(k))
        conv_shaped = out_conv.astype(bool).reshape(orig_shape[:-1])
        return bits_shaped, conv_shaped, float(compute_ms.value)

    def decode_nr_ldpc_i8(
        self,
        k: int,
        n_tx: int,
        llrs_i8: np.ndarray,
        llr_scale: float = 0.25,
        bg: str | int = "auto",
        max_iters: int = 12,
        norm_factor: float = 0.75,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Run native 3GPP TS 38.212 5G NR Layered QC-LDPC decoding on 8-bit `int8` LLRs."""
        bg_map = {"auto": 0, "bg1": 1, "bg2": 2}
        bg_id = bg_map[bg.lower()] if isinstance(bg, str) else int(bg)
        llr_arr = np.ascontiguousarray(llrs_i8, dtype=np.int8)
        orig_shape = llr_arr.shape
        if orig_shape[-1] != int(n_tx):
            raise ValueError(f"LLR last dim {orig_shape[-1]} != n_tx={n_tx}")
        flat = llr_arr.reshape(-1, int(n_tx))
        num_cw = int(flat.shape[0])

        out_bits = np.empty(num_cw * int(k), dtype=np.uint8)
        out_conv = np.empty(num_cw, dtype=np.uint8)
        compute_ms = ctypes.c_double(0.0)

        rc = self._lib.vamp_mimo_decode_nr_ldpc_i8(
            self._handle,
            bg_id,
            int(k),
            int(n_tx),
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            ctypes.c_float(float(llr_scale)),
            num_cw,
            int(max_iters),
            ctypes.c_float(float(norm_factor)),
            out_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(compute_ms),
        )
        if rc != 0:
            raise RuntimeError(f"vamp_mimo_decode_nr_ldpc_i8 failed with code {rc}")

        bits_shaped = out_bits.reshape(*orig_shape[:-1], int(k))
        conv_shaped = out_conv.astype(bool).reshape(orig_shape[:-1])
        return bits_shaped, conv_shaped, float(compute_ms.value)

    def decode_nr_ldpc_i8_packed(
        self,
        k: int,
        n_tx: int,
        llrs_i8: np.ndarray,
        llr_scale: float = 0.25,
        bg: str | int = "auto",
        max_iters: int = 12,
        norm_factor: float = 0.75,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Run native 3GPP TS 38.212 5G NR Layered QC-LDPC decoding on 8-bit `int8` LLRs,
        returning 32-bit packed words (`(..., ceil(k / 32))` `uint32`) with zero CPU bit-unpacking."""
        bg_map = {"auto": 0, "bg1": 1, "bg2": 2}
        bg_id = bg_map[bg.lower()] if isinstance(bg, str) else int(bg)
        llr_arr = np.ascontiguousarray(llrs_i8, dtype=np.int8)
        orig_shape = llr_arr.shape
        if orig_shape[-1] != int(n_tx):
            raise ValueError(f"LLR last dim {orig_shape[-1]} != n_tx={n_tx}")
        flat = llr_arr.reshape(-1, int(n_tx))
        num_cw = int(flat.shape[0])
        words_per_cw = (int(k) + 31) // 32

        out_words = np.empty(num_cw * words_per_cw, dtype=np.uint32)
        out_conv = np.empty(num_cw, dtype=np.uint8)
        compute_ms = ctypes.c_double(0.0)

        rc = self._lib.vamp_mimo_decode_nr_ldpc_i8_packed(
            self._handle,
            bg_id,
            int(k),
            int(n_tx),
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            ctypes.c_float(float(llr_scale)),
            num_cw,
            int(max_iters),
            ctypes.c_float(float(norm_factor)),
            out_words.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(compute_ms),
        )
        if rc != 0:
            raise RuntimeError(f"vamp_mimo_decode_nr_ldpc_i8_packed failed with code {rc}")

        words_shaped = out_words.reshape(*orig_shape[:-1], words_per_cw)
        conv_shaped = out_conv.astype(bool).reshape(orig_shape[:-1])
        return words_shaped, conv_shaped, float(compute_ms.value)

    def decode_nr_ldpc_harq_slot(
        self,
        in_f_i16: np.ndarray,
        bg: str,
        z: int,
        k_prime: int,
        num_cbs: int,
        e1: int,
        q_m: int = 2,
        rv_index: int = 0,
        harq_pid: int = 0,
        clear_harq: bool = True,
        first_r_e2: Optional[int] = None,
        e2: Optional[int] = None,
        tbs_lbrm: int = 0,
        sign_scale: float = 1.0,
        llr_scale: float = 0.25,
        max_iters: int = 12,
        norm_factor: float = 0.75,
        crc_type: str = "crc24b",
        oai_msb_bytes: bool = False,
        zero_failed_cb: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Run fused 1-submit GPU 3GPP TS 38.212 HARQ slot decode:
        Bit De-Interleave -> Circular-Buffer RV0-RV3 HARQ Combining -> JIT QC-LDPC -> GPU CRC-24A/B/16.

        Returns `(out_data, crc_pass_bool [num_cbs], compute_ms)` where `out_data` is
        `(num_cbs, K/8)` `uint8` MSB-first bytes if `oai_msb_bytes=True`, else
        `(num_cbs, ceil(k_prime/32))` `uint32` LSB-first words.
        """
        bg_map = {"bg1": 1, "1": 1, "bg2": 2, "2": 2}
        bg_id = bg_map.get(str(bg).lower())
        if bg_id is None:
            raise ValueError(f"bg must be 'bg1' or 'bg2', got {bg!r}")
        crc_map = {"none": 0, "crc24a": 1, "24a": 1, "crc24b": 2, "24b": 2, "crc16": 3, "16": 3}
        crc_id = crc_map.get(str(crc_type).lower())
        if crc_id is None:
            raise ValueError(f"Unsupported crc_type {crc_type!r}")
        r_e2 = int(num_cbs if first_r_e2 is None else first_r_e2)
        e2_val = int(e1 if e2 is None else e2)
        arr = np.ascontiguousarray(in_f_i16, dtype=np.int16).ravel()
        flags = (1 if oai_msb_bytes else 0) | (2 if zero_failed_cb else 0)

        if oai_msb_bytes:
            k_full = (22 if bg_id == 1 else 10) * int(z)
            out_arr = np.empty((int(num_cbs), k_full // 8), dtype=np.uint8)
        else:
            words_per_cb = (int(k_prime) + 31) // 32
            out_arr = np.empty((int(num_cbs), words_per_cb), dtype=np.uint32)
        out_pass = np.empty(int(num_cbs), dtype=np.uint8)
        passed_cnt = ctypes.c_uint32(0)
        compute_ms = ctypes.c_double(0.0)

        rc = self._lib.vamp_mimo_decode_nr_ldpc_harq_slot(
            self._handle,
            bg_id,
            int(z),
            int(k_prime),
            int(num_cbs),
            r_e2,
            int(e1),
            e2_val,
            int(q_m),
            int(rv_index),
            int(tbs_lbrm),
            int(harq_pid),
            1 if clear_harq else 0,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            ctypes.c_float(float(sign_scale)),
            ctypes.c_float(float(llr_scale)),
            int(max_iters),
            ctypes.c_float(float(norm_factor)),
            crc_id,
            flags,
            ctypes.c_void_p(out_arr.ctypes.data),
            out_pass.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(passed_cnt),
            ctypes.byref(compute_ms),
        )
        if rc != 0:
            raise RuntimeError(f"vamp_mimo_decode_nr_ldpc_harq_slot failed with code {rc}")
        return out_arr, out_pass.astype(bool), float(compute_ms.value)

    def estimate_ofdm_channel(
        self,
        y_pilots: np.ndarray,
        pilot_mat: np.ndarray,
        w_freq: np.ndarray,
        inv_pilot_energy: float,
        real_scale: float = 1.0 / math.sqrt(2.0),
        return_real_equiv: bool = False,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
        """Run batched GPU OFDM DMRS Least-Squares + Wiener/LMMSE (or Linear) channel estimation.

        Args:
            y_pilots: Complex pilot observations `(num_slots, n_pilots, m_rx, l_pilots)`.
            pilot_mat: Orthogonal DMRS pilot matrix `(n_tx, l_pilots)`.
            w_freq: Frequency interpolation matrix `(n_sc, n_pilots)`.
            inv_pilot_energy: `1.0 / (pilot_power * l_pilots)`.
            real_scale: Scale applied to `a_est_real` (default `1/sqrt(2)`).
            return_real_equiv: If True, also return real-equivalent `a_est_real`.

        Returns:
            `(h_est_c, a_est_real_or_none, gpu_compute_ms)` with `h_est_c` of shape
            `(num_slots, n_sc, m_rx, n_tx)` (`complex64`).
        """
        yp = np.ascontiguousarray(y_pilots, dtype=np.complex64)
        pm = np.ascontiguousarray(pilot_mat, dtype=np.complex64)
        wf = np.ascontiguousarray(w_freq, dtype=np.complex64)
        if yp.ndim == 3:
            yp = yp[None, :, :, :]
        num_slots, n_pilots, m_rx, l_pilots = yp.shape
        n_tx, l_p2 = pm.shape
        n_sc, n_p2 = wf.shape
        if l_p2 != l_pilots or n_p2 != n_pilots:
            raise ValueError(
                f"Shape mismatch: y_pilots={yp.shape}, pilot_mat={pm.shape}, w_freq={wf.shape}"
            )

        out_h_f32 = np.empty(num_slots * n_sc * m_rx * n_tx * 2, dtype=np.float32)
        out_a_f32 = (
            np.empty(num_slots * n_sc * (2 * m_rx) * (2 * n_tx), dtype=np.float32)
            if return_real_equiv
            else None
        )
        a_ptr = (
            out_a_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if out_a_f32 is not None
            else ctypes.POINTER(ctypes.c_float)()
        )
        compute_ms = ctypes.c_double(0.0)

        rc = self._lib.vamp_mimo_estimate_channel_ofdm(
            self._handle,
            _as_interleaved_f32(yp).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            _as_interleaved_f32(pm).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            _as_interleaved_f32(wf).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            m_rx,
            n_tx,
            l_pilots,
            n_pilots,
            n_sc,
            num_slots,
            ctypes.c_float(float(inv_pilot_energy)),
            ctypes.c_float(float(real_scale)),
            out_h_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            a_ptr,
            ctypes.byref(compute_ms),
        )
        if rc != 0:
            raise RuntimeError(f"vamp_mimo_estimate_channel_ofdm failed with code {rc}")

        h_est_c = out_h_f32.view(np.complex64).reshape(num_slots, n_sc, m_rx, n_tx)
        a_est = (
            out_a_f32.reshape(num_slots, n_sc, 2 * m_rx, 2 * n_tx)
            if out_a_f32 is not None
            else None
        )
        return h_est_c, a_est, float(compute_ms.value)

    def receive_ofdm_slot_e2e(
        self,
        y_pilots: np.ndarray,
        pilot_mat: np.ndarray,
        w_freq: np.ndarray,
        y_data_c: np.ndarray,
        graph: LdpcGraph,
        sc_per_cw: int,
        inv_pilot_energy: float,
        noise_var_complex: float,
        modulation: str = "16qam",
        detector: str = "slot-vamp",
        ldpc_iters: int = 25,
        ldpc_norm: float = 0.75,
        override_h_c: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
        """Run the fused GPU-resident 5G OFDM PHY receiver in one call (zero CPU round-trips):

        `GPU DMRS ChEst -> GPU Soft-Output MIMO -> GPU Frequency Deinterleave -> GPU LDPC BP`

        Args:
            y_pilots: `(num_slots, n_pilots, m_rx, l_pilots)` complex64 pilot observations.
            pilot_mat: `(n_tx, l_pilots)` complex64 orthogonal DMRS pilots.
            w_freq: `(n_sc, n_pilots)` complex64 Wiener/LMMSE or Linear interpolation matrix.
            y_data_c: `(num_slots, n_sc, syms_per_slot, m_rx)` complex64 received data grid.
            graph: `LdpcGraph` with `graph.n == sc_per_cw * 2 * n_tx * bits_per_real`.
            sc_per_cw: Number of widely spaced subcarriers per LDPC codeword (e.g. 4).
            inv_pilot_energy: `1.0 / (pilot_power * l_pilots)`.
            noise_var_complex: Complex noise variance `N_0` (`E[|w_c|^2] = N_0`).
            modulation: `'qpsk'`, `'16qam'`, `'64qam'`, or `'256qam'`.
            detector: `'slot-mmse'`, `'slot-vamp'`, or `'ep'`.
            ldpc_iters: Max LDPC BP iterations (default 25).
            ldpc_norm: Normalized Min-Sum alpha (default 0.75).
            override_h_c: Optional `(num_slots, n_sc, m_rx, n_tx)` complex64 perfect CSI override.

        Returns:
            `(decoded_bits [num_cw, N], converged [num_cw], h_est_c [num_slots, n_sc, m_rx, n_tx],`
            ` cw_llrs [num_cw, N], stage_ms_dict)`
        """
        cid, bpr, is_complex = CONSTELLATION_IDS[modulation.lower()]
        if not is_complex:
            raise ValueError("OFDM PHY receiver requires complex modulation (qpsk..256qam)")
        det_id = PHY_DETECTOR_IDS[detector.lower()]

        yp = np.ascontiguousarray(y_pilots, dtype=np.complex64)
        pm = np.ascontiguousarray(pilot_mat, dtype=np.complex64)
        wf = np.ascontiguousarray(w_freq, dtype=np.complex64)
        yd = np.ascontiguousarray(y_data_c, dtype=np.complex64)
        if yp.ndim == 3:
            yp = yp[None, :, :, :]
        if yd.ndim == 3:
            yd = yd[None, :, :, :]

        num_slots, n_pilots, m_rx, l_pilots = yp.shape
        n_tx, l_p2 = pm.shape
        n_sc, n_p2 = wf.shape
        if yd.shape != (num_slots, n_sc, yd.shape[2], m_rx) or l_p2 != l_pilots or n_p2 != n_pilots:
            raise ValueError(
                f"Shape mismatch: y_pilots={yp.shape}, pilot_mat={pm.shape}, "
                f"w_freq={wf.shape}, y_data={yd.shape}"
            )
        syms_per_slot = int(yd.shape[2])
        inv_sqrt2 = 1.0 / math.sqrt(2.0)

        y_data_real = np.ascontiguousarray(
            np.concatenate([yd.real, yd.imag], axis=-1).reshape(-1, 2 * m_rx),
            dtype=np.float32,
        )
        override_a = (
            _complex_h_to_real_equiv(override_h_c, inv_sqrt2)
            if override_h_c is not None
            else None
        )
        override_ptr = (
            override_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if override_a is not None
            else ctypes.POINTER(ctypes.c_float)()
        )

        total_bits = num_slots * n_sc * syms_per_slot * (2 * n_tx) * bpr
        if total_bits % graph.n != 0:
            raise ValueError(f"total_bits ({total_bits}) not divisible by graph.n ({graph.n})")
        num_cw = total_bits // graph.n

        out_bits = np.empty(total_bits, dtype=np.uint8)
        out_conv = np.empty(num_cw, dtype=np.uint8)
        out_h_f32 = np.empty(num_slots * n_sc * m_rx * n_tx * 2, dtype=np.float32)
        out_llrs = np.empty(total_bits, dtype=np.float32)
        stage_ms = (ctypes.c_double * 3)(0.0, 0.0, 0.0)

        rc = self._lib.vamp_mimo_phy_slot_rx(
            self._handle,
            _as_interleaved_f32(yp).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            _as_interleaved_f32(pm).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            _as_interleaved_f32(wf).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_data_real.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            override_ptr,
            graph.check_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            graph.edge_var.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            graph.var_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            graph.var_edges.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            graph.n,
            graph.m,
            graph.num_edges,
            m_rx,
            n_tx,
            l_pilots,
            n_pilots,
            n_sc,
            syms_per_slot,
            num_slots,
            int(sc_per_cw),
            ctypes.c_float(float(inv_pilot_energy)),
            ctypes.c_float(float(inv_sqrt2)),
            ctypes.c_float(float(noise_var_complex) * 0.5),
            cid,
            det_id,
            int(ldpc_iters),
            ctypes.c_float(float(ldpc_norm)),
            out_bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_conv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_h_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_llrs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            stage_ms,
        )
        if rc != 0:
            raise RuntimeError(f"vamp_mimo_phy_slot_rx failed with code {rc}")

        h_est_c = out_h_f32.view(np.complex64).reshape(num_slots, n_sc, m_rx, n_tx)
        timings = {
            "chest_ms": float(stage_ms[0]),
            "mimo_ms": float(stage_ms[1]),
            "ldpc_ms": float(stage_ms[2]),
            "total_ms": float(stage_ms[0] + stage_ms[1] + stage_ms[2]),
        }
        return (
            out_bits.reshape(num_cw, graph.n),
            out_conv.astype(bool),
            h_est_c,
            out_llrs.reshape(num_cw, graph.n),
            timings,
        )


# Backwards-compatible alias for v0.1 callers
GpuMimoDetector = GpuPhyEngine

from .sionna import (  # noqa: E402
    SionnaGpuChannelEstimator,
    SionnaGpuLdpcDecoder,
    SionnaGpuMimoDetector,
    SionnaGpuPhyReceiver,
    SionnaMimoDetector,
)

__all__ = [
    "BACKEND_IDS",
    "CONSTELLATION_IDS",
    "PHY_DETECTOR_IDS",
    "GpuMimoDetector",
    "GpuPhyEngine",
    "LdpcGraph",
    "SionnaGpuChannelEstimator",
    "SionnaGpuLdpcDecoder",
    "SionnaGpuMimoDetector",
    "SionnaGpuPhyReceiver",
    "SionnaMimoDetector",
    "build_linear_ls_freq_matrix",
    "build_wiener_freq_matrix",
    "encode_rate_half_systematic",
    "generate_dft_pilots",
]
