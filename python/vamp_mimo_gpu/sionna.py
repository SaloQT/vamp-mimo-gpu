"""Drop-in NVIDIA Sionna / TensorFlow / PyTorch / NumPy wrappers for vamp-mimo-gpu.

Allows wireless researchers on AMD GPUs (Vulkan), Apple Silicon (Metal), or Intel/NVIDIA
machines to replace CPU-fallback Sionna PHY blocks (`LSChannelEstimator`, `EPDetector`,
`KBestDetector`, `LDPC5GDecoder`) with cross-vendor GPU acceleration and zero CUDA lock-in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from . import (
    GpuPhyEngine,
    LdpcGraph,
    build_linear_ls_freq_matrix,
    build_wiener_freq_matrix,
)


def _to_numpy(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def _wrap_like(arr: np.ndarray, template):
    """Return a TensorFlow / PyTorch tensor if `template` is one, else NumPy."""
    mod = type(template).__module__
    if mod.startswith("tensorflow"):
        import tensorflow as tf

        return tf.convert_to_tensor(arr)
    if mod.startswith("torch"):
        import torch

        return torch.from_numpy(arr)
    return arr


class SionnaGpuChannelEstimator:
    """Drop-in GPU OFDM DMRS Channel Estimator (LS + Wiener/LMMSE or Linear interpolation).

    Accepts complex tensors `y_pilots: [B, N_pilots, M_rx, L_pilots]` and `pilot_mat: [N_tx, L_pilots]`.
    """

    def __init__(
        self,
        n_sc: int,
        pilot_indices,
        sc_spacing_hz: float = 30_000.0,
        tau_rms_sec: float = 300e-9,
        mode: str = "lmmse",
        engine: Optional[GpuPhyEngine] = None,
        lib_path: str | Path | None = None,
    ):
        self.n_sc = int(n_sc)
        self.pilot_indices = [int(i) for i in pilot_indices]
        self.sc_spacing_hz = float(sc_spacing_hz)
        self.tau_rms_sec = float(tau_rms_sec)
        self.mode = mode.lower()
        self._owns_engine = engine is None
        self.engine = engine if engine is not None else GpuPhyEngine(lib_path=lib_path)
        self._expand_buf: Optional[np.ndarray] = None
        self._w_lin = build_linear_ls_freq_matrix(self.n_sc, self.pilot_indices)

    def __call__(self, y_pilots, pilot_mat, inv_pilot_energy: float, ls_noise_var: float = 1e-2):
        yp_np = _to_numpy(y_pilots)
        pm_np = _to_numpy(pilot_mat)
        if self.mode == "lmmse":
            w_freq = build_wiener_freq_matrix(
                self.n_sc,
                self.pilot_indices,
                self.sc_spacing_hz,
                self.tau_rms_sec,
                ls_noise_var,
            )
        else:
            w_freq = self._w_lin
        h_est, _, _ = self.engine.estimate_ofdm_channel(
            yp_np, pm_np, w_freq, inv_pilot_energy=float(inv_pilot_energy)
        )
        return _wrap_like(h_est, y_pilots)


class SionnaGpuMimoDetector:
    """Drop-in GPU Soft-Output MIMO Detector (`slot-vamp`, `ep`, `cg-vamp`, `eigen-vamp`).

    Accepts `y: [B, L, M_rx]`, `h: [B, M_rx, N_tx]`, and complex noise variance `no`,
    returning soft bit LLRs `[B, L, 2 * N_tx * bits_per_real]` ready for LDPC decoding.
    """

    def __init__(
        self,
        modulation: str = "16qam",
        subcube_k: int = 8,
        backend: str = "slot-vamp",
        engine: Optional[GpuPhyEngine] = None,
        lib_path: str | Path | None = None,
    ):
        self.modulation = modulation
        self.subcube_k = int(subcube_k)
        self.backend = backend
        self._owns_engine = engine is None
        self.engine = engine if engine is not None else GpuPhyEngine(lib_path=lib_path)
        self._expand_buf: Optional[np.ndarray] = None

    def __call__(self, y, h, no: float):
        y_np = _to_numpy(y)
        h_np = _to_numpy(h)
        _, llrs, _ = self.engine.detect_complex(
            h_np,
            y_np,
            noise_var_complex=float(no),
            modulation=self.modulation,
            subcube_k=self.subcube_k,
            backend=self.backend,
        )
        return _wrap_like(llrs, y)


class SionnaGpuLdpcDecoder:
    """Drop-in GPU Normalized Min-Sum LDPC Decoder for Sionna `LDPC5GEncoder` or custom `pcm`.

    Accepts either an `LdpcGraph`, a binary parity-check matrix `pcm` (NumPy/SciPy sparse),
    or a real NVIDIA Sionna `LDPC5GEncoder` instance. When given an `LDPC5GEncoder`, it
    automatically prunes unused 3GPP TS 38.212 rows, restores the `2*Z` punctured systematic
    bits (`0.0` LLR) and `k_ldpc - k` zero-filler bits (`-20.0` LLR), runs GPU BP decoding,
    and returns the `[..., k]` decoded information bits - a true 1-line drop-in replacement
    for `sionna.phy.fec.ldpc.LDPC5GDecoder` on AMD Vulkan / Apple Metal!
    """

    def __init__(
        self,
        encoder_or_pcm,
        max_iters: int = 25,
        norm_factor: float = 0.75,
        sionna_sign_convention: bool = False,
        return_info_bits: Optional[int] = None,
        engine: Optional[GpuPhyEngine] = None,
        lib_path: str | Path | None = None,
    ):
        self._nr_puncture_2z = 0
        self._nr_k = None
        self._nr_k_ldpc = None
        self._nr_n_tx = None

        if isinstance(encoder_or_pcm, LdpcGraph):
            self.graph = encoder_or_pcm
            k_default = return_info_bits
        elif hasattr(encoder_or_pcm, "_pcm") and hasattr(encoder_or_pcm, "z") and hasattr(encoder_or_pcm, "k_ldpc"):
            # Real NVIDIA Sionna LDPC5GEncoder: apply exact 3GPP TS 38.212 PCM pruning + 2Z puncturing
            enc = encoder_or_pcm
            z = int(enc.z)
            k = int(enc.k)
            k_ldpc = int(enc.k_ldpc)
            n_tx = int(enc.n)
            sys_tx = k - 2 * z
            n_par_tx = n_tx - sys_tx
            pcm_full = enc._pcm.tocsr() if hasattr(enc._pcm, "tocsr") else np.asarray(enc._pcm)
            m_b_max = pcm_full.shape[0] // z
            m_b_used = max(4, min(m_b_max, (n_par_tx + z - 1) // z))
            m_used = m_b_used * z
            n_used = k_ldpc + m_used
            pcm_pruned = pcm_full[:m_used, :n_used]
            self.graph = LdpcGraph.from_parity_check_matrix(pcm_pruned)
            self._nr_puncture_2z = 2 * z
            self._nr_k = k
            self._nr_k_ldpc = k_ldpc
            self._nr_n_tx = n_tx
            k_default = k if return_info_bits is None else return_info_bits
        elif hasattr(encoder_or_pcm, "_pcm"):
            self.graph = LdpcGraph.from_parity_check_matrix(encoder_or_pcm._pcm)
            k_default = getattr(encoder_or_pcm, "k", return_info_bits)
        else:
            self.graph = LdpcGraph.from_parity_check_matrix(encoder_or_pcm)
            k_default = return_info_bits
        self.max_iters = int(max_iters)
        self.norm_factor = float(norm_factor)
        self.sionna_sign_convention = bool(sionna_sign_convention)
        self.return_info_bits = k_default
        self._owns_engine = engine is None
        self.engine = engine if engine is not None else GpuPhyEngine(lib_path=lib_path)
        self._expand_buf: Optional[np.ndarray] = None

    def __call__(self, llrs):
        llr_np = _to_numpy(llrs).astype(np.float32, copy=False)
        if self.sionna_sign_convention:
            llr_np = -llr_np

        if self._nr_k is not None and llr_np.shape[-1] == self._nr_n_tx:
            # Expand rate-matched 5G NR transmitted LLRs into pruned graph LLRs
            lead = llr_np.shape[:-1]
            flat = llr_np.reshape(-1, self._nr_n_tx)
            num_cw = flat.shape[0]
            k = self._nr_k
            k_ldpc = self._nr_k_ldpc
            p2z = self._nr_puncture_2z
            sys_tx = k - p2z
            n_par_tx = self._nr_n_tx - sys_tx
            n_g = self.graph.n
            fit = min(n_par_tx, n_g - k_ldpc)
            if self._expand_buf is None or self._expand_buf.shape != (num_cw, n_g):
                self._expand_buf = np.zeros((num_cw, n_g), dtype=np.float32)
                if k_ldpc > k:
                    self._expand_buf[:, k:k_ldpc] = -20.0
            expanded = self._expand_buf
            expanded[:, p2z:k] = flat[:, :sys_tx]
            expanded[:, k_ldpc : k_ldpc + fit] = flat[:, sys_tx : sys_tx + fit]
            bits, _, _ = self.engine.decode_ldpc(
                self.graph,
                expanded,
                max_iters=self.max_iters,
                norm_factor=self.norm_factor,
            )
            bits = bits.reshape(*lead, n_g)
        else:
            bits, _, _ = self.engine.decode_ldpc(
                self.graph,
                llr_np,
                max_iters=self.max_iters,
                norm_factor=self.norm_factor,
            )

        if self.return_info_bits is not None:
            bits = bits[..., : int(self.return_info_bits)]
        return _wrap_like(bits.astype(np.float32), llrs)


class SionnaGpuPhyReceiver:
    """Fused 1-call GPU-resident 5G OFDM PHY receiver (ChEst -> MIMO -> Deinterleave -> LDPC)."""

    def __init__(
        self,
        encoder_or_pcm,
        n_sc: int,
        pilot_indices,
        sc_per_cw: int = 4,
        modulation: str = "16qam",
        detector: str = "slot-vamp",
        sc_spacing_hz: float = 30_000.0,
        tau_rms_sec: float = 300e-9,
        ldpc_iters: int = 25,
        ldpc_norm: float = 0.75,
        engine: Optional[GpuPhyEngine] = None,
        lib_path: str | Path | None = None,
    ):
        if isinstance(encoder_or_pcm, LdpcGraph):
            self.graph = encoder_or_pcm
        elif hasattr(encoder_or_pcm, "_pcm"):
            self.graph = LdpcGraph.from_parity_check_matrix(encoder_or_pcm._pcm)
        else:
            self.graph = LdpcGraph.from_parity_check_matrix(encoder_or_pcm)
        self.n_sc = int(n_sc)
        self.pilot_indices = [int(i) for i in pilot_indices]
        self.sc_per_cw = int(sc_per_cw)
        self.modulation = modulation
        self.detector = detector
        self.sc_spacing_hz = float(sc_spacing_hz)
        self.tau_rms_sec = float(tau_rms_sec)
        self.ldpc_iters = int(ldpc_iters)
        self.ldpc_norm = float(ldpc_norm)
        self._owns_engine = engine is None
        self.engine = engine if engine is not None else GpuPhyEngine(lib_path=lib_path)
        self._expand_buf: Optional[np.ndarray] = None

    def __call__(
        self,
        y_pilots,
        pilot_mat,
        y_data_c,
        inv_pilot_energy: float,
        no: float,
        override_h_c=None,
    ):
        yp_np = _to_numpy(y_pilots)
        pm_np = _to_numpy(pilot_mat)
        yd_np = _to_numpy(y_data_c)
        ov_np = _to_numpy(override_h_c) if override_h_c is not None else None

        ls_noise_var = float(no) * float(inv_pilot_energy)
        w_freq = build_wiener_freq_matrix(
            self.n_sc,
            self.pilot_indices,
            self.sc_spacing_hz,
            self.tau_rms_sec,
            ls_noise_var,
        )
        bits, conv, h_est, llrs, timings = self.engine.receive_ofdm_slot_e2e(
            yp_np,
            pm_np,
            w_freq,
            yd_np,
            self.graph,
            sc_per_cw=self.sc_per_cw,
            inv_pilot_energy=float(inv_pilot_energy),
            noise_var_complex=float(no),
            modulation=self.modulation,
            detector=self.detector,
            ldpc_iters=self.ldpc_iters,
            ldpc_norm=self.ldpc_norm,
            override_h_c=ov_np,
        )
        return {
            "bits": _wrap_like(bits, y_data_c),
            "converged": conv,
            "h_est": _wrap_like(h_est, y_data_c),
            "llrs": _wrap_like(llrs, y_data_c),
            "timings_ms": timings,
        }


# Backwards-compatible alias for v0.1 callers
SionnaMimoDetector = SionnaGpuMimoDetector
