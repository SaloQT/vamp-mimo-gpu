"""GNU Radio Python sync_block for cross-vendor GPU MIMO soft-output detection.

Works natively inside GNU Radio 3.10+ flowgraphs (subclasses `gnuradio.gr.sync_block`)
AND works in standalone NumPy mode when GNU Radio is not installed on the host machine.

Stream interface per item (vectorized per MIMO channel coherence block / OFDM subcarrier):
  - Input 0: `y` complex64 vector of length `syms_per_ch * m_rx`
  - Input 1: `h` complex64 vector of length `m_rx * n_tx`
  - Output 0: `llrs` float32 vector of length `syms_per_ch * 2 * n_tx * bits_per_real`
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np

from . import CONSTELLATION_IDS, GpuPhyEngine

try:
    from gnuradio import gr  # type: ignore

    _HAS_GNURADIO = True
    _SyncBlockBase = gr.sync_block
except ImportError:
    _HAS_GNURADIO = False

    class _SyncBlockBase:
        """Minimal drop-in base class matching `gnuradio.gr.sync_block` for standalone tests."""

        def __init__(self, name: str, in_sig, out_sig):
            self._name = name
            self._in_sig = in_sig
            self._out_sig = out_sig

        def name(self) -> str:
            return self._name


class GpuMimoPhySyncBlock(_SyncBlockBase):
    """GNU Radio `gr.sync_block` offloading batched MIMO detection to Vulkan/Metal/DX12 GPU.

    Each input stream item represents one coherence block / subcarrier (`syms_per_ch` OFDM
    symbols sharing channel `H [m_rx, n_tx]`). GNU Radio naturally passes `noutput_items`
    consecutive items into `work()`, which are dispatched as a single coalesced GPU batch.
    """

    def __init__(
        self,
        m_rx: int = 16,
        n_tx: int = 16,
        syms_per_ch: int = 14,
        modulation: str = "16qam",
        noise_var: float = 0.02,
        backend: str = "slot-vamp",
        subcube_k: int = 8,
        lib_path: str | Path | None = None,
    ):
        _, bpr, is_complex = CONSTELLATION_IDS[modulation.lower()]
        if not is_complex:
            raise ValueError("GNU Radio complex64 block requires complex modulation (qpsk..256qam)")

        self.m_rx = int(m_rx)
        self.n_tx = int(n_tx)
        self.syms_per_ch = int(syms_per_ch)
        self.modulation = modulation.lower()
        self.noise_var = float(noise_var)
        self.backend = backend.lower()
        self.subcube_k = int(subcube_k)
        self.out_llrs_per_item = self.syms_per_ch * 2 * self.n_tx * bpr

        super().__init__(
            name="vamp_mimo_gpu_detector",
            in_sig=[
                (np.complex64, self.syms_per_ch * self.m_rx),
                (np.complex64, self.m_rx * self.n_tx),
            ],
            out_sig=[
                (np.float32, self.out_llrs_per_item),
            ],
        )
        self.engine = GpuPhyEngine(lib_path=lib_path)
        self.last_gpu_ms: float = 0.0

    def set_noise_var(self, noise_var: float) -> None:
        self.noise_var = float(noise_var)

    def work(self, input_items, output_items) -> int:
        y_in = input_items[0]
        h_in = input_items[1]
        llrs_out = output_items[0]
        n_items = min(len(y_in), len(h_in), len(llrs_out))
        if n_items <= 0:
            return 0

        y_batch = np.asarray(y_in[:n_items], dtype=np.complex64).reshape(
            n_items, self.syms_per_ch, self.m_rx
        )
        h_batch = np.asarray(h_in[:n_items], dtype=np.complex64).reshape(
            n_items, self.m_rx, self.n_tx
        )

        _, llrs, gpu_ms = self.engine.detect_complex(
            h_batch,
            y_batch,
            noise_var_complex=self.noise_var,
            modulation=self.modulation,
            subcube_k=self.subcube_k,
            backend=self.backend,
        )
        self.last_gpu_ms = gpu_ms
        llrs_out[:n_items] = llrs.reshape(n_items, self.out_llrs_per_item)
        return n_items

    def close(self) -> None:
        self.engine.close()


def generate_grc_block_yaml() -> str:
    """Return a ready-to-install GNU Radio Companion (`.block.yml`) descriptor."""
    return """id: vamp_mimo_gpu_detector
label: GPU MIMO Soft Detector (Vulkan/Metal)
category: '[vamp-mimo-gpu]'

parameters:
- id: m_rx
  label: RX Antennas (M)
  dtype: int
  default: '16'
- id: n_tx
  label: TX Streams (N)
  dtype: int
  default: '16'
- id: syms_per_ch
  label: OFDM Symbols / Block
  dtype: int
  default: '14'
- id: modulation
  label: Modulation
  dtype: string
  default: "'16qam'"
- id: noise_var
  label: Complex Noise Var (N0)
  dtype: real
  default: '0.02'
- id: backend
  label: GPU Solver
  dtype: string
  default: "'slot-vamp'"

inputs:
- label: y_rx
  domain: stream
  dtype: complex
  vlen: ${ syms_per_ch * m_rx }
- label: h_csi
  domain: stream
  dtype: complex
  vlen: ${ m_rx * n_tx }

outputs:
- label: soft_llrs
  domain: stream
  dtype: float
  vlen: ${ syms_per_ch * 2 * n_tx * (1 if modulation == 'qpsk' else (2 if modulation == '16qam' else (3 if modulation == '64qam' else 4))) }

templates:
  imports: from vamp_mimo_gpu.gnuradio_block import GpuMimoPhySyncBlock
  make: GpuMimoPhySyncBlock(m_rx=${m_rx}, n_tx=${n_tx}, syms_per_ch=${syms_per_ch}, modulation=${modulation}, noise_var=${noise_var}, backend=${backend})
  callbacks:
  - set_noise_var(${noise_var})

file_format: 1
"""


def _smoke_test() -> None:
    """Verify GNU Radio sync_block streaming `work()` API directly on GPU."""
    rng = np.random.default_rng(77)
    m_rx, n_tx, syms_per_ch = 16, 16, 14
    n_items = 256  # 256 subcarriers x 14 symbols = 3,584 MIMO vectors per work() call
    snr_db = 20.0
    snr_lin = 10.0 ** (snr_db / 10.0)

    block = GpuMimoPhySyncBlock(
        m_rx=m_rx,
        n_tx=n_tx,
        syms_per_ch=syms_per_ch,
        modulation="16qam",
        noise_var=1.0,
        backend="slot-vamp",
    )
    try:
        levels = np.array([-3, -1, 1, 3], dtype=np.float64) / math.sqrt(5.0)
        gray = np.array([0, 1, 3, 2], dtype=np.uint8)
        lut = np.empty(4, dtype=np.int64)
        lut[gray] = np.arange(4)

        hc = (
            rng.normal(size=(n_items, m_rx, n_tx)) + 1j * rng.normal(size=(n_items, m_rx, n_tx))
        ) / math.sqrt(2.0) * math.sqrt(snr_lin / n_tx)
        bits = rng.integers(0, 2, size=(n_items, syms_per_ch, 2 * n_tx, 2), dtype=np.uint8)
        g_idx = (bits[..., 0] << 1) | bits[..., 1]
        x_real = levels[lut[g_idx]]
        x_c = (x_real[..., :n_tx] + 1j * x_real[..., n_tx:]) / math.sqrt(2.0)
        w_c = (
            rng.normal(size=(n_items, syms_per_ch, m_rx))
            + 1j * rng.normal(size=(n_items, syms_per_ch, m_rx))
        ) / math.sqrt(2.0)
        y_c = (np.einsum("bmn,bln->blm", hc, x_c) + w_c).astype(np.complex64)

        y_stream = y_c.reshape(n_items, syms_per_ch * m_rx)
        h_stream = hc.astype(np.complex64).reshape(n_items, m_rx * n_tx)
        out_stream = np.empty((n_items, block.out_llrs_per_item), dtype=np.float32)

        # Warmup + timed work() call
        n_prod = block.work([y_stream, h_stream], [out_stream])
        n_prod = block.work([y_stream, h_stream], [out_stream])
        assert n_prod == n_items

        hard_bits = (out_stream > 0.0).astype(np.uint8)
        true_bits = bits.reshape(n_items, -1)
        ber = float(np.mean(hard_bits != true_bits))
        mbps = (true_bits.size / 1e6) / (block.last_gpu_ms / 1e3)
        mode_str = "GNU Radio gr.sync_block" if _HAS_GNURADIO else "standalone gr.sync_block shim"
        print(
            f"[GNU Radio Block OK] ({mode_str}) on {block.engine.device_name}: "
            f"{n_items} items ({n_items * syms_per_ch} 16x16 16-QAM vecs), "
            f"BER={ber*100:.3f}%, GPU={block.last_gpu_ms:.2f} ms ({mbps:.1f} Mbps)"
        )
        assert ber < 0.02, f"Unexpectedly high BER in GNU Radio block: {ber}"
    finally:
        block.close()


if __name__ == "__main__":
    _smoke_test()
