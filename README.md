# vamp-mimo-gpu

**Cross-vendor GPU soft-output MIMO detector in pure Rust + WGSL (`wgpu`).**

Runs natively on **AMD (Vulkan / DX12)**, **NVIDIA (Vulkan / DX12)**, **Apple Silicon (Metal)**, and **Intel GPUs** with zero CUDA vendor lock-in. Designed for Massive MIMO (`16x16` through `128x128` complex arrays, square or rectangular), supporting **BPSK, QPSK, 16-QAM, 64-QAM, and 256-QAM**, with calibrated **soft Log-Likelihood Ratios (LLRs)** ready for LDPC / Polar / Turbo FEC decoders.

![3GPP CDL Coded LDPC BLER on AMD Radeon RX 9070 XT](figures/bler_3gpp_cdl.svg)

## Why this exists

Standard linear MIMO receivers (ZF / MMSE) are fast but lose **2-3+ dB** of link margin on heavily loaded or spatially correlated arrays. Sphere decoders recover the loss at high SNR, but their runtime explodes at low SNR or large antenna counts. Vanilla Approximate Message Passing (AMP) is fast on ideal i.i.d. Gaussian channels, but diverges sharply on realistic spatially correlated antennas.

`vamp-mimo-gpu` combines two clean-room GPU solver backends with bounded discrete local-ML refinement and noise-floor-gated soft-LLR calibration:

- **Matrix-Free Lanczos-PCG-VAMP (`cg-vamp`):** Replaces `O(N^3)` eigendecomposition with an `O(K * N^2)` 8-probe x 14-step Lanczos tridiagonal spectral summary (evaluated via a cancellation-free continued fraction for exact Onsager trace `beta2(gamma2)`) + warm-started Jacobi-preconditioned Conjugate Gradient. Scales cleanly to **`128x128` complex MIMO (`N = 256` real dimensions)** with **17x faster channel precompute** than Jacobi at `64x64`.
- **Exact Jacobi Eigen-VAMP (`eigen-vamp`):** Uses a parallel round-robin Cyclic Jacobi eigensolver (16 KB LDS on-chip path for `N <= 64`) for the lowest per-symbol latency on `16x16` and `32x32` arrays across 14-symbol OFDM coherence blocks.
- **Bounded Local-ML Polish:** Greedy 1-coordinate descent + top-16 pairwise 2-flip check (targeting correlated-antenna error pairs) + parallel `2^K` (`K <= 10`, up to 1,024 words) subcube search inside workgroup shared memory.
- **Calibrated Soft LLRs:** Anchored on VAMP's globally interference-aware decoupled precision, with noise-floor-gated subcube Log-Sum-Exp refinement so soft LLRs never become overconfident on noisy or ill-conditioned channels.

![RX 9070 XT GPU GMI and Precompute Scaling](figures/gpu_throughput_gmi.svg)

## Verified Benchmarks (AMD Radeon RX 9070 XT, Vulkan)

### 1. End-to-End Rate-1/2 LDPC Coded Packet Loss (3GPP TR 38.901 CDL Multipath)

Soft LLRs from the GPU feed directly into a Rate-1/2 Normalized Min-Sum LDPC decoder (256 packets / SNR, 4 MIMO symbols per codeword):

| Channel (3GPP CDL Multipath) | SNR | MMSE Raw BER | VAMP+ML Raw BER | MMSE BLER | **VAMP+ML BLER** | MMSE GMI | **VAMP+ML GMI** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `64x32` 16-QAM (12 clusters, `N=512, K=256`) | 14 dB | 10.59% | **5.48%** | 33.20% | **10.94%** | 0.649 | **0.792** |
| `64x32` 16-QAM (12 clusters, `N=512, K=256`) | 15 dB | 9.67% | **4.11%** | 23.05% | **10.16%** | 0.677 | **0.823** |
| `64x32` 16-QAM (12 clusters, `N=512, K=256`) | 17 dB | 7.55% | **1.82%** | 14.84% | **5.47%** | 0.745 | **0.884** |
| `64x32` 256-QAM (16 clusters, `N=1024, K=512`) | 24 dB | 13.61% | **11.70%** | 48.05% | **27.73%** | 0.598 | **0.645** |
| `64x32` 256-QAM (16 clusters, `N=1024, K=512`) | 27 dB | 9.92% | **7.01%** | 22.66% | **9.77%** | 0.697 | **0.763** |

At the standard **10% BLER** wireless operating point, `vamp-mimo-gpu` achieves **~3.0 dB coded SNR gain** over linear MMSE on both 16-QAM (`~15 dB` vs `18 dB`) and 256-QAM (`27 dB` vs `>30 dB`).

### 2. Batched GPU Throughput & Scaling (512 channels x 14 OFDM symbols = 7,168 vectors/dispatch)

| Scenario | Backend | SNR | MMSE BER | **VAMP+ML BER** | MMSE GMI | **VAMP+ML GMI** | Pre (ms) | Det (ms) | Total us/vec |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `16x16` QPSK ideal | `eigen-vamp` | 9 dB | 6.40% | **1.59%** | 0.774 | **0.895** | 7.1 | 11.2 | **2.55 us** |
| `32x32` 16-QAM ideal | `eigen-vamp` | 18 dB | 7.98% | **0.95%** | 0.729 | **0.925** | 35.9 | 20.1 | **7.82 us** |
| `32x32` 16-QAM corr `r=0.6` | `eigen-vamp` | 18 dB | 11.34% | **6.01%** | 0.628 | **0.751** | 39.1 | 35.6 | **10.42 us** |
| `64x32` 64-QAM rect corr `0.6/0.5` | `eigen-vamp` | 20 dB | 5.31% | **3.37%** | 0.815 | **0.853** | 39.2 | 28.2 | **9.40 us** |
| `64x32` 256-QAM ideal | `cg-vamp` | 26 dB | 0.73% | **0.09%** | 0.971 | **0.994** | **8.9** | 70.9 | **11.13 us** |
| `64x32` 256-QAM 3GPP CDL (16cl) | `cg-vamp` | 27 dB | 12.13% | **7.04%** | 0.562 | **0.721** | **6.2** | 172.1 | 24.86 us |
| `64x64` QPSK ideal (`N=128`) | `cg-vamp` | 9 dB | 6.23% | **0.60%** | 0.774 | **0.959** | **10.1** | 51.9 | **34.61 us** |
| `128x128` QPSK ideal (`N=256`) | `cg-vamp` | 9 dB | 6.24% | **0.41%** | 0.774 | **0.976** | **51.1** | 65.9 | **130.48 us** |

**Choosing a backend:**
- Use `eigen-vamp` for `N <= 64` (up to `32x32` complex) with long 14-symbol OFDM coherence blocks.
- Use `cg-vamp` for `N >= 128` (`64x64`, `128x128` complex) or short high-Doppler bursts (`1-4` symbols/channel).

## Quick Start

### Build & Run CLI Benchmarks (Rust 1.85+)

```bash
cargo build --release
cargo test --release

# Show detected GPU adapter & backend
./target/release/vamp-mimo info

# Matrix-free CG-VAMP benchmark (up to 128x128 & 256-QAM & 3GPP CDL)
./target/release/vamp-mimo bench --backend cg-vamp --channels 512 --syms-per-ch 14

# End-to-end 3GPP CDL Rate-1/2 LDPC coded BLER waterfall
./target/release/vamp-mimo coded --backend eigen-vamp --channel-model cdl --modulation qam256 --m-rx 64 --n-tx 32 --clusters 16 --packets 256
```

### Python / NumPy / NVIDIA Sionna Drop-In Usage

`cargo build --release` compiles the native C ABI shared library (`vamp_mimo_gpu.dll` / `libvamp_mimo_gpu.so` / `libvamp_mimo_gpu.dylib`), wrapped by [python/vamp_mimo_gpu.py](python/vamp_mimo_gpu.py) with zero extra Python build tools:

```python
import numpy as np
from python.vamp_mimo_gpu import GpuMimoDetector, SionnaMimoDetector

with GpuMimoDetector() as det:
    print("GPU:", det.device_name)
    # H: (B_ch, M_rx, N_tx) complex64, y: (B_ch, L_sym, M_rx) complex64
    hard_bits, soft_llrs, gpu_ms = det.detect_complex(
        H, y, noise_var_complex=1.0, modulation="256qam", subcube_k=8, backend="cg-vamp"
    )

# Or use the Sionna-compatible adapter directly in a link simulation:
detector = SionnaMimoDetector(modulation="16qam", backend="cg-vamp")
llrs = detector(y, H, no=1.0)
```

Run the live Python -> DLL -> GPU self-test:

```bash
python python/vamp_mimo_gpu.py
```

### C / C++ / GNU Radio / MATLAB Integration

Include [include/vamp_mimo_gpu.h](include/vamp_mimo_gpu.h) and link against `vamp_mimo_gpu`:

```c
#include "vamp_mimo_gpu.h"

VampMimoHandle* h = vamp_mimo_create();
double gpu_ms = 0.0;
int32_t rc = vamp_mimo_detect_batch(
    h, a_mats, y_vecs, m_real, n_real, num_ch, syms_per_ch,
    sigma_w2, VAMP_CONST_256QAM, 8, VAMP_BACKEND_CG_VAMP,
    out_bits, out_llrs, &gpu_ms
);
vamp_mimo_destroy(h);
```

## Architecture & Repository Layout

- `shaders/gram_rhs.wgsl`: batched `G = A^T A`, `b = A^T y`, `||y||^2` (arbitrary rectangular `M_rx x N_tx`).
- `shaders/lanczos_trace.wgsl`: `O(K * N^2)` 8-probe Lanczos spectral summary for matrix-free Onsager trace.
- `shaders/cg_vamp_ml_gpu.wgsl`: matrix-free PCG-VAMP + local-ML + soft LLRs (`N <= 256`) + PCG-MMSE baseline.
- `shaders/sym_eig_lds.wgsl` & `shaders/sym_eig.wgsl`: parallel round-robin Cyclic Jacobi eigensolver.
- `shaders/vamp_ml_gpu.wgsl` & `shaders/mmse_gpu.wgsl`: eigen-form VAMP + local-ML + soft LLRs (`N <= 128`).
- `src/cpu_ref.rs`: exact `f64` CPU reference solver used by `tests/cli.rs` to verify GPU numerical parity.
- `src/ldpc.rs`: Rate-1/2 systematic dual-diagonal LDPC encoder + Normalized Min-Sum BP decoder.
- `src/ffi.rs` & `include/vamp_mimo_gpu.h`: C ABI exports (`unsafe` strictly isolated to `src/ffi.rs`; `#![deny(unsafe_code)]` everywhere else).

## Licensing (Dual License)

`vamp-mimo-gpu` is dual-licensed:

1. **Open-Source License ([GNU AGPL v3.0](LICENSE)):** Free for academic research, personal experiments, and AGPL-compatible open-source software.
2. **Commercial License ([COMMERCIAL.md](COMMERCIAL.md)):** Required for proprietary/closed-source products (Open-RAN / private 5G base stations, satellite & drone SDR modems, defense waveforms, commercial GNSS/RTK stacks, or closed SaaS/cloud deployments).

See [COMMERCIAL.md](COMMERCIAL.md) for commercial licensing, custom CUDA/ROCm/FPGA optimization, and **free 48-hour benchmarks on your own IQ / channel recordings**.
