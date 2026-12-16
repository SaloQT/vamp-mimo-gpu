# vamp-mimo-gpu

**Cross-vendor GPU 5G/6G PHY accelerator in Rust + WGSL (`Vulkan / Metal / DX12`, zero CUDA lock-in) for Python, NumPy, NVIDIA Sionna, and GNU Radio.**

`vamp-mimo-gpu` runs an entire **100% GPU-resident 5G NR OFDM PHY receiver** on AMD, Apple Silicon, Intel, and NVIDIA GPUs with zero host round-trips between stages:

`3GPP TR 38.901 CDL-A/C/D -> GPU DMRS Wiener-LMMSE ChEst -> GPU Soft-Output MIMO (Slot-MMSE / Slot-VAMP / Cholesky-EP / CG-VAMP) -> GPU Wideband Deinterleave -> GPU Normalized Min-Sum LDPC BP`

On an **AMD Radeon RX 9070 XT (Vulkan, zero CUDA)**, the fused receiver delivers:
- **177.5x end-to-end Python/NumPy wall-time speedup** (`9.95 ms` incl. ctypes + PCIe vs `1,765.8 ms` NumPy CPU; `274.9x` pure GPU compute) while cutting coded BLER in half (`4.98%` vs `10.16%`) via `pip install -e .`.
- **168.9x to 234.7x faster than single-core release Rust CPU** on 6,144-packet 3GPP TR 38.901 CDL-C MU-MIMO slots (`13.1 ms` vs `3,062 ms` for `16x16 16-QAM`; `13.6 ms` vs `2,299 ms` for `32x16 64-QAM`).
- **256 Mbps coded (`LMMSE + Slot-MMSE + LDPC`)** and **173 Mbps coded (`LMMSE + Slot-VAMP + LDPC`)** end-to-end on 32x16 64-QAM CDL-C MU-MIMO (`+2.66 dB` DMRS Wiener-LMMSE NMSE gain over LS-Linear in `0.18 ms`).
- **Up to 1.11 Gbps** (`Slot-MMSE`) and **73 to 347 Mbps** (`Slot-VAMP`, **7x to 12.5x faster than Cholesky-EP**) on standalone 14-symbol MIMO detection up to **256-QAM**, plus matrix-free `CG-VAMP` scaling to **`128x128` (`N = 256`)**.
- **Drop-in `pip install` bindings**: `GpuPhyEngine`, NVIDIA Sionna wrappers (`SionnaGpuChannelEstimator`, `SionnaGpuMimoDetector`, `SionnaGpuLdpcDecoder`, `SionnaGpuPhyReceiver`), a real **GNU Radio `gr.sync_block` (`GpuMimoPhySyncBlock`) + GRC `.block.yml`**, and a C ABI (`include/vamp_mimo_gpu.h`).

---

## End-to-End GPU 5G NR PHY Benchmarks (AMD RX 9070 XT, Vulkan)

![Fused Cross-Vendor GPU 5G NR PHY Receiver on 3GPP TR 38.901 CDL-C](figures/phy_e2e_cdl.svg)

### 1. Fused End-to-End 5G PHY on 3GPP TR 38.901 CDL-C MU-MIMO (8 Dual-Pol UEs)

Official **3GPP TR 38.901 Table 7.7.1-3 (CDL-C)** wideband OFDM slots (`64` subcarriers @ `30 kHz`, `DS = 300 ns`, `23` clusters x `20` rays with Table 7.5-3 offsets, dual-polarized `+45/-45 deg` 2D UPA, comb-2 orthogonal DFT DMRS pilots with `+3 dB` boost).

**Single-SNR Timing & Speedup (`32x16 64-QAM`, 8 UEs, 32 slots = `6,144` LDPC packets, `N=384, K=192`, @ 18.0 dB):**
- DMRS Channel Estimation NMSE: `LS-Linear = -22.06 dB` vs **`Wiener-LMMSE = -24.72 dB` (`+2.66 dB` gain)**

| End-to-End GPU PHY Pipeline | Coded BLER | GMI | ChEst ms | MIMO ms | LDPC ms | Total ms | Coded Mbps | Info Mbps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Perfect CSI + Slot-MMSE + GPU LDPC | 16.75% | 0.6526 | 0.00 | 3.91 | 3.54 | 7.45 | 316.7 | 158.4 |
| Perfect CSI + Slot-VAMP + GPU LDPC | 10.51% | 0.6816 | 0.00 | 9.52 | 3.08 | 12.60 | 187.3 | 93.7 |
| GPU LS-Linear + Slot-VAMP + GPU LDPC | 42.55% | 0.6041 | 0.20 | 8.65 | 5.64 | 14.49 | 162.8 | 81.4 |
| **GPU LMMSE + Slot-MMSE + GPU LDPC** | 37.60% | 0.6115 | **0.20** | **3.91** | **5.11** | **9.21** | **256.0** | **128.0** |
| **GPU LMMSE + Slot-VAMP + GPU LDPC** | **25.44%** | **0.6375** | **0.18** | **9.19** | **4.24** | **13.61** | **173.3** | **86.6** |
| **GPU LMMSE + Cholesky-EP + GPU LDPC** | **16.88%** | **0.6532** | 0.22 | 105.51 | 3.81 | 109.54 | 21.5 | 10.8 |

**CPU vs. RX 9070 XT GPU End-to-End Speedup Summary:**

| Benchmark Workload | CPU Baseline | GPU Compute | Python Wall (incl. PCIe) | GPU Speedup |
|---|---:|---:|---:|---:|
| Rust CPU -> GPU E2E (`16x16 16-QAM`, CDL-C, 6,144 pkts) | 3,061.7 ms | **13.05 ms** | - | **234.7x** (ChEst 200x, MIMO 288x, LDPC 101x) |
| Rust CPU -> GPU E2E (`32x16 64-QAM`, CDL-C, 6,144 pkts) | 2,299.1 ms | **13.61 ms** | - | **168.9x** (ChEst 342x, MIMO 197x, LDPC 101x) |
| Python/NumPy -> `pip` GPU E2E (`16x16 16-QAM`, 3,072 pkts) | 1,765.8 ms | **6.43 ms** | **9.95 ms** | **177.5x wall** (**274.9x** GPU compute; BLER 4.98% vs 10.16%) |

**High-Sample Coded BLER Waterfall (`32x16 64-QAM`, 3GPP CDL-C MU-MIMO, 8 UEs, `4,608` LDPC pkts/SNR):**

| SNR | LMMSE NMSE | Perf-MMSE | Perf-VAMP | LMMSE-MMSE | **LMMSE-VAMP** | **LMMSE-EP** | LS-VAMP |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 14 dB | -21.25 dB | 96.48% | 90.34% | 99.41% | 97.14% | **96.01%** | 99.13% |
| 16 dB | -23.08 dB | 69.55% | 52.08% | 87.26% | 76.32% | **67.47%** | 88.06% |
| 18 dB | -24.74 dB | 18.29% | 11.09% | 38.74% | **26.24%** | **18.10%** | 43.64% |
| 20 dB | -26.65 dB | 1.97% | 1.54% | 5.08% | **3.34%** | **1.69%** | 8.36% |
| 22 dB | -28.70 dB | 0.22% | 0.41% | 0.61% | 0.76% | **0.20%** | 1.67% |
| 24 dB | -30.84 dB | 0.04% | 0.17% | 0.09% | 0.20% | **0.04%** | 0.43% |

---

## Standalone MIMO Detector Benchmarks (RX 9070 XT, 14-Symbol OFDM Slots)

![End-to-End Rate-1/2 LDPC Coded BLER Waterfalls](figures/bler_waterfall.svg)

![AMD Radeon RX 9070 XT Throughput and Accuracy-Speed Pareto Frontier](figures/gpu_benchmarks.svg)

### 2. Four-Way Same-Batch GPU Comparison (`28,672` Vectors/Dispatch)

Measured on an **AMD Radeon RX 9070 XT (Vulkan)** with up to `2,048` independent channels x `14` OFDM symbols = **`28,672` MIMO vectors/dispatch** (`1,024` channels = `14,336` vectors for `N_tx = 32`). Throughput (`Mbps`) is pure GPU compute (median of 5 runs after 3 warmups; PCIe host-device transfer tracked separately).

| Scenario | SNR | Slot-MMSE BER / GMI | Slot-VAMP BER / GMI | VAMP+ML(K=8) BER / GMI | Cholesky-EP BER / GMI | MMSE Mbps | **Slot-VAMP Mbps** | V+ML Mbps | EP Mbps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `8x8` 16-QAM ideal | 18 dB | 7.32% / 0.7573 | 3.64% / 0.7988 | 3.10% / 0.8211 | **2.67% / 0.8718** | 978.6 | **213.3** | 25.7 | 23.6 |
| `8x8` 64-QAM corr `r=0.6` | 24 dB | 12.21% / 0.6250 | 9.49% / 0.6500 | 9.62% / 0.6455 | **8.83% / 0.7061** | 1114.2 | **231.7** | 29.4 | 33.6 |
| `16x16` QPSK corr `r=0.7` | 9 dB | 11.32% / 0.6208 | 7.69% / 0.6837 | **7.45%** / 0.6842 | 7.93% / **0.7163** | 211.2 | **101.5** | 17.2 | 7.8 |
| `16x16` 16-QAM ideal | 18 dB | 7.82% / 0.7366 | 2.39% / 0.8494 | 2.12% / 0.8604 | **2.01% / 0.8936** | 399.3 | **197.6** | 38.1 | 15.8 |
| `16x16` 16-QAM corr `r=0.7` | 18 dB | 12.54% / 0.5951 | 8.87% / 0.6672 | 9.00% / 0.6675 | **8.73% / 0.6904** | 369.4 | **179.1** | 28.3 | 15.8 |
| `16x16` 64-QAM ideal | 24 dB | 10.33% / 0.6725 | 5.61% / 0.7567 | 5.62% / 0.7601 | **4.70% / 0.7807** | 564.3 | **256.4** | 42.5 | 23.4 |
| `32x16` 256-QAM ideal | 26 dB | 0.76% / 0.9709 | 0.17% / 0.9864 | **0.14% / 0.9904** | 0.20% / 0.9901 | 700.9 | **347.1** | 82.3 | 30.5 |
| `32x16` 256-QAM DualPol (20cl) | 27 dB | 2.44% / 0.9130 | 1.31% / 0.9327 | 1.22% / 0.9369 | **1.16% / 0.9497** | 638.4 | **295.9** | 61.9 | 29.3 |
| `32x32` QPSK corr `r=0.7` | 9 dB | 11.51% / 0.6126 | **7.59%** / 0.6939 | **7.59%** / 0.6934 | 8.11% / **0.7100** | 67.8 | **38.2** | 13.7 | 4.3 |
| `32x32` 16-QAM ideal | 18 dB | 8.09% / 0.7255 | 1.24% / 0.9140 | **1.04% / 0.9196** | 1.54% / 0.9195 | 143.5 | **80.3** | 35.8 | 8.5 |
| `32x32` 16-QAM corr `r=0.6` | 18 dB | 11.37% / 0.6262 | 6.04% / **0.7541** | **6.03%** / 0.7529 | 6.52% / 0.7397 | 125.4 | **73.2** | 22.9 | 8.5 |
| `32x32` 16-QAM DualPol (20cl) | 18 dB | 12.94% / 0.5824 | **8.46% / 0.6898** | 8.92% / 0.6884 | 8.70% / 0.6838 | 128.1 | **72.6** | 20.5 | 8.5 |
| `32x32` 64-QAM ideal | 24 dB | 11.07% / 0.6463 | 5.18% / **0.7865** | 5.17% / 0.7839 | **4.95%** / 0.7427 | 206.1 | **108.1** | 34.7 | 12.7 |
| `64x32` 256-QAM corr `r=0.6/0.5` | 27 dB | 3.40% / 0.8793 | 1.85% / 0.9077 | **1.83%** / 0.9078 | 1.96% / **0.9184** | 241.5 | **129.6** | 51.9 | 16.8 |
| `64x32` 256-QAM DualPol (20cl) | 27 dB | 3.95% / 0.8667 | **2.16%** / 0.9073 | 2.20% / 0.9082 | 2.17% / **0.9141** | 240.2 | **125.0** | 54.6 | 16.6 |

### 3. 4-Subband OFDM Rate-1/2 LDPC Coded BLER (`1,036` Packets/SNR)

| Coded Scenario | LDPC `(N, K)` | MMSE @ 10% BLER | Slot-VAMP @ 10% BLER | Cholesky-EP @ 10% BLER | BLER at High SNR (MMSE / VAMP / EP) |
|---|---|---:|---:|---:|---:|
| `16x16` 16-QAM Kronecker `r=0.7` | `(256, 128)` | > 20.5 dB | 19.6 dB (**11.3x > EP**) | **18.4 dB** | @ 20 dB: `17.76% / 8.20% / 3.09%` |
| `32x32` 16-QAM Kronecker `r=0.6` | `(512, 256)` | 19.3 dB | 17.2 dB (**+2.1 dB, 8.6x > EP**) | **16.9 dB (+2.4 dB)** | @ 20 dB: `5.60% / 1.25% / 0.39%` |
| `32x32` 16-QAM DualPol (20cl) | `(512, 256)` | > 20.5 dB | 18.7 dB (**8.5x > EP**) | **18.2 dB** | @ 20 dB: `20.66% / 4.05% / 2.12%` |
| `32x32` 64-QAM loaded (`N=64`) | `(768, 384)` | 24.7 dB | 22.0 dB (**+2.7 dB, 8.5x > EP**) | **21.2 dB (+3.5 dB)** | @ 26 dB: `3.67% / 1.06% / 0.58%` |

### 4. Matrix-Free Large-Array Scaling (`cg-vamp`, `N = 128..256`)

| Scenario (`cg-vamp`, 14 syms/ch) | SNR | MMSE BER / GMI | CG-VAMP BER / GMI | Precompute ms | Detect ms |
|---|---:|---:|---:|---:|---:|
| `64x64` QPSK ideal (`N=128`, 256 ch) | 9 dB | 6.27% / 0.7723 | **0.58% / 0.9594** | 9.52 | 99.73 |
| `64x64` QPSK corr `r=0.7` (`N=128`, 256 ch) | 9 dB | 11.54% / 0.6096 | **7.47% / 0.6824** | 10.50 | 233.81 |
| `128x64` 16-QAM rect `r=0.6/0.5` (`N=128`, 256 ch) | 14 dB | 5.77% / 0.7936 | **2.15% / 0.8726** | 15.60 | 175.02 |
| `128x128` QPSK ideal (`N=256`, 64 ch) | 9 dB | 6.26% / 0.7739 | **0.45% / 0.9744** | 36.96 | 68.58 |

---

## Honest Engineering Takeaways & Trade-Offs

1. **Cholesky-EP vs. Slot-VAMP on 3GPP CDL-C MU-MIMO:**
   - **Cholesky-EP** maintains exact per-stream diagonal variances `diag(Q^-1)`, which shines on heterogeneous MU-MIMO channels where individual UEs experience deep fades (`18.1%` vs `38.7%` MMSE BLER @ 18 dB on `32x16 64-QAM` CDL-C, matching Perfect-CSI MMSE even from noisy DMRS pilots!).
   - **Slot-VAMP** uses a single All-LDS eigendecomposition per subcarrier and runs **7x to 12.5x faster than EP** (`173 Mbps` vs `21.5 Mbps` end-to-end on CDL-C), beating MMSE by `12-14` percentage points (`+0.5 to +2.7 dB` coded gain). Capping per-stream LLR precision at the matched-filter oracle `gamma_w * G_{jj}` + a `0.01 * d_min^2` variance floor prevents overconfident LLRs on deep-faded MU-MIMO streams.
2. **DMRS Wiener-LMMSE vs. Linear-LS Channel Estimation:**
   - Exploiting the exponential power delay profile correlation in `shaders/ofdm_chest_gpu.wgsl` delivers **`+2.66 dB` NMSE gain** in `0.18 ms` (**342x** faster than Rust CPU), cutting end-to-end `32x16 64-QAM` BLER from `42.6%` to `25.4%` (Slot-VAMP) / `16.9%` (EP).
3. **Local-ML (`VAMP+ML`, `K=8`) ablation:**
   - Adds modest uncoded BER/GMI gains on small `8x8` arrays, **but provides essentially zero coded BLER gain over plain Slot-VAMP on `16x16` and `32x32` LDPC links** while cutting throughput by `2.3x to 8x`.
4. **Current scope & roadmap:**
   - Built-in 3GPP TR 38.901 generator supports **CDL-A, CDL-C, and CDL-D** (SU-MIMO and MU-MIMO) with exact Table 7.7.1 & Table 7.5-3 parameters; Doppler/time-varying mobility within a slot and outer-loop turbo-LDPC feedback are planned next.
   - `cg-vamp` (`N <= 256`) currently runs 1 symbol per workgroup (use `slot-vamp` or `ep` for `N <= 64`).
   - All WGSL PAM denoisers and LDPC kernels avoid dynamic-indexed function-local arrays to prevent an AMD RDNA 4 Vulkan SPIR-V driver miscompilation.

---

## GPU Kernel Architecture (`shaders/`)

- `shaders/ofdm_chest_gpu.wgsl`: Orthogonal DFT DMRS Least-Squares (`ofdm_chest_ls`) + complex frequency-domain Wiener/LMMSE or Linear interpolation (`ofdm_chest_interp`) writing both complex `H_est` and real-equivalent `A_est` directly to VRAM.
- `shaders/gram_rhs.wgsl`: Symmetric upper-triangle `G = A^T A` (`compute_gram`) and 7-symbol register-tiled `B = A^T Y` (`compute_rhs_slot`).
- `shaders/sym_eig_fast32.wgsl` & `shaders/sym_eig_lds.wgsl`: All-LDS cyclic Jacobi eigensolvers for even `N <= 32` and packed-symmetric `2x2`-block Jacobi for even `32 < N <= 64` (`25.4 KB` LDS, zero VRAM traffic during sweeps).
- `shaders/slot_vamp_fast32.wgsl` & `shaders/slot_vamp_gpu.wgsl`: Channel-pinned 14-symbol LDS-GEMM VAMP & MMSE (`9.6 KB` / `27 KB` LDS), 1-pass shifted PAM variance, per-stream oracle precision bound, uniform all-done early exit, and eigenbasis ML objective guard.
- `shaders/ep_gpu.wgsl`: In-place LDS Cholesky (`Q = L L^T`) and lower-triangular inversion (`L -> L^-1`) with scale-invariant variance floor `0.035 * d_min^2`.
- `shaders/ofdm_deinterleave.wgsl`: Zero-copy wideband OFDM subcarrier frequency deinterleaver on GPU.
- `shaders/ldpc_bp_gpu.wgsl`: Normalized Min-Sum LDPC BP decoder with an All-LDS zero-VRAM-traffic fast path (`N <= 1024, E <= 4608`, `26 KB` LDS, parallel atomic syndrome early exit) and an arbitrary-length global scratch path (`N > 1024`, e.g. full 5G NR BG1/BG2).
- `shaders/lanczos_trace.wgsl` & `shaders/cg_vamp_ml_gpu.wgsl`: Matrix-free 14-step Lanczos quadrature trace + Jacobi-PCG VAMP up to `N = 256` (`128x128` complex).

---

## Quick Start

### 1. Build Native Engine & Run All 9 Hardware Verification Tests

```bash
cargo test
cargo build --release
```

`cargo test` runs **9 real GPU hardware tests** verifying bit-for-bit GPU vs. CPU parity on LDPC BP (both All-LDS `N=512` and Global `N=1200` paths), GPU vs. CPU OFDM DMRS channel estimation (`< 1e-4` error + `> 2 dB` Wiener-LMMSE NMSE gain on 3GPP CDL-C), all 3 Jacobi eigensolver paths, Slot-MMSE/Slot-VAMP/Cholesky-EP/CG-VAMP parity, and the fused end-to-end 3GPP CDL-C MU-MIMO PHY receiver.

### 2. Install Python Package (`pip install`) & Run CPU vs. GPU Benchmark

```bash
pip install --no-build-isolation -e .

# Full Python / Sionna / GNU Radio GPU smoke test
python -m vamp_mimo_gpu

# Apples-to-apples Python/NumPy CPU vs. GPU end-to-end 5G PHY benchmark
vamp-mimo-bench

# Standalone GNU Radio sync_block streaming verification
python -m vamp_mimo_gpu.gnuradio_block
```

### 3. Drop-In Python / NVIDIA Sionna / GNU Radio Usage

**Fused 1-Call End-to-End GPU 5G OFDM PHY Receiver (Zero CPU Round-Trips):**
```python
from vamp_mimo_gpu import GpuPhyEngine, LdpcGraph, generate_dft_pilots, build_wiener_freq_matrix

with GpuPhyEngine() as phy:
    # Works directly with any binary parity-check matrix (including Sionna LDPC5GEncoder._pcm)
    graph = LdpcGraph.from_parity_check_matrix(pcm)
    bits, converged, h_est, llrs, timings_ms = phy.receive_ofdm_slot_e2e(
        y_pilots, pilot_mat, w_freq, y_data_c, graph,
        sc_per_cw=4, inv_pilot_energy=inv_pe, noise_var_complex=no,
        modulation="64qam", detector="slot-vamp",
    )
```

**Drop-In NVIDIA Sionna Wrappers (AMD Vulkan / Apple Metal, Zero CUDA):**
```python
from vamp_mimo_gpu.sionna import (
    SionnaGpuChannelEstimator,
    SionnaGpuMimoDetector,
    SionnaGpuLdpcDecoder,
    SionnaGpuPhyReceiver,
)

ch_est = SionnaGpuChannelEstimator(n_sc=64, pilot_indices=range(0, 64, 2))
det    = SionnaGpuMimoDetector(modulation="64qam", backend="slot-vamp")
dec    = SionnaGpuLdpcDecoder(sionna_ldpc5g_encoder, sionna_sign_convention=True)
```

**GNU Radio `gr.sync_block` Streaming Offload (with GRC `.block.yml` Generator):**
```python
from vamp_mimo_gpu.gnuradio_block import GpuMimoPhySyncBlock, generate_grc_block_yaml

# Drop directly into any GNU Radio 3.10+ flowgraph
mimo_block = GpuMimoPhySyncBlock(
    m_rx=16, n_tx=16, syms_per_ch=14, modulation="16qam", noise_var=0.02, backend="slot-vamp"
)
```

### 4. CLI Benchmarks (`vamp-mimo`)

```bash
# Detect Vulkan / Metal / DX12 GPU adapter
cargo run --release -- info

# Fused 3GPP TR 38.901 CDL-C MU-MIMO E2E PHY benchmark + CPU speedup report
cargo run --release -- phy --profile cdl-c --modulation qam64 --m-rx 32 --n-tx 16 --ues 8 --slots 32 --snr-db 18.0

# Fused 3GPP CDL-C MU-MIMO coded BLER waterfall sweep (Perf CSI vs LMMSE vs LS)
cargo run --release -- phy --profile cdl-c --modulation qam64 --m-rx 32 --n-tx 16 --ues 8 --slots 24 --sweep --snr-min 14.0 --snr-max 24.0 --snr-step 2.0

# 4-way MIMO comparison (Slot-MMSE vs Slot-VAMP vs VAMP+ML vs Cholesky-EP)
cargo run --release -- compare --channels 1024 --syms-per-ch 14

# Standalone 4-subband OFDM Rate-1/2 LDPC coded BLER waterfall
cargo run --release -- coded --channel-model toeplitz --modulation qam16 --m-rx 32 --n-tx 32 --corr 0.6 --packets 1024
```

---

## References & Attribution

- 3GPP TR 38.901 v17.0.0, *"Study on channel model for frequencies from 0.5 to 100 GHz,"* Tables 7.5-3, 7.7.1-1 (CDL-A), 7.7.1-3 (CDL-C), 7.7.1-4 (CDL-D).
- J. Cespedes, P. M. Olmos, M. Sanchez-Fernandez, and F. Perez-Cruz, *"Expectation Propagation Detection for High-Order High-Dimensional MIMO Systems,"* IEEE Trans. Communications, 2014.
- J. Ma and L. Ping, *"Orthogonal AMP,"* IEEE Access, 2017.
- S. Rangan, P. Schniter, and A. K. Fletcher, *"Vector Approximate Message Passing,"* IEEE Trans. Information Theory, 2019.
- Inspired to build a reproducible cross-vendor GPU Massive MIMO and 5G PHY engine after reading D. Papailiopoulos et al., [`anadim/information-theory`](https://github.com/anadim/information-theory) (Dec 2026).

---

## License & Commercial Support

Dual-licensed under **GNU AGPL-3.0** (`LICENSE`) for open-source and academic use, with **Pro Lab/Team licenses ($49/mo or $499/yr)** and **custom Vulkan/Metal/ROCm/CUDA GPU PHY offload engineering** available for proprietary products (see [`COMMERCIAL.md`](COMMERCIAL.md)).
