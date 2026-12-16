# vamp-mimo-gpu

**Cross-vendor GPU 5G/6G PHY accelerator in Rust + WGSL (`Vulkan / Metal / DX12`, zero CUDA lock-in) for Python, NVIDIA Sionna, and GNU Radio.**

`vamp-mimo-gpu` runs a **100% GPU-resident 5G NR OFDM PHY receiver** on consumer cross-vendor GPUs with zero host round-trips between stages:

`3GPP TR 38.901 CDL-A/C/D -> GPU DMRS Wiener-LMMSE ChEst -> GPU Soft-Output MIMO (Slot-MMSE / Slot-VAMP / Cholesky-EP / CG-VAMP) -> GPU Wideband Deinterleave -> GPU Normalized Min-Sum LDPC BP (incl. 3GPP TS 38.212 5G NR BG1 & BG2)`

### Head-to-Head Verification: AMD RX 9070 XT (Vulkan) vs. 16-Core / 32-Thread Ryzen 9 9950X

Hardware-verified on an **AMD Radeon RX 9070 XT (Vulkan, zero CUDA)** against **official NVIDIA Sionna 2.2.1 (`PyTorch 2.15.0+cpu`, 16 threads)** and **all-core 32-thread compiled release Rust** on an **AMD Ryzen 9 9950X Zen 5 CPU** (all Python wall times include PyTorch/ctypes + PCIe transfer):

- **3GPP TS 38.212 5G NR BG1 & BG2 LDPC (1-line Sionna drop-in `SionnaGpuLdpcDecoder(enc)`):**
  - **`831.2x` faster wall time** than Sionna `boxplus-phi` (**`748.6x`** vs Sionna `minsum`) on **5G NR BG1 `K=4096, N=8192, R=1/2`** (`8.92 ms` wall vs `7,412.6 ms`, **`0.00%` BLER** vs `2.73%` Sionna `minsum`).
  - **`482x to 607x` faster wall time** across **BG2 `K=240..640`** and **BG1 `K=1920, R=3/4`** (`3.1 - 4.6 ms` wall, **`0.00%` BLER**, up to `214.9 Mbps` info wall).
  - Built-in Rust `NrLdpcCode` (`src/nr_ldpc.rs`, official Tables 5.3.2-1/2/3) matches `sionna.phy.fec.ldpc.LDPC5GEncoder` **bit-for-bit (0/12,512 mismatches)** across BG1 & BG2 including exact `2*Z` systematic puncturing and zero-filler shortening.
- **Soft-Output MIMO Detection (14-symbol OFDM slots vs. Sionna 2.2.1 on 16-core 9950X):**
  - **`Slot-VAMP`**: **`8.0x to 22.1x` faster wall time** than Sionna `LinearDetector("lmmse")` (`2.6 - 5.6 ms` vs `34.0 - 108.5 ms`) while beating LMMSE's BER/GMI, and **`64.0x to 119.0x` faster** than Sionna `EPDetector(10)` (`309 - 371 ms`).
  - **`Cholesky-EP` (Wave32 bank-conflict-free LDS)**: **`11.2x to 31.7x` faster wall time** than Sionna `EPDetector(10)` (`9.7 - 32.2 ms` vs `309 - 371 ms`).
  - Up to **1.11 Gbps** (`Slot-MMSE`), **393.5 Mbps** (`Slot-VAMP`), and **61.3 Mbps** (`Cholesky-EP`) standalone up to **256-QAM**, plus matrix-free `CG-VAMP` scaling to **`128x128` (`N = 256`)**.
- **Fused End-to-End 3GPP CDL-C MU-MIMO (`32x16 64-QAM`, 8 UEs, 6,144 LDPC pkts @ `< 5%` BLER):**
  - **`4.39 ms` (`536.9 Mbps` coded)** for `GPU LMMSE + Slot-MMSE + LDPC` (`580.4 Mbps` w/ Perfect CSI) and **`8.41 ms` (`280.6 Mbps` coded)** for `GPU LMMSE + Slot-VAMP + LDPC`.
  - **`24.4x` faster than ALL 32 hardware threads** of the Ryzen 9 9950X running native compiled Rust (`8.41 ms` vs `205.5 ms`: ChEst `49.1x`, MIMO `25.3x`, LDPC `16.1x`), and **`328.2x` faster than 1-core Rust**.
- **Platform verification status:** Hardware-verified on **AMD Radeon RX 9070 XT (Vulkan / Windows)**. All WGSL shaders stay strictly within portable WebGPU / Apple Metal limits (`<= 27 KB` shared memory, `<= 6` storage bindings); Apple M3/M4 Metal & NVIDIA Vulkan test reports from `cargo test && python -m vamp_mimo_gpu.benchmark_sionna_vs_gpu` are very welcome!

---

## Head-to-Head Benchmarks (RX 9070 XT Vulkan vs. Sionna 2.2 & 32-Thread Ryzen 9 9950X)

![Cross-Vendor GPU 5G NR PHY Benchmarks vs Sionna 2.2 and 32-Thread Ryzen 9 9950X](figures/phy_e2e_cdl.svg)

### 1. Real 3GPP TS 38.212 5G NR BG1 & BG2 LDPC vs. Official NVIDIA Sionna 2.2.1

Measured with `python -m vamp_mimo_gpu.benchmark_sionna_vs_gpu` on identical Sionna-encoded codewords and AWGN LLRs (`25` BP iterations, `PyTorch 2.15.0+cpu` across 16 CPU threads on **AMD Ryzen 9 9950X** vs. 1-line drop-in `SionnaGpuLdpcDecoder(enc)` on **AMD RX 9070 XT Vulkan**, wall time including PyTorch/ctypes + PCIe):

| 3GPP TS 38.212 5G NR Code | Graph `(M x N, E)` | Batch @ `Eb/N0` | Sionna `boxplus-phi` (9950X) | Sionna `minsum` (9950X) | **`SionnaGpuLdpcDecoder` (RX 9070 XT wall)** | Wall Speedup vs. Sionna |
|---|---|---|---:|---:|---:|---:|
| **BG2** `K=240, N=480, R=1/2` (`Z=30`) | `300 x 600`, `2,010` | `2,048` @ 3.0 dB | 1,645.0 ms (`0.00%`) | 1,568.5 ms (`0.20%`) | **3.13 ms** (`0.00%`, `157 Mbps` info) | **525.7x** (`boxplus`) / **501.2x** (`minsum`) |
| **BG2** `K=640, N=1280, R=1/2` (`Z=72`) | `792 x 1512`, `5,184` | `1,024` @ 2.5 dB | 2,207.4 ms (`0.00%`) | 2,120.4 ms (`0.78%`) | **3.64 ms** (`0.00%`, `180 Mbps` info) | **606.6x** (`boxplus`) / **582.7x** (`minsum`) |
| **BG1** `K=1920, N=2560, R=3/4` (`Z=88`) | `880 x 2816`, `10,736` | `512` @ 3.8 dB | 2,206.3 ms (`0.00%`) | 2,041.9 ms (`0.00%`) | **4.57 ms** (`0.00%`, `215 Mbps` info) | **482.3x** (`boxplus`) / **446.4x** (`minsum`) |
| **BG1** `K=4096, N=8192, R=1/2` (`Z=192`) | `4608 x 8832`, `40,320` | `256` @ 2.0 dB | 7,412.6 ms (`0.00%`) | 6,676.4 ms (`2.73%`) | **8.92 ms** (`0.00%`, `118 Mbps` info) | **831.2x** (`boxplus`) / **748.6x** (`minsum`) |

### 2. Soft-Output MIMO Detection vs. Official NVIDIA Sionna 2.2.1 (16-Core Ryzen 9 9950X)

| MIMO Scenario (14-sym slots) | Sionna `LMMSE` (9950X) | Sionna `EP(10)` (9950X) | **`Slot-VAMP` (GPU / Python wall)** | **`Cholesky-EP` (GPU / Python wall)** | Wall Speedup vs. Sionna |
|---|---:|---:|---:|---:|---:|
| `16x16` 16-QAM (`3,584` vecs @ 18 dB) | 34.00 ms | 309.12 ms | **1.58 ms / 2.60 ms** (`2.40%` BER) | **8.30 ms / 9.74 ms** (`2.01%` BER) | **13.1x** vs LMMSE, **119.0x** (`VAMP`) / **31.7x** (`EP`) vs EP |
| `32x16` 64-QAM (`3,584` vecs @ 22 dB) | 108.45 ms | 370.96 ms | **1.90 ms / 4.91 ms** (`0.01%` BER) | **9.95 ms / 13.49 ms** (`0.09%` BER) | **22.1x** vs LMMSE, **75.6x** (`VAMP`) / **27.5x** (`EP`) vs EP |
| `32x32` 16-QAM (`1,792` vecs @ 18 dB) | 45.19 ms | 360.98 ms | **3.40 ms / 5.64 ms** (`1.27%` BER) | **28.02 ms / 32.21 ms** (`1.47%` BER) | **8.0x** vs LMMSE, **64.0x** (`VAMP`) / **11.2x** (`EP`) vs EP |

### 3. Fused End-to-End 5G PHY on 3GPP TR 38.901 CDL-C MU-MIMO (8 Dual-Pol UEs)

Official **3GPP TR 38.901 Table 7.7.1-3 (CDL-C)** wideband OFDM slots (`64` subcarriers @ `30 kHz`, `DS = 300 ns`, `23` clusters x `20` rays with Table 7.5-3 offsets, dual-polarized `+45/-45 deg` 2D UPA, comb-2 orthogonal DFT DMRS pilots with `+3 dB` boost).

**Operating Point (`32x16 64-QAM`, 8 UEs, 32 slots = `6,144` LDPC packets @ 20.0 dB, `< 5%` BLER):**
- DMRS Channel Estimation NMSE: `LS-Linear = -23.97 dB` vs **`Wiener-LMMSE = -26.64 dB` (`+2.67 dB` gain)**

| End-to-End GPU PHY Pipeline | Coded BLER | GMI | ChEst ms | MIMO ms | LDPC ms | Total ms | Coded Mbps | Info Mbps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Perfect CSI + Slot-MMSE + GPU LDPC | 1.20% | 0.7400 | 0.00 | 2.98 | 1.09 | 4.07 | 580.4 | 290.2 |
| Perfect CSI + Slot-VAMP + GPU LDPC | 1.50% | 0.7804 | 0.00 | 7.98 | 1.01 | 8.99 | 262.5 | 131.2 |
| GPU LS-Linear + Slot-VAMP + GPU LDPC | 7.96% | 0.6963 | 0.20 | 6.20 | 1.74 | 8.14 | 289.7 | 144.9 |
| **GPU LMMSE + Slot-MMSE + GPU LDPC** | **4.92%** | 0.6995 | **0.19** | **2.75** | **1.46** | **4.39** | **536.9** | **268.4** |
| **GPU LMMSE + Slot-VAMP + GPU LDPC** | **3.48%** | **0.7307** | **0.16** | **7.04** | **1.21** | **8.41** | **280.6** | **140.3** |
| **GPU LMMSE + Cholesky-EP + GPU LDPC** | **1.58%** | **0.7401** | 0.21 | 53.26 | 1.22 | 54.70 | 43.1 | 21.6 |

**Native Compiled Rust CPU vs. RX 9070 XT GPU (`32x16 64-QAM` CDL-C, full 32 slots / 6,144 pkts @ 20 dB):**

| Compute Target | ChEst ms | MIMO ms | LDPC ms | Total ms | GPU Speedup (`LMMSE + Slot-VAMP + LDPC`) |
|---|---:|---:|---:|---:|---:|
| **AMD Ryzen 9 9950X (All 32 Threads, release Rust)** | 7.8 | 178.3 | 19.4 | 205.5 | **24.4x** (ChEst **49.1x**, MIMO **25.3x**, LDPC **16.1x**) |
| AMD Ryzen 9 9950X (1 Core, release Rust) | 53.9 | 2,507.7 | 197.8 | 2,759.5 | **328.2x** |
| **AMD Radeon RX 9070 XT (Vulkan / WGSL)** | **0.16** | **7.04** | **1.21** | **8.41** | Baseline (`4.39 ms` with `Slot-MMSE`) |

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

### 4. Four-Way Same-Batch GPU Comparison (`28,672` Vectors/Dispatch)

Measured on an **AMD Radeon RX 9070 XT (Vulkan)** with up to `2,048` independent channels x `14` OFDM symbols = **`28,672` MIMO vectors/dispatch** (`1,024` channels = `14,336` vectors for `N_tx = 32`). Throughput (`Mbps`) is pure GPU compute (median of 5 runs after 3 warmups; PCIe transfer tracked separately).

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

### 5. 4-Subband OFDM Rate-1/2 LDPC Coded BLER (`1,036` Packets/SNR)

| Coded Scenario | LDPC `(N, K)` | MMSE @ 10% BLER | Slot-VAMP @ 10% BLER | Cholesky-EP @ 10% BLER | BLER at High SNR (MMSE / VAMP / EP) |
|---|---|---:|---:|---:|---:|
| `16x16` 16-QAM Kronecker `r=0.7` | `(256, 128)` | > 20.5 dB | 19.6 dB (**11.3x > EP**) | **18.4 dB** | @ 20 dB: `17.76% / 8.20% / 3.09%` |
| `32x32` 16-QAM Kronecker `r=0.6` | `(512, 256)` | 19.3 dB | 17.2 dB (**+2.1 dB, 8.6x > EP**) | **16.9 dB (+2.4 dB)** | @ 20 dB: `5.60% / 1.25% / 0.39%` |
| `32x32` 16-QAM DualPol (20cl) | `(512, 256)` | > 20.5 dB | 18.7 dB (**8.5x > EP**) | **18.2 dB** | @ 20 dB: `20.66% / 4.05% / 2.12%` |
| `32x32` 64-QAM loaded (`N=64`) | `(768, 384)` | 24.7 dB | 22.0 dB (**+2.7 dB, 8.5x > EP**) | **21.2 dB (+3.5 dB)** | @ 26 dB: `3.67% / 1.06% / 0.58%` |

### 6. Matrix-Free Large-Array Scaling (`cg-vamp`, `N = 128..256`)

| Scenario (`cg-vamp`, 14 syms/ch) | SNR | MMSE BER / GMI | CG-VAMP BER / GMI | Precompute ms | Detect ms |
|---|---:|---:|---:|---:|---:|
| `64x64` QPSK ideal (`N=128`, 256 ch) | 9 dB | 6.27% / 0.7723 | **0.58% / 0.9594** | 9.52 | 99.73 |
| `64x64` QPSK corr `r=0.7` (`N=128`, 256 ch) | 9 dB | 11.54% / 0.6096 | **7.47% / 0.6824** | 10.50 | 233.81 |
| `128x64` 16-QAM rect `r=0.6/0.5` (`N=128`, 256 ch) | 14 dB | 5.77% / 0.7936 | **2.15% / 0.8726** | 15.60 | 175.02 |
| `128x128` QPSK ideal (`N=256`, 64 ch) | 9 dB | 6.26% / 0.7739 | **0.45% / 0.9744** | 36.96 | 68.58 |

---

## Honest Engineering Takeaways & Known Scope

1. **Cholesky-EP vs. Slot-VAMP on 3GPP CDL-C MU-MIMO:**
   - **Cholesky-EP** maintains exact per-stream diagonal variances `diag(Q^-1)`, winning coded BLER on non-i.i.d. MU-MIMO (`18.1%` vs `38.7%` MMSE @ 18 dB, matching Perfect-CSI MMSE even from noisy pilots).
   - **Slot-VAMP** pins a single All-LDS eigendecomposition across all 14 symbols of an OFDM slot and runs **7x-12.5x faster than EP** (`194 Mbps` vs `22 Mbps` end-to-end @ 20 dB), beating MMSE by `12-14` percentage points in the waterfall. Capping per-stream LLR precision at `gamma_w * G_{jj}` + a `0.01 * d_min^2` variance floor keeps faded MU-MIMO streams calibrated.
2. **DMRS Wiener-LMMSE vs. Linear-LS Channel Estimation:**
   - Exploiting the exponential PDP correlation in `shaders/ofdm_chest_gpu.wgsl` gives **`+2.67 dB` NMSE gain** in `0.21 ms` (**34.1x** faster than 32-thread Ryzen 9 9950X Rust CPU), cutting end-to-end BLER nearly in half.
3. **Local-ML (`VAMP+ML`, `K=8`) ablation:**
   - Helps uncoded BER/GMI on small `8x8` arrays, **but adds near-zero coded BLER gain over plain Slot-VAMP on `16x16` and `32x32` LDPC links** while cutting throughput `2.3x-8x`.
4. **Current scope & roadmap:**
   - **3GPP 5G NR LDPC:** `src/nr_ldpc.rs` and `SionnaGpuLdpcDecoder` implement full official 3GPP TS 38.212 BG1 & BG2 lifting (`Z_c = 2..384`), `2*Z_c` systematic puncturing, zero-filler shortening, and pruned GPU decoding (verified bit-for-bit against Sionna `LDPC5GEncoder`). The fused `vamp-mimo phy` CLI currently uses a synthetic rate-1/2 dual-diagonal code for fixed `N=256/384` slot sweeps; wiring `NrLdpcCode` with GPU punctured-prefix deinterleaving into `vamp-mimo phy` and adding full HARQ RV0-RV3 circular-buffer rate matching are next.
   - **Hardware tested:** Verified on **AMD Radeon RX 9070 XT (Vulkan / Windows)**. Written to portable WebGPU/WGSL limits (`<= 27 KB` shared memory, `<= 6` storage bindings, zero dynamic-indexed function-local arrays to avoid an AMD RDNA 4 SPIR-V driver bug); Apple Silicon Metal & NVIDIA Vulkan hardware reports welcome.
   - **Channel mobility & outer loop:** Built-in 3GPP TR 38.901 generator covers CDL-A/C/D (SU/MU-MIMO) per static coherence slot; time-varying Doppler within a slot and iterative turbo-MIMO-LDPC feedback are planned.

---

## GPU Kernel Architecture (`shaders/`)

- `shaders/ofdm_chest_gpu.wgsl`: Orthogonal DFT DMRS Least-Squares (`ofdm_chest_ls`) + complex frequency-domain Wiener/LMMSE or Linear interpolation (`ofdm_chest_interp`), writing complex `H_est` and real-equivalent `A_est` directly to VRAM.
- `shaders/gram_rhs.wgsl`: Symmetric upper-triangle `G = A^T A` (`compute_gram`) and 7-symbol register-tiled `B = A^T Y` (`compute_rhs_slot`).
- `shaders/sym_eig_fast32.wgsl` & `shaders/sym_eig_lds.wgsl`: Bank-conflict-free stride-33 All-LDS cyclic Jacobi eigensolver (`N <= 32`) and packed-symmetric `2x2`-block Jacobi (`32 < N <= 64`, `25.4 KB` LDS) with uniform `workgroupUniformLoad` early sweep exit.
- `shaders/slot_vamp_fast32.wgsl` & `shaders/slot_vamp_gpu.wgsl`: Channel-pinned 14-symbol bank-conflict-free LDS-GEMM VAMP & MMSE (`stride 33/65`), 1-pass shifted PAM variance, per-stream oracle precision bound, uniform `workgroupUniformLoad` early exit, and eigenbasis ML objective guard.
- `shaders/ep_fast32.wgsl` & `shaders/ep_gpu.wgsl`: Wave32 bank-conflict-free LDS Cholesky-EP (`9.6 KB` LDS caching `gamma_w * G`, zero VRAM reads during iterations, 1-pass shifted PAM, uniform early exit) + 64-thread stride-65 fallback (`32 < N <= 64`).
- `shaders/ofdm_deinterleave.wgsl`: Zero-copy wideband OFDM subcarrier frequency deinterleaver on GPU.
- `shaders/ldpc_bp_fast640.wgsl` & `shaders/ldpc_bp_gpu.wgsl`: Normalized Min-Sum LDPC BP with fused syndrome+check-node pass, single-pass `sign_mask: u32`, uniform early exit, 32-bit bit-packed output, persistent cached GPU graph/staging buffers, compact `15.4 KB` fast640 path (`N <= 640, E <= 2560`), All-LDS path (`N <= 1024`), and 256-thread global path (full 5G NR BG1 `4,608 x 8,832, E = 40,320`).
- `shaders/lanczos_trace.wgsl` & `shaders/cg_vamp_ml_gpu.wgsl`: Matrix-free 14-step Lanczos quadrature trace + Jacobi-PCG VAMP up to `N = 256` (`128x128` complex).

---

## Quick Start

### 1. Build Native Engine & Run All 10 GPU Hardware Verification Tests

```bash
cargo test
cargo build --release
```

`cargo test` runs **10 real GPU hardware tests** verifying bit-for-bit GPU vs. CPU parity on official 3GPP TS 38.212 5G NR BG1 (`K=1920 R=3/4` & `K=4096 R=1/2`) and BG2 (`K=240` All-LDS & `K=640` Global) including `2*Z` punctured systematic bit recovery, GPU vs. CPU OFDM DMRS channel estimation (`< 1e-4` error + `> 2 dB` Wiener-LMMSE gain on 3GPP CDL-C), all 3 Jacobi eigensolver paths, Slot-MMSE/Slot-VAMP/Cholesky-EP/CG-VAMP parity, and the fused 3GPP CDL-C MU-MIMO PHY receiver.

### 2. Install Python Package (`pip install`) & Run Benchmarks

```bash
pip install --no-build-isolation -e .

# Full Python / Sionna / GNU Radio GPU smoke test
python -m vamp_mimo_gpu

# Head-to-head benchmark vs. official NVIDIA Sionna 2.x (requires `sionna-no-rt` or `sionna`)
python -m vamp_mimo_gpu.benchmark_sionna_vs_gpu

# Pure NumPy CPU vs. GPU end-to-end 5G PHY benchmark (zero Sionna dependency)
vamp-mimo-bench

# Standalone GNU Radio sync_block streaming verification
python -m vamp_mimo_gpu.gnuradio_block
```

### 3. 1-Line Drop-In NVIDIA Sionna & GNU Radio Usage

**1-Line NVIDIA Sionna 5G NR BG1/BG2 GPU LDPC Drop-In (`315x - 464x` wall speedup on RX 9070 XT vs 16-core 9950X):**
```python
from sionna.phy.fec.ldpc import LDPC5GEncoder
from vamp_mimo_gpu.sionna import SionnaGpuLdpcDecoder, SionnaGpuMimoDetector, SionnaGpuChannelEstimator

enc = LDPC5GEncoder(k=4096, n=8192)  # Official 3GPP TS 38.212 BG1 (Z=192)
dec = SionnaGpuLdpcDecoder(enc, max_iters=25, norm_factor=0.75)  # Automatic PCM pruning + 2Z puncturing!
u_hat = dec(llrs_torch_or_numpy)  # Returns decoded [..., k] info bits on AMD Vulkan / Apple Metal / DX12
```

**GNU Radio `gr.sync_block` Streaming Offload (with GRC `.block.yml` Generator):**
```python
from vamp_mimo_gpu.gnuradio_block import GpuMimoPhySyncBlock, generate_grc_block_yaml

mimo_block = GpuMimoPhySyncBlock(
    m_rx=16, n_tx=16, syms_per_ch=14, modulation="16qam", noise_var=0.02, backend="slot-vamp"
)
```

### 4. CLI Benchmarks (`vamp-mimo`)

```bash
# Detect Vulkan / Metal / DX12 GPU adapter
cargo run --release -- info

# Fused 3GPP TR 38.901 CDL-C MU-MIMO E2E PHY benchmark (with 1-core & all-core Rust CPU baseline)
cargo run --release -- phy --profile cdl-c --modulation qam64 --m-rx 32 --n-tx 16 --ues 8 --slots 32 --snr-db 20.0

# Fused 3GPP CDL-C MU-MIMO coded BLER waterfall sweep (Perf CSI vs LMMSE vs LS)
cargo run --release -- phy --profile cdl-c --modulation qam64 --m-rx 32 --n-tx 16 --ues 8 --slots 24 --sweep --snr-min 14.0 --snr-max 24.0 --snr-step 2.0

# 4-way MIMO comparison (Slot-MMSE vs Slot-VAMP vs VAMP+ML vs Cholesky-EP)
cargo run --release -- compare --channels 1024 --syms-per-ch 14
```

---

## References & Attribution

- 3GPP TS 38.212 v17, *"NR; Multiplexing and channel coding,"* Section 5.3.2 & Tables 5.3.2-1, 5.3.2-2 (BG1), 5.3.2-3 (BG2).
- 3GPP TR 38.901 v17, *"Study on channel model for frequencies from 0.5 to 100 GHz,"* Tables 7.5-3, 7.7.1-1 (CDL-A), 7.7.1-3 (CDL-C), 7.7.1-4 (CDL-D).
- J. Cespedes, P. M. Olmos, M. Sanchez-Fernandez, and F. Perez-Cruz, *"Expectation Propagation Detection for High-Order High-Dimensional MIMO Systems,"* IEEE Trans. Communications, 2014.
- J. Ma and L. Ping, *"Orthogonal AMP,"* IEEE Access, 2017.
- S. Rangan, P. Schniter, and A. K. Fletcher, *"Vector Approximate Message Passing,"* IEEE Trans. Information Theory, 2019.
- Inspired to build a reproducible cross-vendor GPU Massive MIMO and 5G PHY engine after reading D. Papailiopoulos et al., [`anadim/information-theory`](https://github.com/anadim/information-theory) (Dec 2026).

---

## License & Commercial Support

Dual-licensed under **GNU AGPL-3.0** (`LICENSE`) for open-source and academic use, with **Pro Lab/Team licenses ($49/mo or $499/yr)** and **custom Vulkan/Metal/ROCm/CUDA GPU PHY offload engineering ($5k-$15k/block, $20k-$60k/pipeline)** available for proprietary products (see [`COMMERCIAL.md`](COMMERCIAL.md)).
