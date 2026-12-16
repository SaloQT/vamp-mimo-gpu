# vamp-mimo-gpu

**Cross-vendor GPU 5G/6G PHY accelerator in Rust + WGSL (`Vulkan / Metal / DX12`, zero CUDA lock-in) for Python, NVIDIA Sionna, and GNU Radio.**

`vamp-mimo-gpu` runs a **100% GPU-resident 5G NR OFDM PHY receiver** on consumer cross-vendor GPUs with zero host round-trips between stages:

`3GPP TR 38.901 CDL-A/C/D -> GPU DMRS Wiener-LMMSE ChEst -> GPU Soft-Output MIMO (Slot-MMSE / Slot-VAMP / Cholesky-EP / CG-VAMP) -> GPU Wideband Deinterleave -> GPU Normalized Min-Sum LDPC BP (incl. 3GPP TS 38.212 5G NR BG1 & BG2)`

### Head-to-Head Verification: AMD RX 9070 XT (Vulkan) vs. 16-Core / 32-Thread Ryzen 9 9950X

Hardware-verified on an **AMD Radeon RX 9070 XT (Vulkan, zero CUDA)** against **official NVIDIA Sionna 2.2.1 (`PyTorch 2.15.0+cpu`, 16 threads)** and **all-core 32-thread compiled release Rust** on an **AMD Ryzen 9 9950X Zen 5 CPU** (all Python wall times include PyTorch/ctypes + PCIe transfer):

- **Native 3GPP TS 38.212 5G NR BG1 & BG2 Layered Quasi-Cyclic LDPC (packed `vec2<f16>` / `f16` All-LDS core + 4-byte compressed C2V + `f32`/`i8` inputs):**
  - **Multi-Gbps on a $600 AMD GPU over Vulkan (`vamp-mimo ldpc --iters 10 --scale 2`, `0.00%` BLER):** **`6.67 Gbps` info (`7.50 Gbps` coded)** on max-size **BG1 `K=8448, R=8/9` (`Z=384`)**, **`4.24 Gbps` info (`5.65 Gbps` coded)** on **BG1 `K=1920, R=3/4`**, **`2.77 Gbps` info (`5.54 Gbps` coded)** on **BG2 `K=240, R=1/2`**, **`1.77 Gbps` info (`3.54 Gbps` coded)** on **BG1 `K=4096, R=1/2`** right on the `2.0 dB` cliff, and **`1.29 Gbps` info (`2.58 Gbps` coded)** on max-size **BG1 `K=8448, R=1/2` (`Z=384`)** - rivaling 16-core AVX-512 C++ decoders without CUDA!
  - **1-line Sionna drop-in `SionnaGpuLdpcDecoder(enc)`:** **`2,658.3x` faster wall time** than Sionna `boxplus-phi` (**`2,392.7x`** vs Sionna `minsum`) on **BG1 `K=4096, N=8192`** (`2.81 ms` wall vs `7,463.3 ms`, **`0.00%` BLER** vs `2.73%`), **`1,876.7x` faster** on max-size **BG1 `K=8448, N=16896` (`Z=384`)** (`4.01 ms` vs `7,521.1 ms`), and **`1,111x to 1,237x` faster** across **BG2 `K=240..640`** and **BG1 `K=1920 R=3/4`**.
  - Built-in Rust `NrLdpcCode` (`src/nr_ldpc.rs`, official Tables 5.3.2-1/2/3) matches `sionna.phy.fec.ldpc.LDPC5GEncoder` **bit-for-bit (0/12,512 mismatches)** across BG1 & BG2 including exact `2*Z` systematic puncturing and zero-filler shortening.
- **Soft-Output MIMO Detection (14-symbol OFDM slots vs. Sionna 2.2.1 on 16-core 9950X):**
  - **`Slot-VAMP`**: **`7.7x to 27.0x` faster wall time** than Sionna `LinearDetector("lmmse")` (`2.46 - 5.48 ms` vs `30.5 - 120.9 ms`) while beating LMMSE's BER/GMI, and **`62.0x to 139.7x` faster** than Sionna `EPDetector(10)` (`340 - 450 ms`).
  - **`Cholesky-EP` (Gauss-folded 1-barrier Cholesky + 2-level Block-Recursive `L^-1`)**: **`15.2x to 48.2x` faster wall time** than Sionna `EPDetector(10)` (`7.13 - 22.42 ms` vs `340 - 450 ms`, up to **`95.1 Mbps`** standalone - `2.8x` faster than v0.1!).
  - Up to **1.11 Gbps** (`Slot-MMSE`), **434.8 Mbps** (`Slot-VAMP`), and **95.1 Mbps** (`Cholesky-EP`) standalone up to **256-QAM**, plus matrix-free `CG-VAMP` scaling to **`128x128` (`N = 256`)**.
- **Fused End-to-End 3GPP CDL-C MU-MIMO (`32x16 64-QAM`, 8 UEs, 6,144 LDPC pkts @ `< 5%` BLER):**
  - **`4.38 ms` (`539.0 Mbps` coded)** for `GPU LMMSE + Slot-MMSE + LDPC` (`603.9 Mbps` w/ Perfect CSI), **`7.55 ms` (`312.5 Mbps` coded)** for `GPU LMMSE + Slot-VAMP + LDPC`, and **`38.58 ms` (`61.1 Mbps` coded, `1.58%` BLER)** for `GPU LMMSE + Cholesky-EP + LDPC`.
  - **`27.5x` faster than ALL 32 hardware threads** of the Ryzen 9 9950X running native compiled Rust (`7.55 ms` vs `207.7 ms`: ChEst `33.3x`, MIMO `29.6x`, LDPC `15.7x`), and **`365.9x` faster than 1-core Rust**.
- **Platform verification status:** Hardware-verified on **AMD Radeon RX 9070 XT (Vulkan / Windows, `shader_f16=true`, `32 KB` LDS)**. All WGSL shaders stay strictly within portable WebGPU / Apple Metal limits (`<= 32 KB` shared memory, `<= 6` storage bindings, automatic `pack2x16float` fallback if `SHADER_F16` is absent); Apple M3/M4 Metal & NVIDIA Vulkan test reports from `cargo test && cargo run --release -- ldpc` are very welcome!

---

## Head-to-Head Benchmarks (RX 9070 XT Vulkan vs. Sionna 2.2 & 32-Thread Ryzen 9 9950X)

![Cross-Vendor GPU 5G NR PHY Benchmarks vs Sionna 2.2 and 32-Thread Ryzen 9 9950X](figures/phy_e2e_cdl.svg)

### 1. Native Multi-Gbps 3GPP TS 38.212 5G NR Layered QC-LDPC (`vamp-mimo ldpc`)

Measured with `cargo run --release -- ldpc --iters 10 --scale 2` on **AMD Radeon RX 9070 XT (Vulkan, zero CUDA)** across real TS 38.212 encoded codewords (both `f32` LLRs and 8-bit `i8` quantized LLRs matching the `srsRAN`/`AFF3CT` interface; wall Gbps includes PCIe H2D + GPU compute + D2H + bit unpack):

| 3GPP TS 38.212 5G NR Code | `Z_c` | Batch @ `Eb/N0` | `f32` GPU (`Info`) | **`i8` GPU (`Info` / `Coded`)** | **`i8` Wall (`Info`)** | Verified BLER |
|---|---:|---|---:|---:|---:|---:|
| **BG2** `K=240, N=480, R=1/2` | `30` | `16,384` @ 3.0 dB | `1.64 ms` (`2.39 Gbps`) | **`1.42 ms` (`2.77 / 5.54 Gbps`)** | **`1.57 Gbps`** | `0.02%` |
| **BG2** `K=640, N=1280, R=1/2` | `72` | `8,192` @ 2.5 dB | `3.29 ms` (`1.60 Gbps`) | **`2.70 ms` (`1.94 / 3.88 Gbps`)** | **`1.29 Gbps`** | `0.01%` |
| **BG1** `K=1920, N=2560, R=3/4` | `88` | `8,192` @ 3.8 dB | `3.75 ms` (`4.19 Gbps`) | **`3.71 ms` (`4.24 / 5.65 Gbps`)** | **`1.95 Gbps`** | **`0.00%`** |
| **BG1** `K=4096, N=8192, R=1/2` | `192` | `4,096` @ 2.0 dB | `9.64 ms` (`1.74 Gbps`) | **`9.46 ms` (`1.77 / 3.54 Gbps`)** | **`1.25 Gbps`** | **`0.00%`** |
| **BG1** `K=8448, N=16896, R=1/2` | `384` | `2,048` @ 2.0 dB | `13.60 ms` (`1.27 Gbps`) | **`13.43 ms` (`1.29 / 2.58 Gbps`)** | **`1.00 Gbps`** | **`0.00%`** |
| **BG1** `K=8448, N=9504, R=8/9` | `384` | `4,096` @ 5.2 dB | `6.04 ms` (`5.73 Gbps`) | **`5.19 ms` (`6.67 / 7.50 Gbps`)** | **`2.47 Gbps`** | **`0.00%`** |

### 2. Real 3GPP TS 38.212 5G NR BG1 & BG2 LDPC vs. Official NVIDIA Sionna 2.2.1

Measured with `python -m vamp_mimo_gpu.benchmark_sionna_vs_gpu` on identical Sionna-encoded codewords and AWGN LLRs (`PyTorch 2.15.0+cpu`, 16 CPU threads on **AMD Ryzen 9 9950X** vs. 1-line drop-in `SionnaGpuLdpcDecoder(enc)` on **AMD RX 9070 XT Vulkan**, wall time including PyTorch/ctypes + PCIe):

| 3GPP TS 38.212 5G NR Code | `Z_c` | Batch @ `Eb/N0` | Sionna `boxplus-phi` (9950X) | Sionna `minsum` (9950X) | **`SionnaGpuLdpcDecoder` (RX 9070 XT wall)** | Wall Speedup vs. Sionna |
|---|---:|---|---:|---:|---:|---:|
| **BG2** `K=240, N=480, R=1/2` | `30` | `2,048` @ 3.0 dB | 1,458.0 ms (`0.00%`) | 1,292.7 ms (`0.20%`) | **1.18 ms** (`0.00%`, `417 Mbps` info) | **1,236.8x** (`boxplus`) / **1,096.6x** (`minsum`) |
| **BG2** `K=640, N=1280, R=1/2` | `72` | `1,024` @ 2.5 dB | 2,256.0 ms (`0.00%`) | 1,992.7 ms (`0.78%`) | **1.99 ms** (`0.00%`, `330 Mbps` info) | **1,134.4x** (`boxplus`) / **1,002.1x** (`minsum`) |
| **BG1** `K=1920, N=2560, R=3/4` | `88` | `512` @ 3.8 dB | 1,981.8 ms (`0.00%`) | 1,920.1 ms (`0.00%`) | **1.78 ms** (`0.00%`, `551 Mbps` info) | **1,111.1x** (`boxplus`) / **1,076.5x** (`minsum`) |
| **BG1** `K=4096, N=8192, R=1/2` | `192` | `256` @ 2.0 dB | 7,463.3 ms (`0.00%`) | 6,717.4 ms (`2.73%`) | **2.81 ms** (`0.00%`, `374 Mbps` info) | **2,658.3x** (`boxplus`) / **2,392.7x** (`minsum`) |
| **BG1** `K=8448, N=16896, R=1/2` | `384` | `128` @ 2.0 dB | 7,521.1 ms (`0.00%`) | 6,706.4 ms (`2.34%`) | **4.01 ms** (`0.00%`, `270 Mbps` info) | **1,876.7x** (`boxplus`) / **1,673.4x** (`minsum`) |

### 3. Soft-Output MIMO Detection vs. Official NVIDIA Sionna 2.2.1 (16-Core Ryzen 9 9950X)

| MIMO Scenario (14-sym slots) | Sionna `LMMSE` (9950X) | Sionna `EP(10)` (9950X) | **`Slot-VAMP` (GPU / Python wall)** | **`Cholesky-EP` (GPU / Python wall)** | Wall Speedup vs. Sionna |
|---|---:|---:|---:|---:|---:|
| `16x16` 16-QAM (`3,584` vecs @ 18 dB) | 30.53 ms | 343.70 ms | **1.35 ms / 2.46 ms** (`2.40%` BER) | **5.85 ms / 7.13 ms** (`2.01%` BER) | **12.4x** vs LMMSE, **139.7x** (`VAMP`) / **48.2x** (`EP`) vs EP |
| `32x16` 64-QAM (`3,584` vecs @ 22 dB) | 120.86 ms | 449.76 ms | **1.64 ms / 4.47 ms** (`0.01%` BER) | **6.93 ms / 10.08 ms** (`0.09%` BER) | **27.0x** vs LMMSE, **100.6x** (`VAMP`) / **44.6x** (`EP`) vs EP |
| `32x32` 16-QAM (`1,792` vecs @ 18 dB) | 42.34 ms | 340.06 ms | **3.15 ms / 5.48 ms** (`1.27%` BER) | **19.07 ms / 22.42 ms** (`1.47%` BER) | **7.7x** vs LMMSE, **62.0x** (`VAMP`) / **15.2x** (`EP`) vs EP |

### 4. Fused End-to-End 5G PHY on 3GPP TR 38.901 CDL-C MU-MIMO (8 Dual-Pol UEs)

Official **3GPP TR 38.901 Table 7.7.1-3 (CDL-C)** wideband OFDM slots (`64` subcarriers @ `30 kHz`, `DS = 300 ns`, `23` clusters x `20` rays with Table 7.5-3 offsets, dual-polarized `+45/-45 deg` 2D UPA, comb-2 orthogonal DFT DMRS pilots with `+3 dB` boost).

**Operating Point (`32x16 64-QAM`, 8 UEs, 32 slots = `6,144` LDPC packets @ 20.0 dB, `< 5%` BLER):**
- DMRS Channel Estimation NMSE: `LS-Linear = -23.97 dB` vs **`Wiener-LMMSE = -26.64 dB` (`+2.67 dB` gain)**

| End-to-End GPU PHY Pipeline | Coded BLER | GMI | ChEst ms | MIMO ms | LDPC ms | Total ms | Coded Mbps | Info Mbps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Perfect CSI + Slot-MMSE + GPU LDPC | 1.20% | 0.7400 | 0.00 | 2.83 | 1.08 | 3.91 | 603.9 | 301.9 |
| Perfect CSI + Slot-VAMP + GPU LDPC | 1.46% | 0.7802 | 0.00 | 6.77 | 0.97 | 7.74 | 304.7 | 152.4 |
| GPU LS-Linear + Slot-VAMP + GPU LDPC | 7.96% | 0.6963 | 0.22 | 5.59 | 1.68 | 7.49 | 315.0 | 157.5 |
| **GPU LMMSE + Slot-MMSE + GPU LDPC** | **4.92%** | 0.6995 | **0.15** | **2.78** | **1.44** | **4.38** | **539.0** | **269.5** |
| **GPU LMMSE + Slot-VAMP + GPU LDPC** | **3.45%** | **0.7307** | **0.22** | **6.12** | **1.21** | **7.55** | **312.5** | **156.3** |
| **GPU LMMSE + Cholesky-EP + GPU LDPC** | **1.58%** | **0.7401** | 0.16 | 37.25 | 1.17 | 38.58 | 61.1 | 30.6 |

**Native Compiled Rust CPU vs. RX 9070 XT GPU (`32x16 64-QAM` CDL-C, full 32 slots / 6,144 pkts @ 20 dB):**

| Compute Target | ChEst ms | MIMO ms | LDPC ms | Total ms | GPU Speedup (`LMMSE + Slot-VAMP + LDPC`) |
|---|---:|---:|---:|---:|---:|
| **AMD Ryzen 9 9950X (All 32 Threads, release Rust)** | 7.3 | 181.3 | 19.1 | 207.7 | **27.5x** (ChEst **33.3x**, MIMO **29.6x**, LDPC **15.7x**) |
| AMD Ryzen 9 9950X (1 Core, release Rust) | 54.7 | 2,515.5 | 191.8 | 2,762.0 | **365.9x** |
| **AMD Radeon RX 9070 XT (Vulkan / WGSL)** | **0.22** | **6.12** | **1.21** | **7.55** | Baseline (`4.38 ms` with `Slot-MMSE`) |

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

### 5. Four-Way Same-Batch GPU Comparison (`14,336` Vectors/Dispatch)

Measured on an **AMD Radeon RX 9070 XT (Vulkan)** with `1,024` independent channels x `14` OFDM symbols = **`14,336` MIMO vectors/dispatch** (pure GPU compute median of 5 runs after 3 warmups; `Slot-MMSE` scales to **1.11 Gbps** at `2,048` channels).

| Scenario | SNR | Slot-MMSE BER / GMI | Slot-VAMP BER / GMI | VAMP+ML(K=8) BER / GMI | Cholesky-EP BER / GMI | MMSE Mbps | **Slot-VAMP Mbps** | V+ML Mbps | **EP Mbps** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `8x8` 16-QAM ideal | 18 dB | 7.32% / 0.7575 | 3.62% / 0.7998 | 3.15% / 0.8205 | **2.66% / 0.8713** | 615.9 | **205.3** | 24.8 | **65.9** |
| `8x8` 64-QAM corr `r=0.6` | 24 dB | 11.97% / 0.6311 | 9.32% / 0.6553 | 9.33% / 0.6536 | **8.60% / 0.7130** | 797.3 | **248.1** | 28.2 | **95.1** |
| `16x16` QPSK corr `r=0.7` | 9 dB | 11.42% / 0.6188 | 7.75% / 0.6824 | **7.53%** / 0.6832 | 7.97% / **0.7145** | 240.3 | **111.3** | 16.9 | **20.8** |
| `16x16` 16-QAM ideal | 18 dB | 7.82% / 0.7363 | 2.33% / 0.8490 | 2.09% / 0.8554 | **1.96% / 0.8967** | 399.0 | **194.8** | 35.8 | **42.4** |
| `16x16` 16-QAM corr `r=0.7` | 18 dB | 12.61% / 0.5940 | 8.99% / 0.6647 | 9.13% / 0.6642 | **8.81% / 0.6884** | 426.6 | **206.1** | 27.1 | **41.2** |
| `16x16` 64-QAM ideal | 24 dB | 10.16% / 0.6760 | 5.56% / 0.7581 | 5.48% / 0.7629 | **4.59% / 0.7842** | 648.7 | **275.3** | 40.5 | **61.5** |
| `32x16` 256-QAM ideal | 26 dB | 0.76% / 0.9711 | 0.17% / 0.9866 | **0.14% / 0.9905** | 0.20% / 0.9902 | 752.3 | **434.8** | 78.1 | **80.1** |
| `32x16` 256-QAM DualPol (20cl) | 27 dB | 2.46% / 0.9128 | 1.32% / 0.9317 | 1.24% / 0.9361 | **1.17% / 0.9496** | 662.7 | **332.2** | 61.4 | **81.1** |
| `32x32` QPSK corr `r=0.7` | 9 dB | 11.46% / 0.6131 | **7.55%** / 0.6936 | 7.58% / 0.6914 | 8.06% / **0.7106** | 67.9 | **41.7** | 13.9 | **6.7** |
| `32x32` 16-QAM ideal | 18 dB | 8.11% / 0.7246 | 1.26% / 0.9123 | **1.08%** / 0.9146 | 1.52% / **0.9197** | 143.1 | **84.0** | 35.6 | **13.5** |
| `32x32` 16-QAM corr `r=0.6` | 18 dB | 11.31% / 0.6276 | 6.03% / **0.7538** | **6.02%** / 0.7510 | 6.52% / 0.7374 | 134.2 | **81.3** | 23.2 | **13.6** |
| `32x32` 16-QAM DualPol (20cl) | 18 dB | 12.89% / 0.5838 | **8.42% / 0.6921** | 8.86% / 0.6907 | 8.59% / 0.6879 | 127.0 | **76.6** | 20.5 | **13.4** |
| `32x32` 64-QAM ideal | 24 dB | 10.95% / 0.6505 | 5.11% / **0.7897** | 5.14% / 0.7865 | **4.86%** / 0.7486 | 201.9 | **113.9** | 34.4 | **20.2** |
| `64x32` 256-QAM corr `r=0.6` | 27 dB | 3.39% / 0.8794 | 1.86% / 0.9082 | **1.84%** / 0.9076 | 1.97% / **0.9175** | 240.1 | **135.9** | 51.5 | **26.6** |
| `64x32` 256-QAM DualPol (20cl) | 27 dB | 3.98% / 0.8653 | **2.26%** / 0.9052 | 2.29% / 0.9052 | 2.25% / **0.9109** | 238.3 | **140.9** | 53.4 | **26.4** |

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
- `shaders/slot_vamp_fast32.wgsl` & `shaders/slot_vamp_gpu.wgsl`: Channel-pinned 14-symbol bank-conflict-free LDS-GEMM VAMP & MMSE (`stride 33/65`), 2-barrier chunked 7-symbol reductions, 1-pass shifted PAM variance, per-stream oracle precision bound, fast clamped LLR output, uniform `workgroupUniformLoad` early exit, and eigenbasis ML objective guard.
- `shaders/ep_fast32.wgsl` & `shaders/ep_gpu.wgsl`: Wave32 bank-conflict-free LDS Cholesky-EP (`9.6 KB` LDS caching `gamma_w * G`, Gauss-folded 1-barrier-per-step Cholesky with `inverseSqrt` delayed scaling, zero-division 1-barrier Fwd/Bwd sub, 2-level Block-Recursive `L^-1` inside the unused upper triangle & top-right block of `s_l`, 1-pass shifted PAM, uniform early exit) + 64-thread stride-65 variant (`32 < N <= 64`).
- `shaders/ofdm_deinterleave.wgsl`: Zero-copy wideband OFDM subcarrier frequency deinterleaver on GPU.
- `shaders/ldpc_qc_layered_pk2.wgsl`, `shaders/ldpc_qc_layered_f16.wgsl`, & `shaders/ldpc_qc_layered.wgsl`: Native 3GPP TS 38.212 5G NR BG1 & BG2 Layered Quasi-Cyclic LDPC decoders - All-LDS core columns (`26` BG1 / `14` BG2) in packed `vec2<f16>` (2 codewords/WG, `3.3 - 26.6 KB` LDS) & native `f16` (`19.5 KB` LDS up to max-size `Z = 384, K = 8,448`), 4-byte `u32` compressed C2V on all extension rows `r_b >= 4`, zero-copy rate-matched `f32` and 4x-packed `i8` inputs, 8-bit LUT host bit unpack, and persistent `MAP_WRITE` upload staging (plus zero-extension `pack2x16float` fallback if `SHADER_F16` is absent).
- `shaders/ldpc_bp_fast640.wgsl` & `shaders/ldpc_bp_gpu.wgsl`: Arbitrary-sparse-graph Normalized Min-Sum LDPC BP (custom PCMs, Wi-Fi 7, DVB-S2X) with fused syndrome+check-node pass, single-pass `sign_mask: u32`, uniform early exit, and 32-bit bit-packed output.
- `shaders/lanczos_trace.wgsl` & `shaders/cg_vamp_ml_gpu.wgsl`: Matrix-free 14-step Lanczos quadrature trace + Jacobi-PCG VAMP up to `N = 256` (`128x128` complex).

---

## Quick Start

### 1. Build Native Engine & Run All 11 GPU Hardware Verification Tests

```bash
cargo test
cargo build --release
```

`cargo test` runs **11 real GPU hardware tests** verifying native Layered QC-LDPC (`f32` and `i8` across all pipeline tiers up to max-size `BG1 K=8448, Z=384` including odd batch tail lanes), bit-for-bit GPU vs. CPU parity on official 3GPP TS 38.212 5G NR BG1 & BG2 including `2*Z` punctured systematic bit recovery, GPU vs. CPU OFDM DMRS channel estimation (`< 1e-4` error + `> 2 dB` Wiener-LMMSE gain on 3GPP CDL-C), all 3 Jacobi eigensolver paths, Slot-MMSE/Slot-VAMP/Cholesky-EP/CG-VAMP parity, and the fused 3GPP CDL-C MU-MIMO PHY receiver.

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

**1-Line NVIDIA Sionna 5G NR BG1/BG2 GPU LDPC Drop-In (`1,111x - 2,658x` wall speedup on RX 9070 XT vs 16-core 9950X):**
```python
from sionna.phy.fec.ldpc import LDPC5GEncoder
from vamp_mimo_gpu.sionna import SionnaGpuLdpcDecoder, SionnaGpuMimoDetector, SionnaGpuChannelEstimator

enc = LDPC5GEncoder(k=4096, n=8192)  # Official 3GPP TS 38.212 BG1 (Z=192, works up to K=8448 Z=384!)
dec = SionnaGpuLdpcDecoder(enc, max_iters=12, norm_factor=0.75)  # Native Layered QC-LDPC (zero host 2Z expansion!)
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
# Detect Vulkan / Metal / DX12 GPU adapter & shader_f16 capability
cargo run --release -- info

# Native Multi-Gbps 3GPP TS 38.212 5G NR Layered QC-LDPC benchmark (BG2 & BG1 up to K=8448 Z=384, f32 & i8)
cargo run --release -- ldpc --iters 10 --scale 2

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
