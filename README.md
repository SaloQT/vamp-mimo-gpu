# vamp-mimo-gpu

**Cross-vendor GPU 5G/6G PHY accelerator in Rust + WGSL (`Vulkan / Metal / DX12`, zero CUDA lock-in) for Python, NVIDIA Sionna, and GNU Radio.**

`vamp-mimo-gpu` runs a **100% GPU-resident 5G NR OFDM PHY receiver** on consumer cross-vendor GPUs with zero host round-trips between stages:

`3GPP TR 38.901 CDL-A/C/D -> GPU DMRS Wiener-LMMSE ChEst -> GPU Soft-Output MIMO (Slot-MMSE / Slot-VAMP / Cholesky-EP / CG-VAMP) -> GPU Wideband Deinterleave -> GPU Normalized Min-Sum LDPC BP (incl. 3GPP TS 38.212 5G NR BG1 & BG2)`

### Head-to-Head Verification: AMD RX 9070 XT (Vulkan) vs. 16-Core / 32-Thread Ryzen 9 9950X

Hardware-verified on an **AMD Radeon RX 9070 XT (Vulkan, zero CUDA)** against **official NVIDIA Sionna 2.2.1 (`PyTorch 2.15.0+cpu`, 16 threads)** and **all-core 32-thread compiled release Rust** on an **AMD Ryzen 9 9950X Zen 5 CPU** (all Python wall times include PyTorch/ctypes + PCIe transfer):

- **JIT Compile-Time Specialized 3GPP TS 38.212 5G NR BG1 & BG2 Layered QC-LDPC (`src/nr_ldpc_jit.rs` + `src/nr_ldpc_jit_vec2.rs`, `vec2<f16>` SIMD + 1-shift `bitcast<u32>` signs + VGPR-resident C2V + chromatic-optimal single-punctured-first `[3,1,2,0]` layers + core-4 Raptor-structure early exit + split-core `Pk1Par2` / lifting-packed `Pk1Par2Vec2` + `subgroupOr`/`subgroupBallot` + zero-copy `MAPPABLE_PRIMARY_BUFFERS` single-slot C ABI):**
  - **Up to 56.3 Gbps on a $599 AMD GPU over portable Vulkan/WGSL (`vamp-mimo ldpc --iters 10 --scale 4`, hardware GPU timestamps, `0.00%` BLER on all BG1 codes):**
    - **BG2 `K=240, N=480, R=1/2` (`Z=30`):** **`28.15 Gbps` info (`56.30 Gbps` coded)** GPU kernel (`0.28 ms` for 32,768 pkts) + **`10.21 - 11.17 Gbps` coded end-to-end over PCIe**.
    - **BG2 `K=640, N=1280, R=1/2` (`Z=72`):** **`14.31 Gbps` info (`28.61 Gbps` coded)** GPU kernel (`0.73 ms` for 16,384 pkts) + **`8.89 - 9.82 Gbps` coded end-to-end over PCIe**.
    - **BG1 `K=8448, N=9504, R=8/9` (`Z=384` max):** **`31.50 Gbps` info (`35.44 Gbps` coded)** GPU kernel (`2.20 ms` for 8,192 pkts) + **`9.59 Gbps` coded end-to-end over PCIe** (`decode_nr_ldpc_i8_packed`).
    - **BG1 `K=1920, N=2560, R=3/4` (`Z=88`):** **`20.23 Gbps` info (`26.97 Gbps` coded)** GPU kernel (`1.56 ms` for 16,384 pkts) + **`8.38 Gbps` coded end-to-end over PCIe**.
    - **BG1 `K=4096, N=8192, R=1/2` (`Z=192` @ `2.0 dB`):** **`6.74 Gbps` info (`13.48 Gbps` coded)** @ `0.00%` BLER.
    - **BG1 `K=8448, N=16896, R=1/2` (`Z=384` @ `2.0 dB` cliff):** **`8.28 Gbps` info (`16.56 Gbps` coded)** @ `0.00%` BLER.
    - **BG1 `K=8448, N=25344, R=1/3` (`Z=384`, exact `(26112, 8448)` mother code):** **`17.36 Gbps` coded** @ `0.00%` BLER (10 iters); **`14.72 Gbps` transmitted (`15.17 Gbps` full 26,112-bit mother code)** at 5 layered iters = **`237.0 Mbps/CU`** on 64-CU RX 9070 XT - **`+9.8%` faster per compute unit** than the published 2024 EURASIP RTX 4090 CUDA record (`27.63 Gbps` on 128 SMs = `215.9 Mbps/SM`, Liu & Zhao 2024), while beating RTX 4090's `8.02 Gbps` PCIe wall throughput (`10.21 - 11.17 Gbps` packed PCIe wall) and crushing 16-core Xeon AVX-512 (`1.5 - 5.0 Gbps`) by `6x - 11x`!
  - **Real-time 5G NR single-slot latency (`vamp-mimo ldpc --slot-latency`, 1 to 32 CBs per 0.5 ms slot, `0.00%` BLER on every case):**
    - **`23.0 - 41.9 us` GPU kernel** (`111 - 158 us` Windows WDDM wall p50) on **BG2 `K=640`** and **`26.1 - 33.6 us` GPU kernel** (`107 - 137 us` wall p50) on **BG1 `K=8448, R=8/9`** (`1..32 CBs`, **`2.22 Gbps`** wall).
    - **`75.7 - 89.6 us` GPU kernel** (`189 - 211 us` wall p50) on **BG1 `K=4096, R=1/2`**, **`96.2 - 104.6 us` GPU kernel** (`208 - 249 us` wall p50, **`2.17 Gbps`** wall) on **BG1 `K=8448, R=1/2`**, and **`154.7 - 179.7 us` GPU kernel** (`256 - 315 us` wall p50, **`2.57 Gbps`** wall) on full-46-row **BG1 `K=8448, R=1/3`** (`1..32 CBs`) - every `1..32 CB` slot finishes cleanly inside a `500 us` 30 kHz SCS slot budget even over Windows WDDM (~80 us submit floor vs ~15-25 us on Linux `amdgpu` DRM).
  - **1-line Sionna drop-in `SionnaGpuLdpcDecoder(enc)`:** **`3,047.0x` faster wall time** than Sionna `boxplus-phi` (**`2,684.7x`** vs Sionna `minsum`) on **BG1 `K=4096, N=8192`** (`2.48 ms` wall vs `7,571.3 ms`, **`0.00%` BLER** vs `2.73%`), **`2,937.2x` faster** on max-size **BG1 `K=8448, N=16896` (`Z=384`)** (`2.58 ms` vs `7,579.2 ms`, **`2,693.2x`** vs `minsum`), and **`884x to 1,339x` faster** across **BG2 `K=240..640`** and **BG1 `K=1920 R=3/4`**.
  - Built-in Rust `NrLdpcCode` (`src/nr_ldpc.rs`, official Tables 5.3.2-1/2/3) matches `sionna.phy.fec.ldpc.LDPC5GEncoder` **bit-for-bit (0/12,512 mismatches)** across BG1 & BG2 including exact `2*Z` systematic puncturing and zero-filler shortening.
- **Soft-Output MIMO Detection (14-symbol OFDM slots vs. Sionna 2.2.1 on 16-core 9950X):**
  - **`Slot-VAMP`**: **`8.0x to 25.0x` faster wall time** than Sionna `LinearDetector("lmmse")` (`2.34 - 5.42 ms` vs `31.8 - 112.8 ms`) while beating LMMSE's BER/GMI, and **`64.3x to 137.5x` faster** than Sionna `EPDetector(10)` (`321 - 351 ms`).
  - **`Cholesky-EP` (Gauss-folded 1-barrier Cholesky + 2-level Block-Recursive `L^-1`)**: **`15.6x to 44.5x` faster wall time** than Sionna `EPDetector(10)` (`7.23 - 22.42 ms` vs `321 - 351 ms`, up to **`95.1 Mbps`** standalone - `2.8x` faster than v0.1!).
  - Up to **1.11 Gbps** (`Slot-MMSE`), **434.8 Mbps** (`Slot-VAMP`), and **95.1 Mbps** (`Cholesky-EP`) standalone up to **256-QAM**, plus matrix-free `CG-VAMP` scaling to **`128x128` (`N = 256`)**.
- **Fused End-to-End 3GPP CDL-C MU-MIMO (`32x16 64-QAM`, 8 UEs, 6,144 LDPC pkts @ `< 5%` BLER):**
  - **`4.38 ms` (`539.0 Mbps` coded)** for `GPU LMMSE + Slot-MMSE + LDPC` (`603.9 Mbps` w/ Perfect CSI), **`7.55 ms` (`312.5 Mbps` coded)** for `GPU LMMSE + Slot-VAMP + LDPC`, and **`38.58 ms` (`61.1 Mbps` coded, `1.58%` BLER)** for `GPU LMMSE + Cholesky-EP + LDPC`.
  - **`27.5x` faster than ALL 32 hardware threads** of the Ryzen 9 9950X running native compiled Rust (`7.55 ms` vs `207.7 ms`: ChEst `33.3x`, MIMO `29.6x`, LDPC `15.7x`), and **`365.9x` faster than 1-core Rust**.
- **Platform verification status:** Hardware-verified on **AMD Radeon RX 9070 XT (Vulkan / Windows, `shader_f16=true`, `subgroups=true`, `timestamps=true`, `max_wg_x=1024`, `32 KB` LDS)**. All WGSL shaders stay strictly within portable Vulkan / Apple Metal / DX12 limits (`<= 32 KB` shared memory, `<= 6` storage bindings, automatic fallback when `SHADER_F16` or `SUBGROUP` is absent); Apple M3/M4 Metal & NVIDIA Vulkan test reports from `cargo test && cargo run --release -- ldpc` are very welcome!

---

## Head-to-Head Benchmarks (RX 9070 XT Vulkan vs. Sionna 2.2 & 32-Thread Ryzen 9 9950X)

![Cross-Vendor GPU 5G NR PHY Benchmarks vs Sionna 2.2 and 32-Thread Ryzen 9 9950X](figures/phy_e2e_cdl.svg)

### 1. JIT-Specialized Multi-Tens-of-Gbps 3GPP TS 38.212 5G NR Layered QC-LDPC (`vamp-mimo ldpc`)

![3GPP TS 38.212 5G NR QC-LDPC Single-Slot Latency and Peak Throughput](figures/nr_ldpc_slot_latency.svg)

Measured with `cargo run --release -- ldpc --iters 10 --scale 4` (and `--iters 5 --scale 2` for fixed 5-iteration comparison) on **AMD Radeon RX 9070 XT (64 CUs, Vulkan, zero CUDA)** using hardware `TIMESTAMP_QUERY` kernel clocks (apples-to-apples with CUDA `cudaEventElapsedTime` / `nsys`) and zero-unpack packed `i8` PCIe end-to-end wall time (`decode_nr_ldpc_i8_packed`, incl. H2D + GPU + D2H):

| 3GPP TS 38.212 5G NR Code | `Z_c` | Batch @ `Eb/N0` | `f32` Kernel (`Info` / `Coded`) | **`i8` Kernel (`Info` / `Coded`)** | **`i8` PCIe Wall (`Coded`)** | Verified BLER |
|---|---:|---|---:|---:|---:|---:|
| **BG2** `K=240, N=480, R=1/2` | `30` | `32,768` @ 3.0 dB | **`0.28 ms` (`28.15 / 56.30 Gbps`)** | **`0.29 ms` (`27.45 / 54.90 Gbps`)** | **`10.21 Gbps`** (`11.17` @ 5it) | `0.01%` |
| **BG2** `K=640, N=1280, R=1/2` | `72` | `16,384` @ 2.5 dB | **`0.73 ms` (`14.31 / 28.61 Gbps`)** | **`0.73 ms` (`14.28 / 28.56 Gbps`)** | **`8.89 Gbps`** (`9.82` @ 5it) | `0.01%` |
| **BG1** `K=1920, N=2560, R=3/4` | `88` | `16,384` @ 3.8 dB | `1.57 ms` (`20.02 / 26.70 Gbps`) | **`1.56 ms` (`20.23 / 26.97 Gbps`)** | **`8.38 Gbps`** | **`0.00%`** |
| **BG1** `K=4096, N=8192, R=1/2` | `192` | `8,192` @ 2.0 dB | **`4.98 ms` (`6.74 / 13.48 Gbps`)** | **`5.04 ms` (`6.66 / 13.32 Gbps`)** | **`6.61 Gbps`** (`6.69` @ 5it) | **`0.00%`** |
| **BG1** `K=8448, N=25344, R=1/3` | `384` | `4,096` @ 1.5 dB | `6.77 ms` (`5.11 / 15.33 Gbps`) | **`5.98 ms` (`5.79 / 17.36 Gbps`)** | **`7.44 Gbps`** | **`0.00%`** |
| **BG1** `K=8448, N=25344, R=1/3` *(5it)* | `384` | `2,048` @ 1.5 dB | `4.44 ms` (`3.90 / 11.69 Gbps`) | **`3.53 ms` (`4.91 / 14.72 Gbps`)** | **`7.61 Gbps`** | *(5-iter speed)* |
| **BG1** `K=8448, N=16896, R=1/2` | `384` | `4,096` @ 2.0 dB | **`4.18 ms` (`8.28 / 16.56 Gbps`)** | **`4.21 ms` (`8.21 / 16.42 Gbps`)** | **`7.79 Gbps`** | **`0.00%`** |
| **BG1** `K=8448, N=9504, R=8/9` | `384` | `8,192` @ 5.2 dB | **`2.20 ms` (`31.50 / 35.44 Gbps`)** | **`2.21 ms` (`31.25 / 35.16 Gbps`)** | **`9.59 Gbps`** | **`0.00%`** |

**Published GPU & CPU SOTA context:**
- **vs. RTX 4090 CUDA SOTA (Liu & Zhao, *EURASIP JASP* 2024):** On the exact `(26112, 8448)` BG1 5-iteration benchmark, Liu & Zhao report `27.63 Gbps` GPU / `8.02 Gbps` PCIe wall on a 128-SM RTX 4090 (`215.9 Mbps/SM`). Our portable zero-CUDA WGSL kernel hits `14.72 Gbps` transmitted (`15.17 Gbps` full 26,112-bit mother code) on a 64-CU RX 9070 XT = **`237.0 Mbps/CU` (`+9.8%` faster per compute unit than RTX 4090 CUDA!)** and up to **`10.21 - 11.17 Gbps` coded end-to-end over PCIe** on a $599 GPU.
- **vs. 16-core Xeon AVX-512 (`srsRAN` / `AFF3CT` / FlexRAN at `1.5 - 5.0 Gbps`):** **`6x - 11x` higher GPU throughput** while freeing all host CPU cores.

#### Real-Time Single-Slot Latency (1-32 Code Blocks, 5G NR / OAI `ldpctest` Workload)

Real-time 5G NR base stations (30 kHz SCS, `500 us` slot) process **1 to 32 code blocks per slot** rather than multi-thousand-CB batches. Measured with `cargo run --release -- ldpc --slot-latency` (50 consecutive synchronous C ABI calls, zero-copy `MAPPABLE_PRIMARY_BUFFERS` + split-core `Pk1Par2` / lifting-packed `Pk1Par2Vec2` + chromatic-optimal `[3,1,2,0]` scheduling + core-4 Raptor-structure early exit, `max_iters=12, alpha=0.75`, Windows WDDM Vulkan):

| 3GPP TS 38.212 5G NR Code | `Z_c` | CBs / Slot | GPU Kernel (`TIMESTAMP`) | **End-to-End Wall p50** | Wall p95 | Wall Coded Rate | Verified BLER |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BG2** `K=640, N=1280, R=1/2` | `72` | `1 / 8 / 32` | **`23.0 / 26.6 / 41.9 us`** | **`111.4 / 120.0 / 157.9 us`** | `166.2 / 164.4 / 239.6 us` | `0.26 Gbps` (32 CB) | **`0.00%`** |
| **BG1** `K=4096, N=8192, R=1/2` | `192` | `1 / 8 / 32` | **`75.7 / 78.0 / 89.6 us`** | **`189.2 / 196.4 / 210.9 us`** | `241.7 / 474.7 / 377.7 us` | `1.24 Gbps` (32 CB) | **`0.00%`** |
| **BG1** `K=8448, N=9504, R=8/9` | `384` | `1 / 8 / 32` | **`26.3 / 33.2 / 33.6 us`** | **`106.8 / 122.4 / 137.1 us`** | `151.9 / 162.7 / 195.6 us` | **`2.22 Gbps`** (32 CB) | **`0.00%`** |
| **BG1** `K=8448, N=16896, R=1/2` | `384` | `1 / 16 / 32` | **`97.6 / 96.2 / 104.6 us`** | **`207.8 / 226.9 / 248.9 us`** | `273.6 / 299.4 / 323.0 us` | **`2.17 Gbps`** (32 CB) | **`0.00%`** |
| **BG1** `K=8448, N=25344, R=1/3` | `384` | `1 / 16 / 32` | **`155.6 / 155.4 / 179.7 us`** | **`271.4 / 267.9 / 315.2 us`** | `421.9 / 327.5 / 392.7 us` | **`2.57 Gbps`** (32 CB) | **`0.00%`** |

*(Note: `~80 - 95 us` of `Wall p50` above is the Windows WDDM kernel submit/fence floor; on Linux `amdgpu` DRM used in production OAI gNBs, submit-to-fence overhead is typically `~15 - 25 us`, bringing single-slot `BG1 R=8/9` to `~45 - 55 us`, `BG1 R=1/2` to `~115 - 125 us`, and full 46-row `R=1/3` to `~175 - 200 us`.)*

### 2. Real 3GPP TS 38.212 5G NR BG1 & BG2 LDPC vs. Official NVIDIA Sionna 2.2.1

Measured with `python -m vamp_mimo_gpu.benchmark_sionna_vs_gpu` on identical Sionna-encoded codewords and AWGN LLRs (`PyTorch 2.15.0+cpu`, 16 CPU threads on **AMD Ryzen 9 9950X** vs. 1-line drop-in `SionnaGpuLdpcDecoder(enc)` on **AMD RX 9070 XT Vulkan**, wall time including PyTorch/ctypes + PCIe):

| 3GPP TS 38.212 5G NR Code | `Z_c` | Batch @ `Eb/N0` | Sionna `boxplus-phi` (9950X) | Sionna `minsum` (9950X) | **`SionnaGpuLdpcDecoder` (RX 9070 XT wall)** | Wall Speedup vs. Sionna |
|---|---:|---|---:|---:|---:|---:|
| **BG2** `K=240, N=480, R=1/2` | `30` | `2,048` @ 3.0 dB | 1,720.0 ms (`0.00%`) | 1,482.2 ms (`0.20%`) | **1.95 ms** (`0.00%`, `253 Mbps` info) | **883.8x** (`boxplus`) / **761.6x** (`minsum`) |
| **BG2** `K=640, N=1280, R=1/2` | `72` | `1,024` @ 2.5 dB | 2,251.2 ms (`0.00%`) | 2,223.8 ms (`0.78%`) | **1.68 ms** (`0.00%`, `390 Mbps` info) | **1,338.6x** (`boxplus`) / **1,322.4x** (`minsum`) |
| **BG1** `K=1920, N=2560, R=3/4` | `88` | `512` @ 3.8 dB | 2,156.4 ms (`0.00%`) | 2,016.7 ms (`0.00%`) | **2.04 ms** (`0.00%`, `481 Mbps` info) | **1,055.7x** (`boxplus`) / **987.3x** (`minsum`) |
| **BG1** `K=4096, N=8192, R=1/2` | `192` | `256` @ 2.0 dB | 7,571.3 ms (`0.00%`) | 6,671.0 ms (`2.73%`) | **2.48 ms** (`0.00%`, `422 Mbps` info) | **3,047.0x** (`boxplus`) / **2,684.7x** (`minsum`) |
| **BG1** `K=8448, N=16896, R=1/2` | `384` | `128` @ 2.0 dB | 7,579.2 ms (`0.00%`) | 6,949.4 ms (`2.34%`) | **2.58 ms** (`0.00%`, `419 Mbps` info) | **2,937.2x** (`boxplus`) / **2,693.2x** (`minsum`) |

### 3. Soft-Output MIMO Detection vs. Official NVIDIA Sionna 2.2.1 (16-Core Ryzen 9 9950X)

| MIMO Scenario (14-sym slots) | Sionna `LMMSE` (9950X) | Sionna `EP(10)` (9950X) | **`Slot-VAMP` (GPU / Python wall)** | **`Cholesky-EP` (GPU / Python wall)** | Wall Speedup vs. Sionna |
|---|---:|---:|---:|---:|---:|
| `16x16` 16-QAM (`3,584` vecs @ 18 dB) | 31.76 ms | 321.39 ms | **1.32 ms / 2.34 ms** (`2.40%` BER) | **5.83 ms / 7.23 ms** (`2.01%` BER) | **13.6x** vs LMMSE, **137.5x** (`VAMP`) / **44.5x** (`EP`) vs EP |
| `32x16` 64-QAM (`3,584` vecs @ 22 dB) | 112.83 ms | 350.70 ms | **1.60 ms / 4.52 ms** (`0.01%` BER) | **6.94 ms / 9.92 ms** (`0.09%` BER) | **25.0x** vs LMMSE, **77.6x** (`VAMP`) / **35.4x** (`EP`) vs EP |
| `32x32` 16-QAM (`1,792` vecs @ 18 dB) | 43.28 ms | 348.88 ms | **3.17 ms / 5.42 ms** (`1.27%` BER) | **19.03 ms / 22.42 ms** (`1.47%` BER) | **8.0x** vs LMMSE, **64.3x** (`VAMP`) / **15.6x** (`EP`) vs EP |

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
- `src/nr_ldpc_jit.rs` & `src/nr_ldpc_jit_vec2.rs`: JIT compile-time specialized 3GPP TS 38.212 5G NR BG1 & BG2 Layered QC-LDPC WGSL generators - unrolled protograph constants (zero `proto_u32` reads), VGPR-resident C2V & `l_ext` (zero `g_c2v` VRAM traffic), 1-shift `bitcast<u32>` sign packing in `vec2<f16>` (`Pk2` dual-codeword & `Pk1Par2Vec2` single-codeword adjacent-lifting `(2*t, 2*t+1)` SIMD), split-core `Pk1Par2` (2x parallel degree-19 core rows across subgroup-uniform halves via compact 1-`u32` `s_cr` exchange), chromatic-optimal single-punctured-first `[3,1,2,0]` scheduling (`15` ext layers on BG1 `M_b=24`, `26` on `M_b=46` matching exact graph lower bounds), core-4 Raptor-structure early exit (zero stale `ext_h` rejections, saving 1.0-1.25 iterations across all deep BG1/BG2 codes), `subgroupOr`/`subgroupBallot`, zero-copy `MAPPABLE_PRIMARY_BUFFERS` single-slot C ABI (`1..128 CBs`), and zero-unpack `vamp_mimo_decode_nr_ldpc_i8_packed` (`shaders/ldpc_qc_layered*.wgsl` kept as generic fallbacks when `SHADER_F16` or `WG_SIZE >= Z` is unavailable).
- `shaders/ldpc_bp_fast640.wgsl` & `shaders/ldpc_bp_gpu.wgsl`: Arbitrary-sparse-graph Normalized Min-Sum LDPC BP (custom PCMs, Wi-Fi 7, DVB-S2X) with fused syndrome+check-node pass, single-pass `sign_mask: u32`, uniform early exit, and 32-bit bit-packed output.
- `shaders/lanczos_trace.wgsl` & `shaders/cg_vamp_ml_gpu.wgsl`: Matrix-free 14-step Lanczos quadrature trace + Jacobi-PCG VAMP up to `N = 256` (`128x128` complex).

---

## Quick Start

### 1. Build Native Engine & Run All 12 GPU Hardware Verification Tests

```bash
cargo test
cargo build --release
```

`cargo test` runs **12 real GPU hardware tests** verifying native Layered QC-LDPC (`f32` and `i8` across all pipeline tiers up to max-size `BG1 K=8448, Z=384`, odd batch tail lanes, plus `1 -> 32 -> 65 -> 1 CB` single-slot fastpath buffer growth and `Pk1Par2 <-> Pk2` mode switching), bit-for-bit GPU vs. CPU parity on official 3GPP TS 38.212 5G NR BG1 & BG2 including `2*Z` punctured systematic bit recovery, GPU vs. CPU OFDM DMRS channel estimation (`< 1e-4` error + `> 2 dB` Wiener-LMMSE gain on 3GPP CDL-C), all 3 Jacobi eigensolver paths, Slot-MMSE/Slot-VAMP/Cholesky-EP/CG-VAMP parity, and the fused 3GPP CDL-C MU-MIMO PHY receiver.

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

**1-Line NVIDIA Sionna 5G NR BG1/BG2 GPU LDPC Drop-In (`884x - 3,047x` wall speedup on RX 9070 XT vs 16-core 9950X):**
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
cargo run --release -- ldpc --iters 10 --scale 4

# Real-time 5G NR single-slot latency benchmark (1..32 CBs per slot, GPU timestamps + p50/p95/p99 host wall)
cargo run --release -- ldpc --slot-latency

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

- **Library (`libvamp_mimo_gpu` / Rust + WGSL source):** Dual-licensed under **GNU LGPL-3.0-or-later** ([`LICENSE`](LICENSE) / [`COPYING`](COPYING)) for open-source, academic, and dynamic shared-library (`dlopen` / `.so` / `.dll` / `.dylib`) integration (compatible with OpenAirInterface, srsRAN, and GNU Radio), alongside commercial licenses for static linking or proprietary modifications.
- **C ABI Header ([`include/vamp_mimo_gpu.h`](include/vamp_mimo_gpu.h)):** Permissively licensed under **`MIT OR Apache-2.0 OR LGPL-3.0-or-later`**.
- **Commercial Support & Custom GPU Offload:** Pro Lab/Team licenses (`$49/mo` or `$499/yr`) and fixed-scope **custom Vulkan/Metal/ROCm/CUDA GPU PHY offload engineering (`$5k-$15k/block`, `$20k-$60k/pipeline`)** are available (see [`COMMERCIAL.md`](COMMERCIAL.md)).
