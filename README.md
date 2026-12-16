# vamp-mimo-gpu

**Cross-vendor GPU soft-output Massive MIMO detector benchmark and compute engine in Rust + WGSL (`Vulkan / DX12 / Metal`)**

`vamp-mimo-gpu` is a clean-room, open-source GPU implementation and apples-to-apples benchmark of four classic soft-output MIMO detectors on consumer cross-vendor GPUs (no CUDA lock-in):

1. **Slot-MMSE** (`slot_mmse_fast32` / `slot_mmse_detect`): Channel-pinned 14-symbol LDS-GEMM unbiased Linear MMSE baseline (up to **1.11 Gbps** on RX 9070 XT).
2. **Slot-VAMP** (`slot_vamp_fast32` / `slot_vamp_detect`): Channel-pinned 14-symbol LDS-GEMM Vector Approximate Message Passing (Rangan, Schniter & Fletcher, IEEE TIT 2019) with an All-LDS packed-symmetric `2x2`-block Jacobi eigensolver and zero-VRAM-read eigenbasis ML objective guard (**73 to 347 Mbps** across `8x8` to `64x32` up to **256-QAM**, **7x to 12.5x faster than EP**).
3. **VAMP + Local-ML** (`vamp_ml_detect`): Eigen-VAMP followed by bounded discrete local-ML polish (`2^K` subcube search, `K=8`), included as an explicit ablation against plain Slot-VAMP.
4. **Cholesky-EP** (`ep_detect`): Expectation Propagation (Cespedes et al., IEEE TCOM 2014) using in-place LDS Cholesky factorization `Q = L L^T` and in-place lower-triangular inversion `L -> L^-1` with a scale-invariant PAM variance floor (`0.035 * d_min^2`).
5. **Matrix-Free CG-VAMP** (`cg_vamp_ml_detect`): Lanczos-trace + Preconditioned CG-VAMP with `O(K N^2)` precompute for large arrays up to **`128x128` complex (`N = 256`)** where `O(N^3)` Jacobi/Cholesky exceeds on-chip shared memory.

All GPU kernels are verified against `f64` CPU reference implementations (`src/cpu_ref.rs`) and exposed via a zero-dependency C ABI shared library (`include/vamp_mimo_gpu.h`) and Python/NumPy/Sionna wrapper (`python/vamp_mimo_gpu.py`).

---

## Benchmarks on AMD Radeon RX 9070 XT (Vulkan / WGSL)

![End-to-End Rate-1/2 LDPC Coded BLER Waterfalls](figures/bler_waterfall.svg)

![AMD Radeon RX 9070 XT Throughput and Accuracy-Speed Pareto Frontier](figures/gpu_benchmarks.svg)

### 1. Four-Way Same-Batch GPU Comparison (14-Symbol OFDM Slots)

Measured on an **AMD Radeon RX 9070 XT (Vulkan)** with up to `2,048` independent channels x `14` OFDM symbols = **`28,672` MIMO vectors/dispatch** (`1,024` channels = `14,336` vectors for `N_tx = 32`). Throughput (`Mbps`) is pure GPU compute (Gram + channel precompute + RHS + detector kernel, median of 5 runs after 3 warmups; PCIe host-device copy is tracked separately in `readback_time`).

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

### 2. End-to-End Rate-1/2 LDPC Coded BLER (4-Subband Frequency-Diverse OFDM, 1,036 Packets/SNR)

Each LDPC codeword is frequency-interleaved across 4 independent OFDM sub-bands (74 slots x 14 symbols = `1,036` coded packets per SNR point) and decoded with normalized min-sum BP (30 iterations, factor 0.75).

| Coded Scenario | LDPC `(N, K)` | MMSE @ 10% BLER | Slot-VAMP @ 10% BLER | Cholesky-EP @ 10% BLER | BLER at High SNR (MMSE / VAMP / EP) |
|---|---|---:|---:|---:|---:|
| `16x16` 16-QAM Kronecker `r=0.7` | `(256, 128)` | > 20.5 dB | 19.6 dB (**11.3x > EP**) | **18.4 dB** | @ 20 dB: `17.76% / 8.20% / 3.09%` |
| `32x32` 16-QAM Kronecker `r=0.6` | `(512, 256)` | 19.3 dB | 17.2 dB (**+2.1 dB, 8.6x > EP**) | **16.9 dB (+2.4 dB)** | @ 20 dB: `5.60% / 1.25% / 0.39%` |
| `32x32` 16-QAM DualPol (20cl) | `(512, 256)` | > 20.5 dB | 18.7 dB (**8.5x > EP**) | **18.2 dB** | @ 20 dB: `20.66% / 4.05% / 2.12%` |
| `32x32` 64-QAM loaded (`N=64`) | `(768, 384)` | 24.7 dB | 22.0 dB (**+2.7 dB, 8.5x > EP**) | **21.2 dB (+3.5 dB)** | @ 26 dB: `3.67% / 1.06% / 0.58%` |

### 3. Matrix-Free Large-Array Scaling (`cg-vamp`, `N = 128..256`)

For `N_tx > 32` (`N > 64` real dims), full `N x N` eigen/Cholesky matrices exceed WebGPU's 32 KB workgroup shared memory. `cg-vamp` avoids `O(N^3)` factorization using a 14-step Lanczos quadrature trace estimator + Jacobi-preconditioned CG:

| Scenario (`cg-vamp`, 14 syms/ch) | SNR | MMSE BER / GMI | CG-VAMP BER / GMI | Precompute ms | Detect ms |
|---|---:|---:|---:|---:|---:|
| `64x64` QPSK ideal (`N=128`, 256 ch) | 9 dB | 6.27% / 0.7723 | **0.58% / 0.9594** | 9.52 | 99.73 |
| `64x64` QPSK corr `r=0.7` (`N=128`, 256 ch) | 9 dB | 11.54% / 0.6096 | **7.47% / 0.6824** | 10.50 | 233.81 |
| `128x64` 16-QAM rect `r=0.6/0.5` (`N=128`, 256 ch) | 14 dB | 5.77% / 0.7936 | **2.15% / 0.8726** | 15.60 | 175.02 |
| `128x128` QPSK ideal (`N=256`, 64 ch) | 9 dB | 6.26% / 0.7739 | **0.45% / 0.9744** | 36.96 | 68.58 |

---

## Honest Engineering Takeaways & Trade-Offs

This benchmark surfaced four concrete engineering findings rather than a one-size-fits-all winner:

1. **Cholesky-EP vs. Slot-VAMP is a classic accuracy-vs-throughput Pareto trade-off:**
   - **EP** tracks exact per-stream diagonal variances `diag(Q^-1)` via 10 Cholesky factorizations and triangular inversions per symbol, winning coded BLER by **+0.3 to +1.2 dB** (largest gap on finite `8x8` and `16x16` correlated arrays where scalar self-averaging has higher variance).
   - **Slot-VAMP** amortizes a single All-LDS eigendecomposition across all 14 symbols in an OFDM slot and tiles 7 symbols in scalar registers over LDS-resident `V`, running **7x to 12.5x faster than EP** (`73 - 347 Mbps` vs `8.5 - 30.5 Mbps`) while coming within `0.3 - 0.8 dB` of EP on `32x32` loaded arrays.
2. **Local-ML (`VAMP+ML`, `K=8`) ablation:**
   - Adding a 256-word discrete subcube polish on top of VAMP gives modest uncoded BER/GMI gains on small `8x8` arrays (`+0.022` GMI), **but provides essentially zero coded BLER gain over plain Slot-VAMP on `16x16` and `32x32` LDPC links** while cutting throughput by `2.3x to 8x`. Keeping the ablation visible avoids overclaiming.
3. **Why Slot-VAMP needed an eigenbasis objective guard:**
   - Un-guarded finite-size VAMP at `N = 16..64` can oscillate after early convergence (especially at high SNR / 256-QAM), causing GMI collapse if final-iteration precision spikes. Evaluating `Q(x_hard) = sum_k (lam_k u_k^2 - 2 b_proj_k u_k)` (`u = V^T x_hard`) directly in LDS adds zero global VRAM traffic and eliminates divergence cleanly.
4. **Known limitations & current scope:**
   - **Channel models:** Built-in CLI generators implement exponential Kronecker Rayleigh (`r_tx`, `r_rx`) and a dual-polarized (`+45/-45 deg`, `XPR = 7 dB`) multi-cluster geometric fading model. These are **not** full 3GPP TR 38.901 CDL tap-delay-line models; use `SionnaMimoDetector` in `python/vamp_mimo_gpu.py` to evaluate directly on standardized 3GPP CDL-A/B/C/D/E channels inside NVIDIA Sionna.
   - **Perfect CSI & single-pass detection:** Current kernels assume known channel `H` and noise variance `N_0` per coherence block (no pilot channel estimation or outer-loop turbo-LDPC feedback yet).
   - **`cg-vamp` throughput:** `cg_vamp_ml_gpu.wgsl` currently runs 1 symbol per workgroup (not yet slot-batched like `slot_vamp_gpu.wgsl`), so `slot-vamp` should be preferred for `N <= 64`.
   - **No-local-array WGSL constraint:** All PAM denoisers and bit-LLR loops are written in pure scalar registers (zero dynamic-indexed function-local arrays) to avoid an AMD RDNA 4 Vulkan SPIR-V miscompilation observed with `array<f32, 16>`.

---

## GPU Kernel Architecture (`shaders/`)

- `shaders/gram_rhs.wgsl`: Symmetric upper-triangle `G = A^T A` (`compute_gram`) and 7-symbol register-tiled `B = A^T Y` (`compute_rhs_slot`, 7x reuse of `A`).
- `shaders/sym_eig_fast32.wgsl`: All-LDS cyclic Jacobi eigensolver for even `N <= 32` (`4 KB` `s_a` + `4 KB` `s_vt`, closed-form circle-method pairing, 4-8 threads/pair).
- `shaders/sym_eig_lds.wgsl`: All-LDS packed-symmetric `2x2`-block cyclic Jacobi eigensolver for even `32 < N <= 64` (`8.3 KB` packed upper triangle `s_a[2080]` + `16 KB` `s_vt[4096]` = `25.4 KB` total LDS, zero global VRAM traffic during sweeps, 128 threads/workgroup, disjoint `B'_{u,v} = J_u^T B_{u,v} J_v` block rotations).
- `shaders/slot_vamp_fast32.wgsl` & `shaders/slot_vamp_gpu.wgsl`: Channel-pinned 14-symbol LDS-GEMM VAMP & MMSE (`@workgroup_size(32)` / `9.6 KB` LDS for `N <= 32`; `@workgroup_size(64)` / `27 KB` LDS for `32 < N <= 64`), 1-pass shifted PAM variance, uniform all-done early exit, and eigenbasis ML objective guard.
- `shaders/ep_gpu.wgsl`: In-place LDS Cholesky (`Q = L L^T`), forward/backward solve, and in-place lower-triangular inversion (`L -> L^-1` inside a single `16 KB` `s_l[4096]` buffer) with scale-invariant variance floor `0.035 * d_min^2` and Cespedes damping.
- `shaders/lanczos_trace.wgsl` & `shaders/cg_vamp_ml_gpu.wgsl`: Matrix-free 14-step Lanczos quadrature trace + Jacobi-PCG VAMP up to `N = 256` (`128x128` complex).

---

## Quick Start

### 1. Build & Run Hardware Verification Tests

```bash
cargo test
cargo build --release
```

`cargo test` runs 6 real GPU hardware tests covering:
- All 3 Jacobi eigensolver paths (`fast32` `N=32`, packed-symmetric `lds` `N=48`, global `N=80`) to `< 1e-4` reconstruction and orthogonality error against `f64` CPU reference
- Bit and LLR parity of GPU Slot-MMSE, Eigen-VAMP, Slot-VAMP, and Cholesky-EP against `f64` CPU references across BPSK, QPSK, 16-QAM, 64-QAM, and 256-QAM
- Matrix-free `cg-vamp` parity against `eigen-vamp` and `128x128` (`N=256`) scaling
- Rate-1/2 LDPC encoding and soft min-sum decoding

### 2. Run Benchmarks on Your GPU

```bash
# Detect Vulkan / DX12 / Metal GPU adapter
cargo run --release -- info

# Full 4-way comparison (Slot-MMSE vs Slot-VAMP vs VAMP+ML vs Cholesky-EP)
cargo run --release -- compare --channels 1024 --syms-per-ch 14

# Single-backend timing breakdown (Pre ms / Det ms / us/vec / Mbps)
cargo run --release -- bench --backend slot-vamp --channels 2048
cargo run --release -- bench --backend cg-vamp --channels 256

# 4-subband OFDM Rate-1/2 LDPC coded BLER waterfall (1,036 packets/SNR)
cargo run --release -- coded --channel-model toeplitz --modulation qam16 --m-rx 32 --n-tx 32 --corr 0.6 --packets 1024
cargo run --release -- coded --channel-model dual-pol-cluster --modulation qam16 --m-rx 32 --n-tx 32 --clusters 20 --packets 1024
cargo run --release -- coded --channel-model toeplitz --modulation qam64 --m-rx 32 --n-tx 32 --corr 0.0 --packets 1024
```

### 3. Python / NumPy / NVIDIA Sionna Shared Library

`cargo build --release` emits `vamp_mimo_gpu.dll` / `libvamp_mimo_gpu.so` / `libvamp_mimo_gpu.dylib` alongside the C header `include/vamp_mimo_gpu.h`:

```bash
python python/vamp_mimo_gpu.py
```

```python
from python.vamp_mimo_gpu import GpuMimoDetector

with GpuMimoDetector() as det:
    # h_c: (B_ch, M_rx, N_tx) complex64, y_c: (B_ch, 14, M_rx) complex64
    bits, llrs, gpu_ms = det.detect_complex(
        h_c, y_c, noise_var_complex=n0, modulation="64qam", backend="slot-vamp"
    )
```

Supported `backend` values: `"slot-vamp"` (`N <= 64`, fastest), `"ep"` (`N <= 64`, best small-N coded BLER), `"cg-vamp"` (`N <= 256`, matrix-free), and `"eigen-vamp"` (`N <= 128`, with local-ML).

---

## References & Attribution

- J. Cespedes, P. M. Olmos, M. Sanchez-Fernandez, and F. Perez-Cruz, *"Expectation Propagation Detection for High-Order High-Dimensional MIMO Systems,"* IEEE Trans. Communications, 2014.
- J. Ma and L. Ping, *"Orthogonal AMP,"* IEEE Access, 2017.
- S. Rangan, P. Schniter, and A. K. Fletcher, *"Vector Approximate Message Passing,"* IEEE Trans. Information Theory, 2019.
- Inspired to build a reproducible cross-vendor GPU Massive MIMO benchmark after reading D. Papailiopoulos et al., [`anadim/information-theory`](https://github.com/anadim/information-theory) (Dec 2026).

---

## License

Dual-licensed under **GNU AGPL-3.0** (`LICENSE`) for open-source and research use, with commercial licensing available for proprietary products (see [`COMMERCIAL.md`](COMMERCIAL.md)).
