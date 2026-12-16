# Commercial Licensing & Custom GPU PHY Engineering

`vamp-mimo-gpu` is available under a **dual-license model** plus fixed-scope GPU offload engineering for wireless, SDR, defense, satellite, and OpenRAN teams avoiding NVIDIA CUDA / Aerial lock-in.

---

## Pricing Tiers

| Tier | Price | What You Get |
|---|---:|---|
| **Open Source (LGPL-3.0-or-later)** | Free | Full Rust + WGSL source, dynamic shared-library (`dlopen` / `.so` / `.dll`) linking for OAI / srsRAN / GNU Radio, permissive `MIT OR Apache-2.0 OR LGPL-3.0-or-later` C ABI header (`include/vamp_mimo_gpu.h`), CLI benchmarks, and Python/Sionna bindings under `LICENSE`. |
| **Pro Lab / Commercial Seat** | **$49 / mo** or **$499 / yr** per seat | Commercial closed-source license (static linking, proprietary shader/library modifications without LGPL obligations) for the end-to-end cross-vendor GPU 5G PHY engine (OFDM DMRS ChEst + Soft MIMO + 35.5 Gbps JIT 5G NR QC-LDPC + Sionna & GNU Radio blocks), prebuilt native binaries (Windows/Linux/macOS), and priority bug/integration support. |
| **Team / Site License** | **$2,400 / yr** (up to 10 seats) | Organization-wide commercial license, CI/wheel builds for your target OS + GPU fleet (AMD Radeon/Instinct, Apple M-series, Intel, NVIDIA), and direct engineering Slack/email channel. |
| **Custom GPU Block Offload** | **$5,000 - $15,000** fixed scope | One production-grade custom GPU DSP/PHY block (Vulkan/WGSL, Metal, ROCm/HIP, or CUDA) + C ABI + Python/GNU Radio/srsRAN/OAI wrapper + bit-exact CPU reference & hardware benchmark report. |
| **Full GPU PHY Pipeline Offload** | **$20,000 - $60,000** fixed scope | End-to-end GPU-resident TX/RX baseband pipeline with persistent VRAM ring buffers, real-time SDR/USRP/DPDK streaming, custom waveform/FEC kernels, and hardware-in-the-loop latency certification. |

---

## What We Build for Customers

- **NVIDIA Sionna non-CUDA acceleration:** Drop-in AMD Vulkan & Apple Metal acceleration for teams stuck on CPU fallback or tired of renting cloud NVIDIA GPUs daily.
- **GNU Radio / SDR / CubeSat / Drone modem offload:** Real-time `gr.sync_block` and C++ OOT blocks moving heavy MIMO, OFDM equalization, LDPC/Polar FEC, polyphase channelizers, and matched-filter correlation onto edge AMD/Apple/Intel/NVIDIA GPUs.
- **srsRAN / OpenAirInterface / OpenRAN L1 offload:** Cross-vendor Vulkan/ROCm/HIP alternatives to NVIDIA Aerial (`~$4,500/GPU/yr` + H100/Grace Hopper hardware) for PUSCH DMRS channel estimation, soft-output MIMO detection, and 5G NR BG1/BG2 LDPC decoding.
- **Custom waveforms & advanced PHY:** 1024-QAM / APSK demapping, OTFS / Zak-OTFS equalizers, iterative turbo-MIMO-LDPC receivers, and persistent zero-copy VRAM pipelines.

---

## Free 48-Hour Benchmark Audit

Send anonymized channel matrices, Sionna link config, or GNU Radio block specs (no proprietary IP required). Within 48 hours we will return a reproducible report measuring:
- End-to-end GPU vs. CPU latency and throughput (`ms` and `Mbps`) on cross-vendor hardware
- Coded BLER / BER / GMI / NMSE comparison on your exact SNR and channel profile
- Concrete fixed-price scope and timeline if custom integration makes sense

---

## Contact

- **X (fastest):** [@SalohQT](https://x.com/SalohQT) (DMs open to everyone)
- **GitHub:** [https://github.com/SaloQT/vamp-mimo-gpu](https://github.com/SaloQT/vamp-mimo-gpu) (open an issue for public technical questions)
