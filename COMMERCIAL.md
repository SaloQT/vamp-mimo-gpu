# Commercial Licensing & Custom Baseband Engineering

`vamp-mimo-gpu` is available under a **dual-license model**:

- **Open Source:** GNU Affero General Public License v3.0 (`LICENSE`) for research, evaluation, and AGPL-compatible projects.
- **Commercial License:** For closed-source or proprietary deployments where AGPL-3.0 obligations are incompatible with your product, customer agreements, or distribution model.

## Who Needs a Commercial License

You need a commercial license if you integrate `vamp-mimo-gpu` (source, WGSL shaders, C ABI library, or derivatives) into:

- Proprietary Open-RAN, Private 5G/6G, or GPU-RAN DU/PHY software
- Commercial or dual-use satellite, CubeSat, drone, underwater acoustic, or tactical SDR modems
- Proprietary GNSS / RTK carrier-phase ambiguity resolution or radar/signal-processing products
- Closed-source wireless simulation toolkits, SDKs, or cloud-hosted services

## Commercial Offerings

1. **SDK / Source License:** Perpetual or annual commercial license for the cross-vendor Rust + WGSL (`Vulkan / DX12 / Metal`) engine, C ABI, and Python/Sionna bindings.
2. **Custom Acceleration & Porting:**
   - Persistent VRAM ring-buffer / multi-subcarrier OFDM slot batching (100+ Mbps to multi-Gbps targets)
   - Direct integration into **srsRAN**, **OpenAirInterface**, **GNU Radio (C++ OOT)**, or **NVIDIA Sionna**
   - Native **ROCm/HIP**, **CUDA**, or **FPGA/HLS** kernel ports
   - Custom constellations (1024-QAM, APSK, non-uniform shaping), imperfect-CSI / pilot-aided channel estimation, and iterative turbo-MIMO feedback with your LDPC/Polar decoder

## Free 48-Hour Benchmark on Your Channel Data

If you are evaluating `vamp-mimo-gpu` for a real modem or RAN workload, send a representative set of anonymized channel matrices / test vectors (or 3GPP/satellite link parameters). We will run an apples-to-apples BER, soft-LLR GMI, coded BLER, and GPU latency report against your baseline within 48 hours at no cost.

## Contact

- X (preferred for commercial licensing & benchmark inquiries): [@SalohQT](https://x.com/SalohQT) (DM open)
- GitHub: [https://github.com/SaloQT/vamp-mimo-gpu](https://github.com/SaloQT/vamp-mimo-gpu) (or open a GitHub issue for public technical questions)
