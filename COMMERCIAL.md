# Commercial Licensing & Custom Baseband Engineering

`vamp-mimo-gpu` is available under a **dual-license model**:

- **Open Source:** GNU Affero General Public License v3.0 (`LICENSE`) for academic research, evaluation, and AGPL-compatible projects.
- **Commercial License:** Available for closed-source or proprietary products where AGPL-3.0 terms do not fit your distribution or customer requirements.

## Scope & Custom Engineering

If you are evaluating `vamp-mimo-gpu` for proprietary software-defined radio, GPU-RAN, satellite modem, or wireless simulation tooling, commercial support is available for:

- Commercial source/SDK licensing of the Rust + WGSL (`Vulkan / DX12 / Metal`) engine, C ABI, and Python/Sionna bindings
- Custom kernel engineering (persistent VRAM ring buffers, slot-batched CG-VAMP for `N > 64`, native ROCm/HIP or CUDA ports, FP16/mixed-precision tuning)
- Integration with **NVIDIA Sionna**, **srsRAN**, **OpenAirInterface**, or **GNU Radio**
- Imperfect CSI / pilot channel estimation, custom constellations (1024-QAM / APSK), and iterative turbo-MIMO feedback

## Benchmark on Your Channel Data

Send anonymized test channel matrices or Sionna/3GPP link parameters and we can run a reproducible BER, soft-LLR GMI, coded BLER, and GPU latency report comparing MMSE, Slot-VAMP, and Cholesky-EP on your workload.

## Contact

- X: [@SalohQT](https://x.com/SalohQT) (DM open)
- GitHub: [https://github.com/SaloQT/vamp-mimo-gpu](https://github.com/SaloQT/vamp-mimo-gpu) (issues welcome for public technical questions)
