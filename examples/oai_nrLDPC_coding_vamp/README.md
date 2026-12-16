# OpenAirInterface (`nrLDPC_coding`) GPU Offload Plugin (`libldpc_vamp.so`)

Drop-in cross-vendor GPU 5G NR LDPC decoder plugin for **OpenAirInterface (`openairinterface5g` `develop` branch)** powered by `vamp-mimo-gpu` (**AMD Vulkan / Apple Metal / DX12 / NVIDIA Vulkan, zero CUDA**).

Unlike OAI's CUDA plugin (`nrLDPC_coding_cuda`, which only supports BG1 `Z >= 128` on NVIDIA hardware), `libldpc_vamp.so` offloads **all 3GPP TS 38.212 BG1 & BG2 lifting sizes (`Z = 2..384`)** in a **single GPU command submit per transport block**:

`short *llr (OAI i16)` -> **GPU Bit De-Interleave (`Q_m`)** -> **GPU Circular-Buffer RV0-RV3 + LBRM HARQ Soft Combining (persistent VRAM per `harq_unique_pid`)** -> **GPU JIT Layered QC-LDPC** -> **Inline GPU CRC-24A/B/16** -> **`uint8_t *c` (OAI MSB-first bytes)**

## 1. Build `libvamp_mimo_gpu.so`

```bash
cd vamp-mimo-gpu
cargo build --release
```

## 2. Build `libldpc_vamp.so` Against OpenAirInterface

```bash
cmake -S examples/oai_nrLDPC_coding_vamp -B build-oai-vamp \
    -DOAI_ROOT=/path/to/openairinterface5g \
    -DVAMP_MIMO_DIR=$(pwd)
cmake --build build-oai-vamp -j
```

Copy (or symlink) `build-oai-vamp/libldpc_vamp.so` and `target/release/libvamp_mimo_gpu.so` into your OAI `cmake_targets/ran_build/build/` directory (or add them to `LD_LIBRARY_PATH`).

## 3. Run OAI `ldpctest`, `nr_ulsim`, `nr_dlsim`, or `nr-softmodem`

```bash
# Segment-level benchmark (ldpctest)
./ldpctest -v _vamp -l8448 -n300 -S64 -s10

# Slot-level PUSCH / PDSCH simulator (full HARQ RV0-RV3 + LBRM + CRC-24A/B)
./nr_ulsim -n100 -s20 -m22 -R273 -r273 -W1 -y1 -z1 -P --loader.ldpc.shlibversion _vamp
./nr_dlsim -n100 -s20 -e22 -R273 -b273 -x1 -y1 -z1 -P --loader.ldpc.shlibversion _vamp

# Live gNB softmodem
./nr-softmodem -O gnb.conf --loader.ldpc.shlibversion _vamp
```

### Runtime Environment Knobs

- `VAMP_OAI_LLR_SCALE`: Float scale per quantized `int8_t` LLR unit (default `0.25`).
- `VAMP_OAI_NMS_ALPHA`: Normalized Min-Sum scaling factor (default `0.75`).

## 4. Standalone GPU Smoke Test (No OAI Checkout Required)

```bash
cmake -S examples/oai_nrLDPC_coding_vamp -B build-oai-mock -DVAMP_MIMO_DIR=$(pwd)
cmake --build build-oai-mock
./build-oai-mock/test_oai_shim
```
