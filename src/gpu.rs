//! Cross-vendor GPU MIMO detector engine using `wgpu` (Vulkan / DX12 / Metal).
//!
//! Runs the entire receiver chain on GPU:
//!   1. `compute_gram`: symmetric `G = A^T A` per channel (supports rectangular `m x n`)
//!   2. `jacobi_eigen_fast32` / `jacobi_eigen_lds` / `jacobi_eigen` (or `compute_lanczos_trace`)
//!   3. `compute_rhs_slot` / `compute_rhs`: `b = A^T y` (7x channel-matrix reuse across OFDM tiles)
//!   4. `slot_vamp_detect` / `slot_mmse_detect` / `ep_detect` / `vamp_ml_detect` / `cg_vamp_ml_detect`

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::constellation::Constellation;
use crate::ldpc::LdpcGraphCsr;
use crate::nr_ldpc::NrQcProto;
use crate::nr_ldpc_jit::{NrQcJitKey, NrQcJitMode, NrQcJitProgram, generate_nr_qc_wgsl};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GramParams {
    m: u32,
    n: u32,
    num_channels: u32,
    num_symbols: u32,
    syms_per_channel: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EigParams {
    n: u32,
    num_channels: u32,
    max_sweeps: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LanczosParams {
    n: u32,
    num_channels: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DetectParams {
    m: u32,
    n: u32,
    num_symbols: u32,
    syms_per_channel: u32,
    constellation_id: u32,
    subcube_k: u32,
    sigma_w2: f32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SlotParams {
    m: u32,
    n: u32,
    num_channels: u32,
    syms_per_channel: u32,
    constellation_id: u32,
    max_iters: u32,
    sigma_w2: f32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EpParams {
    m: u32,
    n: u32,
    num_symbols: u32,
    syms_per_channel: u32,
    constellation_id: u32,
    ep_iters: u32,
    sigma_w2: f32,
    damping: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LdpcParams {
    n: u32,
    m: u32,
    num_edges: u32,
    num_codewords: u32,
    max_iters: u32,
    norm_factor: f32,
    off_edge_var: u32,
    off_var_ptr: u32,
    off_var_edges: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NrQcParams {
    z: u32,
    k: u32,
    k_ldpc: u32,
    n_tx: u32,
    n_core: u32,
    m_b: u32,
    num_codewords: u32,
    max_iters: u32,
    norm_factor: f32,
    llr_scale: f32,
    input_mode: u32,
    words_per_cw: u32,
    off_col_ptr: u32,
    off_col_edges: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ChestParams {
    m_rx: u32,
    n_tx: u32,
    l_pilots: u32,
    n_pilots: u32,
    n_sc: u32,
    num_slots: u32,
    inv_pilot_energy: f32,
    real_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DeinterleaveParams {
    num_slots: u32,
    n_sc: u32,
    syms_per_slot: u32,
    bits_per_sym: u32,
    sc_per_cw: u32,
    total_bits: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HarqDematchParams {
    num_cbs: u32,
    first_r_e2: u32,
    e1: u32,
    e2: u32,
    q_m: u32,
    eff_len: u32,
    u_k0: u32,
    clear_harq: u32,
    harq_stride_u32: u32,
    n_tx_ldpc_u32: u32,
    harq_cb_base: u32,
    total_words_per_cb: u32,
    sign_scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CrcParams {
    num_cbs: u32,
    k_prime: u32,
    words_per_cb: u32,
    crc_type: u32,
    oai_words_per_cb: u32,
    zero_failed_cb: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Configuration for a fused GPU 3GPP TS 38.212 HARQ slot decode
/// (`Bit De-Interleave -> Circular-Buffer RV0-RV3 HARQ Combine -> JIT QC-LDPC -> GPU CRC-24A/B/16`).
#[derive(Debug, Clone)]
pub struct NrHarqSlotConfig {
    pub bg: crate::nr_ldpc::NrBaseGraph,
    pub z: usize,
    /// Information + CRC bits per code block (`K' = K - F`).
    pub k_prime: usize,
    /// Number of code blocks `C` in this transport block.
    pub num_cbs: usize,
    /// First code-block index using `e2` instead of `e1` (`C` if all CBs have length `e1`).
    pub first_r_e2: usize,
    /// Rate-matched coded length `E` for CBs `0 .. first_r_e2`.
    pub e1: usize,
    /// Rate-matched coded length `E2` for CBs `first_r_e2 .. num_cbs`.
    pub e2: usize,
    /// Modulation order `Q_m` (`1, 2, 4, 6, 8`).
    pub q_m: usize,
    /// Redundancy version `rv_idx` (`0, 1, 2, 3`).
    pub rv_idx: u8,
    /// Limited Buffer Rate Matching transport block size in bits (`0` disables LBRM).
    pub tbs_lbrm: usize,
    /// Persistent VRAM HARQ process ID (each PID keeps its own circular buffer across rounds).
    pub harq_pid: usize,
    /// Clear the persistent HARQ buffer before combining (`true` for round 0 / new TB).
    pub clear_harq: bool,
    /// Scale and sign multiplier converting input `i16` LLRs to Sionna `i8` (`-1.0` for OAI positive=0, `+1.0` for Sionna positive=1).
    pub sign_scale: f32,
    /// Float LLR scale passed to the JIT LDPC kernel per 1 unit of quantized `i8`.
    pub llr_scale: f32,
    pub max_iters: u32,
    pub norm_factor: f32,
    pub crc_kind: crate::nr_harq::NrCrcKind,
    /// If `true`, populate `oai_bytes` with MSB-first OAI-packed bytes (`K >> 3` per CB).
    pub oai_msb_bytes: bool,
    /// If `true`, zero `oai_bytes` of any CB failing CRC (matches OAI convention).
    pub zero_failed_cb: bool,
}

/// Output from `GpuMimoEngine::decode_nr_ldpc_harq_slot`.
#[derive(Debug, Clone)]
pub struct GpuHarqSlotOutput {
    /// Decoded LSB-first packed `u32` info bits (`[num_cbs * words_per_cb]`, populated when `!oai_msb_bytes`).
    pub packed_bits_lsb32: Vec<u32>,
    /// Decoded OAI MSB-first packed bytes (`[num_cbs * oai_bytes_per_cb]`, populated when `oai_msb_bytes`).
    pub oai_bytes: Vec<u8>,
    /// Per-CB pass flags (GPU CRC-24A/B/16 pass if enabled, else LDPC syndrome convergence).
    pub crc_pass: Vec<bool>,
    pub words_per_cb: usize,
    pub oai_bytes_per_cb: usize,
    pub compute_time: Duration,
}

/// Metadata about the active GPU device.
#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub max_storage_binding_mb: u64,
    pub max_workgroup_storage_kb: u32,
    pub max_workgroup_size_x: u32,
    pub has_shader_f16: bool,
    pub has_subgroups: bool,
    pub has_timestamp_query: bool,
    pub has_mappable_primary_buffers: bool,
}

/// Output + detailed wall-clock breakdown of a batched GPU detection run.
#[derive(Debug, Clone)]
pub struct GpuBatchOutput {
    pub bits: Vec<u8>,
    pub llrs: Vec<f32>,
    /// Time for channel precompute on GPU (amortized over OFDM slot).
    pub precompute_time: Duration,
    /// Time for `RHS + detector kernel` on GPU (per-symbol detection cost).
    pub detect_time: Duration,
    /// Time to read back hard bits + soft LLRs from VRAM to host RAM.
    pub readback_time: Duration,
}

/// Output of a 4-way same-batch comparison on GPU (`even N <= 64`):
/// Slot-MMSE, Slot-VAMP (14-sym LDS-GEMM), Eigen-VAMP+Local-ML, and Cholesky-EP.
#[derive(Debug, Clone)]
pub struct GpuCompare4Output {
    pub mmse: GpuBatchOutput,
    pub slot_vamp: GpuBatchOutput,
    pub vamp_ml: GpuBatchOutput,
    pub ep: GpuBatchOutput,
}

/// Output of batched GPU LDPC Belief-Propagation decoding.
#[derive(Debug, Clone)]
pub struct GpuLdpcOutput {
    pub bits: Vec<u8>,
    pub converged: Vec<bool>,
    pub compute_time: Duration,
    pub readback_time: Duration,
    /// Hardware GPU kernel execution time via `TIMESTAMP_QUERY` (when supported & warmed up).
    pub gpu_kernel_time: Option<Duration>,
}

/// Zero-unpack bit-packed output of batched GPU LDPC decoding (`words_per_cw = ceil(k / 32)`).
#[derive(Debug, Clone)]
pub struct GpuLdpcPackedOutput {
    pub packed_bits: Vec<u32>,
    pub words_per_cw: usize,
    pub converged: Vec<bool>,
    pub compute_time: Duration,
    pub readback_time: Duration,
    pub gpu_kernel_time: Option<Duration>,
}

/// Output of batched GPU OFDM DMRS LS / Wiener-LMMSE channel estimation.
#[derive(Debug, Clone)]
pub struct GpuChestOutput {
    /// Interleaved complex `[num_slots, n_sc, m_rx, n_tx, 2]` f32 estimated channels.
    pub h_est_c: Vec<f32>,
    /// Real-equivalent `[num_slots * n_sc, 2*m_rx, 2*n_tx]` f32 scaled by `real_scale`.
    pub a_est_real: Vec<f32>,
    pub compute_time: Duration,
    pub readback_time: Duration,
}

/// MIMO detector choice inside the fused end-to-end GPU 5G PHY receiver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum PhyDetectorKind {
    SlotMmse,
    SlotVamp,
    Ep,
}

/// Configuration for the fused GPU-resident 5G OFDM PHY receiver (`ChEst -> MIMO -> LDPC`).
#[derive(Debug, Clone, Copy)]
pub struct PhySlotConfig {
    pub m_rx: usize,
    pub n_tx: usize,
    pub l_pilots: usize,
    pub n_pilots: usize,
    pub n_sc: usize,
    pub syms_per_slot: usize,
    pub num_slots: usize,
    pub sc_per_cw: usize,
    pub inv_pilot_energy: f32,
    pub real_scale: f32,
    pub sigma_w2: f32,
    pub constellation: Constellation,
    pub detector: PhyDetectorKind,
    pub ldpc_iters: u32,
    pub ldpc_norm: f32,
    pub warmup: bool,
}

/// Output + per-stage GPU timings of the fused end-to-end GPU 5G PHY receiver.
#[derive(Debug, Clone)]
pub struct GpuPhyRxOutput {
    pub decoded_bits: Vec<u8>,
    pub converged: Vec<bool>,
    pub h_est_c: Vec<f32>,
    pub cw_llrs: Vec<f32>,
    pub chest_time: Duration,
    pub mimo_time: Duration,
    pub ldpc_time: Duration,
    pub readback_time: Duration,
}

async fn compile_wgsl(device: &wgpu::Device, label: &str, src: &str) -> Result<wgpu::ShaderModule> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let info = module.get_compilation_info().await;
    let err = scope.pop().await;
    if err.is_some()
        || info
            .messages
            .iter()
            .any(|m| m.message_type == wgpu::CompilationMessageType::Error)
    {
        let mut msg = format!("WGSL error in {label}:\n");
        for m in &info.messages {
            if let Some(loc) = m.location {
                msg.push_str(&format!(
                    "  line {} col {}: {}\n",
                    loc.line_number, loc.line_position, m.message
                ));
            } else {
                msg.push_str(&format!("  {}\n", m.message));
            }
        }
        if let Some(e) = err {
            msg.push_str(&format!("  wgpu: {e}\n"));
        }
        anyhow::bail!(msg);
    }
    Ok(module)
}

/// Which GPU solver backend to dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum SolverBackend {
    /// Channel-pinned 14-symbol LDS-GEMM VAMP (highest throughput, even N <= 64).
    SlotVamp,
    /// In-place LDS Cholesky Expectation Propagation (per-stream cavity precision, N <= 64).
    Ep,
    /// Matrix-free Lanczos-trace + Preconditioned CG-VAMP (O(K*N^2) precompute, N <= 256).
    CgVamp,
    /// Exact Cyclic Jacobi eigensolver + Eigen-VAMP + Local-ML (even N <= 128).
    EigenVamp,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NrQcPipeKind {
    Z32,
    Z128,
    Z256,
    Pk2Z32,
    Pk2Z96,
    Pk2Z192,
    Pk2Z256,
    F16Z384,
}

type NrQcProtoKey = (u8, usize, usize, usize, usize);
type NrQcBindGroupKey = (NrQcPipeKind, NrQcProtoKey, usize, usize, usize, usize);

/// Persistent cached GPU buffers & bind group for zero-reallocation native 5G NR QC-LDPC decoding.
#[derive(Default)]
struct NrQcBufferCache {
    proto_key: Option<NrQcProtoKey>,
    proto_buf: Option<wgpu::Buffer>,
    params_buf: Option<wgpu::Buffer>,
    last_params: Option<[u8; std::mem::size_of::<NrQcParams>()]>,
    llr_byte_cap: usize,
    llr_buf: Option<wgpu::Buffer>,
    llr_upload_staging: Option<wgpu::Buffer>,
    bits_cap: usize,
    out_bits_buf: Option<wgpu::Buffer>,
    bits_staging: Option<wgpu::Buffer>,
    conv_cap: usize,
    out_conv_buf: Option<wgpu::Buffer>,
    conv_staging: Option<wgpu::Buffer>,
    c2v_byte_cap: usize,
    g_c2v_buf: Option<wgpu::Buffer>,
    bg_key: Option<NrQcBindGroupKey>,
    bind_group: Option<wgpu::BindGroup>,
    jit_pipelines: HashMap<NrQcJitKey, (wgpu::ComputePipeline, NrQcJitProgram)>,
    spill_byte_cap: usize,
    spill_buf: Option<wgpu::Buffer>,
    jit_bg_key: Option<(NrQcJitKey, usize, usize, usize, usize)>,
    jit_bind_group: Option<wgpu::BindGroup>,
    // Zero-copy host-mapped primary storage buffers for low-latency single-slot (1..128 CB) decoding.
    slot_llr_cap: usize,
    slot_llr_buf: Option<wgpu::Buffer>,
    slot_llr_mapped: bool,
    slot_llr_mapped_len: usize,
    slot_bits_cap: usize,
    slot_conv_cap: usize,
    slot_bits_offset: u64,
    slot_out_buf: Option<wgpu::Buffer>,
    slot_jit_bg_key: Option<(NrQcJitKey, usize, usize, usize, usize)>,
    slot_jit_bind_group: Option<wgpu::BindGroup>,
}

/// Persistent cached GPU buffers for zero-reallocation LDPC decoding (Python / Sionna / C ABI).
#[derive(Default)]
struct LdpcBufferCache {
    graph_key: Option<(usize, usize, usize, u64)>,
    graph_buf: Option<wgpu::Buffer>,
    graph_offsets: (u32, u32, u32),
    params_buf: Option<wgpu::Buffer>,
    llr_cap: usize,
    llr_buf: Option<wgpu::Buffer>,
    bits_cap: usize,
    out_bits_buf: Option<wgpu::Buffer>,
    bits_staging: Option<wgpu::Buffer>,
    conv_cap: usize,
    out_conv_buf: Option<wgpu::Buffer>,
    conv_staging: Option<wgpu::Buffer>,
    g_post_cap: usize,
    g_post_buf: Option<wgpu::Buffer>,
    g_c2v_cap: usize,
    g_c2v_buf: Option<wgpu::Buffer>,
}

fn unpack_ldpc_bits(packed: &[u32], num_codewords: usize, n: usize) -> Vec<u8> {
    const BYTE_LUT: [[u8; 8]; 256] = {
        let mut lut = [[0u8; 8]; 256];
        let mut v = 0usize;
        while v < 256 {
            let mut b = 0usize;
            while b < 8 {
                lut[v][b] = ((v >> b) & 1) as u8;
                b += 1;
            }
            v += 1;
        }
        lut
    };
    let words_per_cw = n.div_ceil(32);
    let mut bits = vec![0u8; num_codewords * n];
    let full_words = n / 32;
    let rem_bits = n % 32;
    let unpack_chunk = |cw_start: usize, dst_chunk: &mut [u8]| {
        let count = dst_chunk.len() / n;
        for i in 0..count {
            let cw = cw_start + i;
            let src = &packed[cw * words_per_cw..(cw + 1) * words_per_cw];
            let dst = &mut dst_chunk[i * n..(i + 1) * n];
            for (w_idx, &word) in src[..full_words].iter().enumerate() {
                let off = w_idx * 32;
                dst[off..off + 8].copy_from_slice(&BYTE_LUT[(word & 0xFF) as usize]);
                dst[off + 8..off + 16].copy_from_slice(&BYTE_LUT[((word >> 8) & 0xFF) as usize]);
                dst[off + 16..off + 24].copy_from_slice(&BYTE_LUT[((word >> 16) & 0xFF) as usize]);
                dst[off + 24..off + 32].copy_from_slice(&BYTE_LUT[((word >> 24) & 0xFF) as usize]);
            }
            if rem_bits > 0 {
                let word = src[full_words];
                let off = full_words * 32;
                for b in 0..rem_bits {
                    dst[off + b] = ((word >> b) & 1) as u8;
                }
            }
        }
    };
    if num_codewords * n >= 262_144 && num_codewords >= 16 {
        let threads = std::thread::available_parallelism()
            .map(|p| p.get().min(8))
            .unwrap_or(4);
        let cw_per_chunk = num_codewords.div_ceil(threads);
        std::thread::scope(|scope| {
            for (ci, dst_chunk) in bits.chunks_mut(cw_per_chunk * n).enumerate() {
                let cw_start = ci * cw_per_chunk;
                scope.spawn(move || unpack_chunk(cw_start, dst_chunk));
            }
        });
    } else {
        unpack_chunk(0, &mut bits);
    }
    bits
}

fn ldpc_graph_hash(graph: &LdpcGraphCsr) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u32| {
        *h ^= v as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for &x in &graph.check_ptr {
        mix(&mut h, x);
    }
    for &x in &graph.edge_var {
        mix(&mut h, x);
    }
    for &x in &graph.var_ptr {
        mix(&mut h, x);
    }
    for &x in &graph.var_edges {
        mix(&mut h, x);
    }
    h
}

#[derive(Default)]
struct EpJitCache {
    n16: Option<wgpu::ComputePipeline>,
    n32: Option<wgpu::ComputePipeline>,
    n64: Option<wgpu::ComputePipeline>,
}

#[derive(Default)]
struct HarqBufferCache {
    harq_pool: std::collections::HashMap<usize, (wgpu::Buffer, usize)>,
    dematch_params_buf: Option<wgpu::Buffer>,
    crc_params_buf: Option<wgpu::Buffer>,
    in_f_buf: Option<wgpu::Buffer>,
    in_f_byte_cap: usize,
    crc_pass_buf: Option<wgpu::Buffer>,
    crc_pass_staging: Option<wgpu::Buffer>,
    crc_pass_cap: usize,
    oai_out_buf: Option<wgpu::Buffer>,
    oai_out_staging: Option<wgpu::Buffer>,
    oai_out_word_cap: usize,
}

/// Persistent GPU compute pipelines compiled once at startup.
pub struct GpuMimoEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub info: GpuInfo,
    gram_pipeline: wgpu::ComputePipeline,
    rhs_pipeline: wgpu::ComputePipeline,
    rhs_slot_pipeline: wgpu::ComputePipeline,
    eig_fast32_pipeline: wgpu::ComputePipeline,
    eig_lds_pipeline: wgpu::ComputePipeline,
    eig_pipeline: wgpu::ComputePipeline,
    lanczos_pipeline: wgpu::ComputePipeline,
    mmse_pipeline: wgpu::ComputePipeline,
    mmse_cg_pipeline: wgpu::ComputePipeline,
    vamp_ml_pipeline: wgpu::ComputePipeline,
    cg_vamp_ml_pipeline: wgpu::ComputePipeline,
    slot_vamp_fast32_pipeline: wgpu::ComputePipeline,
    slot_mmse_fast32_pipeline: wgpu::ComputePipeline,
    slot_vamp_pipeline: wgpu::ComputePipeline,
    slot_mmse_pipeline: wgpu::ComputePipeline,
    ep_fast32_pipeline: wgpu::ComputePipeline,
    ep_fast32_sg_pipeline: Option<wgpu::ComputePipeline>,
    ep_pipeline: wgpu::ComputePipeline,
    has_wave32_subgroups: bool,
    ep_jit_cache: Mutex<EpJitCache>,
    ldpc_fast640_pipeline: wgpu::ComputePipeline,
    ldpc_lds_pipeline: wgpu::ComputePipeline,
    ldpc_global_pipeline: wgpu::ComputePipeline,
    ldpc_qc_z32_pipeline: wgpu::ComputePipeline,
    ldpc_qc_z128_pipeline: wgpu::ComputePipeline,
    ldpc_qc_z256_pipeline: wgpu::ComputePipeline,
    ldpc_qc_pk2_z32_pipeline: Option<wgpu::ComputePipeline>,
    ldpc_qc_pk2_z96_pipeline: Option<wgpu::ComputePipeline>,
    ldpc_qc_pk2_z192_pipeline: Option<wgpu::ComputePipeline>,
    ldpc_qc_pk2_z256_pipeline: Option<wgpu::ComputePipeline>,
    ldpc_qc_f16_z384_pipeline: Option<wgpu::ComputePipeline>,
    chest_ls_pipeline: wgpu::ComputePipeline,
    chest_interp_pipeline: wgpu::ComputePipeline,
    deinterleave_pipeline: wgpu::ComputePipeline,
    nr_harq_dematch_pipeline: wgpu::ComputePipeline,
    nr_crc_check_pipeline: wgpu::ComputePipeline,
    timestamp_query_set: Option<wgpu::QuerySet>,
    timestamp_resolve_buf: Option<wgpu::Buffer>,
    timestamp_staging_buf: Option<wgpu::Buffer>,
    timestamp_period_ns: f32,
    ldpc_cache: Mutex<LdpcBufferCache>,
    nr_qc_cache: Mutex<NrQcBufferCache>,
    harq_cache: Mutex<HarqBufferCache>,
}

impl GpuMimoEngine {
    /// Initialize the best available high-performance GPU (Vulkan / DX12 / Metal).
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .context("Failed to find a Vulkan/DX12/Metal GPU adapter")?;

        let adapter_info = adapter.get_info();
        let adapter_limits = adapter.limits();

        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: adapter_limits
                .max_storage_buffer_binding_size
                .min(1024 * 1024 * 1024),
            max_buffer_size: adapter_limits.max_buffer_size.min(1024 * 1024 * 1024),
            max_compute_workgroup_storage_size: adapter_limits.max_compute_workgroup_storage_size,
            max_compute_workgroup_size_x: adapter_limits.max_compute_workgroup_size_x,
            max_compute_invocations_per_workgroup: adapter_limits
                .max_compute_invocations_per_workgroup,
            max_storage_buffers_per_shader_stage: adapter_limits
                .max_storage_buffers_per_shader_stage
                .max(8),
            ..Default::default()
        };

        let adapter_feats = adapter.features();
        let has_shader_f16 = adapter_feats.contains(wgpu::Features::SHADER_F16);
        let has_subgroups = adapter_feats.contains(wgpu::Features::SUBGROUP);
        let has_timestamp_query = adapter_feats.contains(wgpu::Features::TIMESTAMP_QUERY);
        let has_mappable_primary_buffers =
            adapter_feats.contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        let mut required_features = wgpu::Features::empty();
        if has_shader_f16 {
            required_features |= wgpu::Features::SHADER_F16;
        }
        if has_subgroups {
            required_features |= wgpu::Features::SUBGROUP;
        }
        if has_timestamp_query {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
            if adapter_feats.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS) {
                required_features |= wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
            }
        }
        if has_mappable_primary_buffers {
            required_features |= wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
        }

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vamp-mimo-gpu-device"),
                required_features,
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
            .context("Failed to request GPU device")?;

        let gram_shader = compile_wgsl(
            &device,
            "gram_rhs.wgsl",
            include_str!("../shaders/gram_rhs.wgsl"),
        )
        .await?;
        let eig_fast32_shader = compile_wgsl(
            &device,
            "sym_eig_fast32.wgsl",
            include_str!("../shaders/sym_eig_fast32.wgsl"),
        )
        .await?;
        let eig_lds_shader = compile_wgsl(
            &device,
            "sym_eig_lds.wgsl",
            include_str!("../shaders/sym_eig_lds.wgsl"),
        )
        .await?;
        let eig_shader = compile_wgsl(
            &device,
            "sym_eig.wgsl",
            include_str!("../shaders/sym_eig.wgsl"),
        )
        .await?;
        let lanczos_shader = compile_wgsl(
            &device,
            "lanczos_trace.wgsl",
            include_str!("../shaders/lanczos_trace.wgsl"),
        )
        .await?;
        let mmse_shader = compile_wgsl(
            &device,
            "mmse_gpu.wgsl",
            include_str!("../shaders/mmse_gpu.wgsl"),
        )
        .await?;
        let vamp_shader = compile_wgsl(
            &device,
            "vamp_ml_gpu.wgsl",
            include_str!("../shaders/vamp_ml_gpu.wgsl"),
        )
        .await?;
        let cg_vamp_shader = compile_wgsl(
            &device,
            "cg_vamp_ml_gpu.wgsl",
            include_str!("../shaders/cg_vamp_ml_gpu.wgsl"),
        )
        .await?;
        let slot_vamp_fast32_shader = compile_wgsl(
            &device,
            "slot_vamp_fast32.wgsl",
            include_str!("../shaders/slot_vamp_fast32.wgsl"),
        )
        .await?;
        let slot_vamp_shader = compile_wgsl(
            &device,
            "slot_vamp_gpu.wgsl",
            include_str!("../shaders/slot_vamp_gpu.wgsl"),
        )
        .await?;
        let ep_fast32_shader = compile_wgsl(
            &device,
            "ep_fast32.wgsl",
            include_str!("../shaders/ep_fast32.wgsl"),
        )
        .await?;
        let ep_shader = compile_wgsl(
            &device,
            "ep_gpu.wgsl",
            include_str!("../shaders/ep_gpu.wgsl"),
        )
        .await?;
        let ldpc_fast640_shader = compile_wgsl(
            &device,
            "ldpc_bp_fast640.wgsl",
            include_str!("../shaders/ldpc_bp_fast640.wgsl"),
        )
        .await?;
        let ldpc_shader = compile_wgsl(
            &device,
            "ldpc_bp_gpu.wgsl",
            include_str!("../shaders/ldpc_bp_gpu.wgsl"),
        )
        .await?;
        let ldpc_qc_src = include_str!("../shaders/ldpc_qc_layered.wgsl");
        let ldpc_qc_z32_src = ldpc_qc_src
            .replace("const WG_SIZE: u32 = 192u;", "const WG_SIZE: u32 = 32u;")
            .replace(
                "const POST_CAP: u32 = 6656u;",
                "const POST_CAP: u32 = 832u;",
            );
        let ldpc_qc_z128_src = ldpc_qc_src
            .replace("const WG_SIZE: u32 = 192u;", "const WG_SIZE: u32 = 128u;")
            .replace(
                "const POST_CAP: u32 = 6656u;",
                "const POST_CAP: u32 = 3328u;",
            );
        let ldpc_qc_z32_shader =
            compile_wgsl(&device, "ldpc_qc_layered_z32.wgsl", &ldpc_qc_z32_src).await?;
        let ldpc_qc_z128_shader =
            compile_wgsl(&device, "ldpc_qc_layered_z128.wgsl", &ldpc_qc_z128_src).await?;
        let ldpc_qc_z256_shader =
            compile_wgsl(&device, "ldpc_qc_layered_z256.wgsl", ldpc_qc_src).await?;
        let (
            ldpc_qc_pk2_z32_pipeline,
            ldpc_qc_pk2_z96_pipeline,
            ldpc_qc_pk2_z192_pipeline,
            ldpc_qc_pk2_z256_pipeline,
            ldpc_qc_f16_z384_pipeline,
        ) = if has_shader_f16 {
            let pk2_src = include_str!("../shaders/ldpc_qc_layered_pk2.wgsl");
            let spec = |wg: u32, post: u32| -> String {
                pk2_src
                    .replace(
                        "const WG_SIZE: u32 = 192u;",
                        &format!("const WG_SIZE: u32 = {wg}u;"),
                    )
                    .replace(
                        "const POST_CAP: u32 = 4992u;",
                        &format!("const POST_CAP: u32 = {post}u;"),
                    )
            };
            let s_z32 = compile_wgsl(&device, "ldpc_qc_pk2_z32.wgsl", &spec(32, 832)).await?;
            let s_z96 = compile_wgsl(&device, "ldpc_qc_pk2_z96.wgsl", &spec(96, 2496)).await?;
            let s_z192 = compile_wgsl(&device, "ldpc_qc_pk2_z192.wgsl", pk2_src).await?;
            let s_z256 = compile_wgsl(&device, "ldpc_qc_pk2_z256.wgsl", &spec(192, 6656)).await?;
            let s_z384 = compile_wgsl(
                &device,
                "ldpc_qc_f16_z384.wgsl",
                include_str!("../shaders/ldpc_qc_layered_f16.wgsl"),
            )
            .await?;
            let mk = |label: &str, m: &wgpu::ShaderModule, entry: &str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: None,
                    module: m,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                })
            };
            (
                Some(mk("ldpc_qc_pk2_z32", &s_z32, "ldpc_qc_layered_pk2")),
                Some(mk("ldpc_qc_pk2_z96", &s_z96, "ldpc_qc_layered_pk2")),
                Some(mk("ldpc_qc_pk2_z192", &s_z192, "ldpc_qc_layered_pk2")),
                Some(mk("ldpc_qc_pk2_z256", &s_z256, "ldpc_qc_layered_pk2")),
                Some(mk("ldpc_qc_f16_z384", &s_z384, "ldpc_qc_layered_f16")),
            )
        } else {
            (None, None, None, None, None)
        };
        let chest_shader = compile_wgsl(
            &device,
            "ofdm_chest_gpu.wgsl",
            include_str!("../shaders/ofdm_chest_gpu.wgsl"),
        )
        .await?;
        let deinterleave_shader = compile_wgsl(
            &device,
            "ofdm_deinterleave.wgsl",
            include_str!("../shaders/ofdm_deinterleave.wgsl"),
        )
        .await?;
        let nr_harq_dematch_shader = compile_wgsl(
            &device,
            "nr_harq_dematch.wgsl",
            include_str!("../shaders/nr_harq_dematch.wgsl"),
        )
        .await?;
        let nr_crc_check_shader = compile_wgsl(
            &device,
            "nr_crc_check.wgsl",
            include_str!("../shaders/nr_crc_check.wgsl"),
        )
        .await?;

        let mk_pipe = |label: &str, module: &wgpu::ShaderModule, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let gram_pipeline = mk_pipe("compute_gram", &gram_shader, "compute_gram");
        let rhs_pipeline = mk_pipe("compute_rhs", &gram_shader, "compute_rhs");
        let rhs_slot_pipeline = mk_pipe("compute_rhs_slot", &gram_shader, "compute_rhs_slot");
        let eig_fast32_pipeline = mk_pipe(
            "jacobi_eigen_fast32",
            &eig_fast32_shader,
            "jacobi_eigen_fast32",
        );
        let eig_lds_pipeline = mk_pipe("jacobi_eigen_lds", &eig_lds_shader, "jacobi_eigen_lds");
        let eig_pipeline = mk_pipe("jacobi_eigen", &eig_shader, "jacobi_eigen");
        let lanczos_pipeline = mk_pipe(
            "compute_lanczos_trace",
            &lanczos_shader,
            "compute_lanczos_trace",
        );
        let mmse_pipeline = mk_pipe("mmse_detect", &mmse_shader, "mmse_detect");
        let mmse_cg_pipeline = mk_pipe("mmse_cg_detect", &cg_vamp_shader, "mmse_cg_detect");
        let vamp_ml_pipeline = mk_pipe("vamp_ml_detect", &vamp_shader, "vamp_ml_detect");
        let cg_vamp_ml_pipeline =
            mk_pipe("cg_vamp_ml_detect", &cg_vamp_shader, "cg_vamp_ml_detect");
        let slot_vamp_fast32_pipeline = mk_pipe(
            "slot_vamp_fast32",
            &slot_vamp_fast32_shader,
            "slot_vamp_fast32",
        );
        let slot_mmse_fast32_pipeline = mk_pipe(
            "slot_mmse_fast32",
            &slot_vamp_fast32_shader,
            "slot_mmse_fast32",
        );
        let slot_vamp_pipeline = mk_pipe("slot_vamp_detect", &slot_vamp_shader, "slot_vamp_detect");
        let slot_mmse_pipeline = mk_pipe("slot_mmse_detect", &slot_vamp_shader, "slot_mmse_detect");
        let ep_fast32_pipeline = mk_pipe("ep_detect_fast32", &ep_fast32_shader, "ep_detect_fast32");
        let ep_pipeline = mk_pipe("ep_detect", &ep_shader, "ep_detect");
        let has_wave32_subgroups = has_subgroups && adapter_info.subgroup_min_size >= 32;
        let ep_fast32_sg_pipeline = if has_wave32_subgroups {
            let s = compile_wgsl(
                &device,
                "ep_fast32_sg.wgsl",
                include_str!("../shaders/ep_fast32_sg.wgsl"),
            )
            .await?;
            Some(mk_pipe("ep_detect_fast32_sg", &s, "ep_detect_fast32_sg"))
        } else {
            None
        };
        let ldpc_fast640_pipeline =
            mk_pipe("ldpc_bp_fast640", &ldpc_fast640_shader, "ldpc_bp_fast640");
        let ldpc_lds_pipeline = mk_pipe("ldpc_bp_lds", &ldpc_shader, "ldpc_bp_lds");
        let ldpc_global_pipeline = mk_pipe("ldpc_bp_global", &ldpc_shader, "ldpc_bp_global");
        let ldpc_qc_z32_pipeline = mk_pipe(
            "ldpc_qc_layered_z32",
            &ldpc_qc_z32_shader,
            "ldpc_qc_layered",
        );
        let ldpc_qc_z128_pipeline = mk_pipe(
            "ldpc_qc_layered_z128",
            &ldpc_qc_z128_shader,
            "ldpc_qc_layered",
        );
        let ldpc_qc_z256_pipeline = mk_pipe(
            "ldpc_qc_layered_z256",
            &ldpc_qc_z256_shader,
            "ldpc_qc_layered",
        );
        let chest_ls_pipeline = mk_pipe("ofdm_chest_ls", &chest_shader, "ofdm_chest_ls");
        let chest_interp_pipeline =
            mk_pipe("ofdm_chest_interp", &chest_shader, "ofdm_chest_interp");
        let deinterleave_pipeline = mk_pipe(
            "deinterleave_ofdm_llrs",
            &deinterleave_shader,
            "deinterleave_ofdm_llrs",
        );
        let nr_harq_dematch_pipeline = mk_pipe(
            "nr_harq_dematch_combine",
            &nr_harq_dematch_shader,
            "nr_harq_dematch_combine",
        );
        let nr_crc_check_pipeline = mk_pipe(
            "nr_crc_verify_and_pack",
            &nr_crc_check_shader,
            "nr_crc_verify_and_pack",
        );

        let info = GpuInfo {
            name: adapter_info.name,
            backend: format!("{:?}", adapter_info.backend),
            device_type: format!("{:?}", adapter_info.device_type),
            max_storage_binding_mb: limits.max_storage_buffer_binding_size / (1024 * 1024),
            max_workgroup_storage_kb: limits.max_compute_workgroup_storage_size / 1024,
            max_workgroup_size_x: limits
                .max_compute_workgroup_size_x
                .min(limits.max_compute_invocations_per_workgroup),
            has_shader_f16,
            has_subgroups,
            has_timestamp_query,
            has_mappable_primary_buffers,
        };

        let (
            timestamp_query_set,
            timestamp_resolve_buf,
            timestamp_staging_buf,
            timestamp_period_ns,
        ) = if has_timestamp_query {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("gpu-ts-queries"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            });
            let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gpu-ts-resolve"),
                size: 16,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gpu-ts-staging"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let period = queue.get_timestamp_period();
            (Some(qs), Some(resolve_buf), Some(staging_buf), period)
        } else {
            (None, None, None, 1.0)
        };

        Ok(Self {
            device,
            queue,
            info,
            gram_pipeline,
            rhs_pipeline,
            rhs_slot_pipeline,
            eig_fast32_pipeline,
            eig_lds_pipeline,
            eig_pipeline,
            lanczos_pipeline,
            mmse_pipeline,
            mmse_cg_pipeline,
            vamp_ml_pipeline,
            cg_vamp_ml_pipeline,
            slot_vamp_fast32_pipeline,
            slot_mmse_fast32_pipeline,
            slot_vamp_pipeline,
            slot_mmse_pipeline,
            ep_fast32_pipeline,
            ep_fast32_sg_pipeline,
            ep_pipeline,
            has_wave32_subgroups,
            ep_jit_cache: Mutex::new(EpJitCache::default()),
            ldpc_fast640_pipeline,
            ldpc_lds_pipeline,
            ldpc_global_pipeline,
            ldpc_qc_z32_pipeline,
            ldpc_qc_z128_pipeline,
            ldpc_qc_z256_pipeline,
            ldpc_qc_pk2_z32_pipeline,
            ldpc_qc_pk2_z96_pipeline,
            ldpc_qc_pk2_z192_pipeline,
            ldpc_qc_pk2_z256_pipeline,
            ldpc_qc_f16_z384_pipeline,
            chest_ls_pipeline,
            chest_interp_pipeline,
            deinterleave_pipeline,
            nr_harq_dematch_pipeline,
            nr_crc_check_pipeline,
            timestamp_query_set,
            timestamp_resolve_buf,
            timestamp_staging_buf,
            timestamp_period_ns,
            ldpc_cache: Mutex::new(LdpcBufferCache::default()),
            nr_qc_cache: Mutex::new(NrQcBufferCache::default()),
            harq_cache: Mutex::new(HarqBufferCache::default()),
        })
    }

    fn ep_pipeline_and_wg(
        &self,
        n: usize,
        num_symbols: usize,
        syms_per_channel: usize,
    ) -> Result<(wgpu::ComputePipeline, u32)> {
        let mode = std::env::var("VAMP_EP_MODE").unwrap_or_default();
        let allow_jit = mode.is_empty() || mode == "jit";
        let allow_sg = mode != "base";
        if allow_jit && self.has_wave32_subgroups && matches!(n, 16 | 32 | 64) {
            let mut cache = self.ep_jit_cache.lock().unwrap();
            let slot = match n {
                16 => &mut cache.n16,
                32 => &mut cache.n32,
                64 => &mut cache.n64,
                _ => unreachable!(),
            };
            if slot.is_none() {
                let (label, entry, src) = match n {
                    16 => (
                        "ep_detect_jit16",
                        "ep_detect_jit16",
                        crate::ep_jit::gen_ep_jit_n16(),
                    ),
                    32 => (
                        "ep_detect_jit32",
                        "ep_detect_jit32",
                        crate::ep_jit::gen_ep_jit_n32(),
                    ),
                    64 => (
                        "ep_detect_jit64",
                        "ep_detect_jit64",
                        crate::ep_jit::gen_ep_jit_n64(),
                    ),
                    _ => unreachable!(),
                };
                let module = pollster::block_on(compile_wgsl(&self.device, label, &src))?;
                let pipe = self
                    .device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(label),
                        layout: None,
                        module: &module,
                        entry_point: Some(entry),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    });
                *slot = Some(pipe);
            }
            let pipe = slot.as_ref().unwrap().clone();
            let wg = crate::ep_jit::ep_jit_workgroup_count(n, num_symbols, syms_per_channel);
            return Ok((pipe, wg));
        }
        if n <= 32 {
            if allow_sg && let Some(p) = &self.ep_fast32_sg_pipeline {
                return Ok((p.clone(), num_symbols as u32));
            }
            Ok((self.ep_fast32_pipeline.clone(), num_symbols as u32))
        } else {
            Ok((self.ep_pipeline.clone(), num_symbols as u32))
        }
    }

    fn sync(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .context("GPU poll failed")?;
        Ok(())
    }

    /// Low-latency spin-poll until `done` reaches `target` (falls back to OS wait after 2 ms).
    fn poll_until_ready(&self, done: &std::sync::atomic::AtomicU8, target: u8) -> Result<()> {
        use std::sync::atomic::Ordering;
        let spin_deadline = Instant::now() + Duration::from_millis(2);
        while done.load(Ordering::Acquire) < target {
            let _ = self.device.poll(wgpu::PollType::Poll);
            if done.load(Ordering::Acquire) >= target {
                return Ok(());
            }
            if Instant::now() >= spin_deadline {
                self.sync()?;
                break;
            }
            std::hint::spin_loop();
        }
        Ok(())
    }

    fn readback_vec<T: Pod>(&self, src: &wgpu::Buffer, count: usize) -> Result<Vec<T>> {
        let byte_len = (count * std::mem::size_of::<T>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback-staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback-copy"),
            });
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
        self.queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.sync()?;
        rx.recv()
            .context("Readback channel closed")?
            .context("Buffer map_async failed")?;

        let data = slice
            .get_mapped_range()
            .context("Failed to read mapped GPU buffer")?;
        let out: Vec<T> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }

    fn readback_pair<T1: Pod, T2: Pod>(
        &self,
        src1: &wgpu::Buffer,
        count1: usize,
        src2: &wgpu::Buffer,
        count2: usize,
    ) -> Result<(Vec<T1>, Vec<T2>)> {
        let len1 = (count1 * std::mem::size_of::<T1>()) as u64;
        let len2 = (count2 * std::mem::size_of::<T2>()) as u64;
        let st1 = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback-pair-1"),
            size: len1,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let st2 = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback-pair-2"),
            size: len2,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback-pair-copy"),
            });
        enc.copy_buffer_to_buffer(src1, 0, &st1, 0, len1);
        enc.copy_buffer_to_buffer(src2, 0, &st2, 0, len2);
        self.queue.submit(Some(enc.finish()));

        let s1 = st1.slice(..);
        let s2 = st2.slice(..);
        let (tx1, rx1) = std::sync::mpsc::channel();
        let (tx2, rx2) = std::sync::mpsc::channel();
        s1.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx1.send(r);
        });
        s2.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx2.send(r);
        });
        self.sync()?;
        rx1.recv()
            .context("Readback pair 1 closed")?
            .context("Readback pair 1 map failed")?;
        rx2.recv()
            .context("Readback pair 2 closed")?
            .context("Readback pair 2 map failed")?;

        let d1 = s1.get_mapped_range().context("Failed to map pair 1")?;
        let out1: Vec<T1> = bytemuck::cast_slice(&d1).to_vec();
        drop(d1);
        st1.unmap();

        let d2 = s2.get_mapped_range().context("Failed to map pair 2")?;
        let out2: Vec<T2> = bytemuck::cast_slice(&d2).to_vec();
        drop(d2);
        st2.unmap();

        Ok((out1, out2))
    }

    fn make_eig_pipeline_and_bg(
        &self,
        n: usize,
        eig_params: &wgpu::Buffer,
        g_buf: &wgpu::Buffer,
        a_work_buf: &wgpu::Buffer,
        v_buf: &wgpu::Buffer,
        lam_buf: &wgpu::Buffer,
    ) -> (&wgpu::ComputePipeline, wgpu::BindGroup) {
        if n <= 64 {
            let pipe = if n <= 32 {
                &self.eig_fast32_pipeline
            } else {
                &self.eig_lds_pipeline
            };
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("eig_all_lds_bg"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: eig_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: g_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: v_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: lam_buf.as_entire_binding(),
                    },
                ],
            });
            (pipe, bg)
        } else {
            let pipe = &self.eig_pipeline;
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("eig_bg"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: eig_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: g_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: a_work_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: v_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: lam_buf.as_entire_binding(),
                    },
                ],
            });
            (pipe, bg)
        }
    }

    /// Run Gram + Cyclic Jacobi Eigensolver on GPU and return `(G, V, lam)` for
    /// accuracy verification against the CPU f64 reference.
    pub fn debug_eigen_batch(
        &self,
        a_mats: &[f32],
        m: usize,
        n: usize,
        num_channels: usize,
        max_sweeps: u32,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        ensure!(
            (2..=128).contains(&n) && n.is_multiple_of(2),
            "n must be even in 2..=128"
        );
        ensure!(a_mats.len() == num_channels * m * n);

        let a_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("a_mats"),
                contents: bytemuck::cast_slice(a_mats),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let y_dummy = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("y_dummy"),
                contents: bytemuck::cast_slice(&[0.0_f32; 4]),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let g_bytes = (num_channels * n * n * 4) as u64;
        let g_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("g_mats"),
            size: g_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let a_work_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("a_work"),
            size: g_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let v_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("v_mats"),
            size: g_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let lam_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lam_vecs"),
            size: (num_channels * n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let b_dummy = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("b_dummy"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let ynorm_dummy = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ynorm_dummy"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let gram_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gram_params"),
                contents: bytemuck::bytes_of(&GramParams {
                    m: m as u32,
                    n: n as u32,
                    num_channels: num_channels as u32,
                    num_symbols: 0,
                    syms_per_channel: 1,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let eig_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("eig_params"),
                contents: bytemuck::bytes_of(&EigParams {
                    n: n as u32,
                    num_channels: num_channels as u32,
                    max_sweeps,
                    _pad0: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let gram_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gram_bg"),
            layout: &self.gram_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gram_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: g_buf.as_entire_binding(),
                },
            ],
        });
        let _ = (&y_dummy, &b_dummy, &ynorm_dummy);
        let (eig_pipe, eig_bg) =
            self.make_eig_pipeline_and_bg(n, &eig_params, &g_buf, &a_work_buf, &v_buf, &lam_buf);

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("debug-eigen"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.gram_pipeline);
            pass.set_bind_group(0, &gram_bg, &[]);
            pass.dispatch_workgroups(num_channels as u32, 1, 1);

            pass.set_pipeline(eig_pipe);
            pass.set_bind_group(0, &eig_bg, &[]);
            pass.dispatch_workgroups(num_channels as u32, 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
        self.sync()?;

        let g = self.readback_vec::<f32>(&g_buf, num_channels * n * n)?;
        let v = self.readback_vec::<f32>(&v_buf, num_channels * n * n)?;
        let lam = self.readback_vec::<f32>(&lam_buf, num_channels * n)?;
        Ok((g, v, lam))
    }

    /// Run BOTH GPU MMSE and GPU VAMP+Local-ML+Soft-LLR on the exact same
    /// uploaded channel & symbol batch (reusing `G, V, lam, b, y_norm_sq`).
    ///
    /// - `a_mats`: `[num_channels, m, n]` f32 row-major real-equivalent channels
    /// - `y_vecs`: `[num_symbols, m]` f32 received vectors (`num_symbols == num_channels * syms_per_channel`)
    #[allow(clippy::too_many_arguments)]
    pub fn run_batch_both(
        &self,
        a_mats: &[f32],
        y_vecs: &[f32],
        m: usize,
        n: usize,
        num_channels: usize,
        syms_per_channel: usize,
        sigma_w2: f32,
        constellation: Constellation,
        subcube_k: u32,
        warmup: bool,
    ) -> Result<(GpuBatchOutput, GpuBatchOutput)> {
        let num_symbols = num_channels * syms_per_channel;
        ensure!(
            (2..=128).contains(&n) && n.is_multiple_of(2),
            "n must be even in 2..=128"
        );
        ensure!(
            num_symbols <= 65_535 && num_channels <= 65_535,
            "batch exceeds 65,535 workgroups per dispatch"
        );
        ensure!(a_mats.len() == num_channels * m * n);
        ensure!(y_vecs.len() == num_symbols * m);

        let bpr = constellation.bits_per_real();
        let total_bits = num_symbols * n * bpr;

        // Upload inputs once
        let a_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("a_mats"),
                contents: bytemuck::cast_slice(a_mats),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let y_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("y_vecs"),
                contents: bytemuck::cast_slice(y_vecs),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let g_bytes = (num_channels * n * n * 4) as u64;
        let g_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("g_mats"),
            size: g_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let a_work_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("a_work"),
            size: g_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let v_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("v_mats"),
            size: g_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let lam_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lam_vecs"),
            size: (num_channels * n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let b_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("b_vecs"),
            size: (num_symbols * n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let ynorm_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("y_norms"),
            size: (num_symbols * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let out_bytes = (total_bits * 4) as u64;
        let mmse_bits_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mmse_bits"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mmse_llrs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mmse_llrs"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let vamp_bits_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vamp_bits"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let vamp_llrs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vamp_llrs"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let gram_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gram_params"),
                contents: bytemuck::bytes_of(&GramParams {
                    m: m as u32,
                    n: n as u32,
                    num_channels: num_channels as u32,
                    num_symbols: num_symbols as u32,
                    syms_per_channel: syms_per_channel as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let eig_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("eig_params"),
                contents: bytemuck::bytes_of(&EigParams {
                    n: n as u32,
                    num_channels: num_channels as u32,
                    max_sweeps: 8,
                    _pad0: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let det_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("det_params"),
                contents: bytemuck::bytes_of(&DetectParams {
                    m: m as u32,
                    n: n as u32,
                    num_symbols: num_symbols as u32,
                    syms_per_channel: syms_per_channel as u32,
                    constellation_id: constellation.gpu_id(),
                    subcube_k: subcube_k.min(10),
                    sigma_w2,
                    _pad0: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        // Bind groups (auto-layout binds only referenced bindings per entry point)
        let gram_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gram_bg"),
            layout: &self.gram_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gram_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: g_buf.as_entire_binding(),
                },
            ],
        });
        let rhs_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rhs_bg"),
            layout: &self.rhs_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gram_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ynorm_buf.as_entire_binding(),
                },
            ],
        });
        let (eig_pipe, eig_bg) =
            self.make_eig_pipeline_and_bg(n, &eig_params, &g_buf, &a_work_buf, &v_buf, &lam_buf);
        let mmse_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mmse_bg"),
            layout: &self.mmse_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: det_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: v_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: mmse_bits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: mmse_llrs_buf.as_entire_binding(),
                },
            ],
        });
        let vamp_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vamp_bg"),
            layout: &self.vamp_ml_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: det_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: g_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: lam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ynorm_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: vamp_bits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: vamp_llrs_buf.as_entire_binding(),
                },
            ],
        });

        let dispatch_precompute = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("precompute-pass"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.gram_pipeline);
                pass.set_bind_group(0, &gram_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);

                pass.set_pipeline(eig_pipe);
                pass.set_bind_group(0, &eig_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let dispatch_mmse = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("mmse-pass"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.rhs_pipeline);
                pass.set_bind_group(0, &rhs_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);

                pass.set_pipeline(&self.mmse_pipeline);
                pass.set_bind_group(0, &mmse_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let dispatch_vamp = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("vamp-pass"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.rhs_pipeline);
                pass.set_bind_group(0, &rhs_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);

                pass.set_pipeline(&self.vamp_ml_pipeline);
                pass.set_bind_group(0, &vamp_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        if warmup {
            let _ = dispatch_precompute()?;
            let _ = dispatch_mmse()?;
            let _ = dispatch_vamp()?;
        }

        let precompute_time = dispatch_precompute()?;
        let mmse_time = dispatch_mmse()?;
        let vamp_time = dispatch_vamp()?;

        let tr0 = Instant::now();
        let mmse_bits_u32 = self.readback_vec::<u32>(&mmse_bits_buf, total_bits)?;
        let mmse_llrs = self.readback_vec::<f32>(&mmse_llrs_buf, total_bits)?;
        let mmse_rb = tr0.elapsed();

        let tr1 = Instant::now();
        let vamp_bits_u32 = self.readback_vec::<u32>(&vamp_bits_buf, total_bits)?;
        let vamp_llrs = self.readback_vec::<f32>(&vamp_llrs_buf, total_bits)?;
        let vamp_rb = tr1.elapsed();

        let mmse_out = GpuBatchOutput {
            bits: mmse_bits_u32.into_iter().map(|b| (b & 1) as u8).collect(),
            llrs: mmse_llrs,
            precompute_time,
            detect_time: mmse_time,
            readback_time: mmse_rb,
        };
        let vamp_out = GpuBatchOutput {
            bits: vamp_bits_u32.into_iter().map(|b| (b & 1) as u8).collect(),
            llrs: vamp_llrs,
            precompute_time,
            detect_time: vamp_time,
            readback_time: vamp_rb,
        };
        Ok((mmse_out, vamp_out))
    }

    /// Run matrix-free GPU CG-MMSE and GPU Lanczos-PCG-VAMP+Local-ML+Soft-LLR
    /// on the exact same batch. Zero O(N^3) eigendecomposition; supports ANY
    /// real dimension `n` in `2..=256` (up to 128x128 complex MIMO) and 256-QAM.
    #[allow(clippy::too_many_arguments)]
    pub fn run_batch_cg_both(
        &self,
        a_mats: &[f32],
        y_vecs: &[f32],
        m: usize,
        n: usize,
        num_channels: usize,
        syms_per_channel: usize,
        sigma_w2: f32,
        constellation: Constellation,
        subcube_k: u32,
        warmup: bool,
    ) -> Result<(GpuBatchOutput, GpuBatchOutput)> {
        let num_symbols = num_channels * syms_per_channel;
        ensure!((2..=256).contains(&n), "n must be in 2..=256");
        ensure!(
            num_symbols <= 65_535 && num_channels <= 65_535,
            "batch exceeds 65,535 workgroups per dispatch"
        );
        ensure!(a_mats.len() == num_channels * m * n);
        ensure!(y_vecs.len() == num_symbols * m);

        let bpr = constellation.bits_per_real();
        let total_bits = num_symbols * n * bpr;

        let a_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cg_a_mats"),
                contents: bytemuck::cast_slice(a_mats),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let y_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cg_y_vecs"),
                contents: bytemuck::cast_slice(y_vecs),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let g_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cg_g_mats"),
            size: (num_channels * n * n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let lanczos_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cg_lanczos"),
            size: (num_channels * 224 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let b_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cg_b_vecs"),
            size: (num_symbols * n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let ynorm_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cg_y_norms"),
            size: (num_symbols * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let out_bytes = (total_bits * 4) as u64;
        let mmse_bits_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cg_mmse_bits"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mmse_llrs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cg_mmse_llrs"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let vamp_bits_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cg_vamp_bits"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let vamp_llrs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cg_vamp_llrs"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let gram_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cg_gram_params"),
                contents: bytemuck::bytes_of(&GramParams {
                    m: m as u32,
                    n: n as u32,
                    num_channels: num_channels as u32,
                    num_symbols: num_symbols as u32,
                    syms_per_channel: syms_per_channel as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let lanczos_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cg_lanczos_params"),
                contents: bytemuck::bytes_of(&LanczosParams {
                    n: n as u32,
                    num_channels: num_channels as u32,
                    _pad0: 0,
                    _pad1: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let det_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cg_det_params"),
                contents: bytemuck::bytes_of(&DetectParams {
                    m: m as u32,
                    n: n as u32,
                    num_symbols: num_symbols as u32,
                    syms_per_channel: syms_per_channel as u32,
                    constellation_id: constellation.gpu_id(),
                    subcube_k: subcube_k.min(10),
                    sigma_w2,
                    _pad0: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let gram_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cg_gram_bg"),
            layout: &self.gram_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gram_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: g_buf.as_entire_binding(),
                },
            ],
        });
        let rhs_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cg_rhs_bg"),
            layout: &self.rhs_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gram_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ynorm_buf.as_entire_binding(),
                },
            ],
        });
        let lanczos_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cg_lanczos_bg"),
            layout: &self.lanczos_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: lanczos_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: g_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lanczos_buf.as_entire_binding(),
                },
            ],
        });
        let mmse_cg_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cg_mmse_bg"),
            layout: &self.mmse_cg_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: det_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: g_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lanczos_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: mmse_bits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: mmse_llrs_buf.as_entire_binding(),
                },
            ],
        });
        let cg_vamp_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cg_vamp_bg"),
            layout: &self.cg_vamp_ml_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: det_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: g_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lanczos_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ynorm_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: vamp_bits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: vamp_llrs_buf.as_entire_binding(),
                },
            ],
        });

        let dispatch_pre = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("cg-pre"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.gram_pipeline);
                pass.set_bind_group(0, &gram_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);

                pass.set_pipeline(&self.lanczos_pipeline);
                pass.set_bind_group(0, &lanczos_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let dispatch_mmse = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("cg-mmse"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.rhs_pipeline);
                pass.set_bind_group(0, &rhs_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);

                pass.set_pipeline(&self.mmse_cg_pipeline);
                pass.set_bind_group(0, &mmse_cg_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let dispatch_vamp = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("cg-vamp"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.rhs_pipeline);
                pass.set_bind_group(0, &rhs_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);

                pass.set_pipeline(&self.cg_vamp_ml_pipeline);
                pass.set_bind_group(0, &cg_vamp_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        if warmup {
            let _ = dispatch_pre()?;
            let _ = dispatch_mmse()?;
            let _ = dispatch_vamp()?;
        }

        let precompute_time = dispatch_pre()?;
        let mmse_time = dispatch_mmse()?;
        let vamp_time = dispatch_vamp()?;

        let tr0 = Instant::now();
        let mmse_bits_u32 = self.readback_vec::<u32>(&mmse_bits_buf, total_bits)?;
        let mmse_llrs = self.readback_vec::<f32>(&mmse_llrs_buf, total_bits)?;
        let mmse_rb = tr0.elapsed();

        let tr1 = Instant::now();
        let vamp_bits_u32 = self.readback_vec::<u32>(&vamp_bits_buf, total_bits)?;
        let vamp_llrs = self.readback_vec::<f32>(&vamp_llrs_buf, total_bits)?;
        let vamp_rb = tr1.elapsed();

        Ok((
            GpuBatchOutput {
                bits: mmse_bits_u32.into_iter().map(|b| (b & 1) as u8).collect(),
                llrs: mmse_llrs,
                precompute_time,
                detect_time: mmse_time,
                readback_time: mmse_rb,
            },
            GpuBatchOutput {
                bits: vamp_bits_u32.into_iter().map(|b| (b & 1) as u8).collect(),
                llrs: vamp_llrs,
                precompute_time,
                detect_time: vamp_time,
                readback_time: vamp_rb,
            },
        ))
    }

    /// Run a 4-way apples-to-apples GPU benchmark on the exact same uploaded channels
    /// and OFDM symbols (`even n <= 64`):
    ///   1. Slot-MMSE (channel-pinned 7-sym LDS-GEMM)
    ///   2. Slot-VAMP (channel-pinned 7-sym LDS-GEMM, plain VAMP without local-ML)
    ///   3. Eigen-VAMP + Local-ML (`subcube_k` ablation)
    ///   4. Cholesky-EP (Cespedes 2014, in-place LDS Cholesky, Gram-only precompute)
    #[allow(clippy::too_many_arguments)]
    pub fn run_compare4_batch(
        &self,
        a_mats: &[f32],
        y_vecs: &[f32],
        m: usize,
        n: usize,
        num_channels: usize,
        syms_per_channel: usize,
        sigma_w2: f32,
        constellation: Constellation,
        vamp_iters: u32,
        subcube_k: u32,
        ep_iters: u32,
        ep_damping: f32,
        warmup: bool,
    ) -> Result<GpuCompare4Output> {
        let num_symbols = num_channels * syms_per_channel;
        ensure!(
            (2..=64).contains(&n) && n.is_multiple_of(2),
            "run_compare4_batch requires even n in 2..=64 (got {n})"
        );
        ensure!(
            num_symbols <= 65_535 && num_channels <= 65_535,
            "batch exceeds 65,535 workgroups (channels={num_channels}, symbols={num_symbols})"
        );
        ensure!(a_mats.len() == num_channels * m * n);
        ensure!(y_vecs.len() == num_symbols * m);

        let bpr = constellation.bits_per_real();
        let total_bits = num_symbols * n * bpr;

        let a_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("c4_a"),
                contents: bytemuck::cast_slice(a_mats),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let y_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("c4_y"),
                contents: bytemuck::cast_slice(y_vecs),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let g_bytes = (num_channels * n * n * 4) as u64;
        let g_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c4_g"),
            size: g_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let a_work_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c4_a_work"),
            size: if n <= 32 { 16 } else { g_bytes },
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let v_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c4_v"),
            size: g_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let lam_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c4_lam"),
            size: (num_channels * n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let b_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c4_b"),
            size: (num_symbols * n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let ynorm_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c4_ynorm"),
            size: (num_symbols * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        // Reuse one output pair across the 4 timed passes to cut VRAM footprint 4x.
        let out_bytes = (total_bits * 4) as u64;
        let out_bits_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c4_bits"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_llrs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c4_llrs"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let gram_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("c4_gp"),
                contents: bytemuck::bytes_of(&GramParams {
                    m: m as u32,
                    n: n as u32,
                    num_channels: num_channels as u32,
                    num_symbols: num_symbols as u32,
                    syms_per_channel: syms_per_channel as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let eig_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("c4_ep"),
                contents: bytemuck::bytes_of(&EigParams {
                    n: n as u32,
                    num_channels: num_channels as u32,
                    max_sweeps: 10,
                    _pad0: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let slot_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("c4_sp"),
                contents: bytemuck::bytes_of(&SlotParams {
                    m: m as u32,
                    n: n as u32,
                    num_channels: num_channels as u32,
                    syms_per_channel: syms_per_channel as u32,
                    constellation_id: constellation.gpu_id(),
                    max_iters: vamp_iters.max(1),
                    sigma_w2,
                    _pad0: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let det_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("c4_dp"),
                contents: bytemuck::bytes_of(&DetectParams {
                    m: m as u32,
                    n: n as u32,
                    num_symbols: num_symbols as u32,
                    syms_per_channel: syms_per_channel as u32,
                    constellation_id: constellation.gpu_id(),
                    subcube_k: subcube_k.min(10),
                    sigma_w2,
                    _pad0: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let ep_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("c4_epp"),
                contents: bytemuck::bytes_of(&EpParams {
                    m: m as u32,
                    n: n as u32,
                    num_symbols: num_symbols as u32,
                    syms_per_channel: syms_per_channel as u32,
                    constellation_id: constellation.gpu_id(),
                    ep_iters: ep_iters.max(1),
                    sigma_w2,
                    damping: ep_damping,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let gram_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("c4_gbg"),
            layout: &self.gram_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gram_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: g_buf.as_entire_binding(),
                },
            ],
        });
        let rhs_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("c4_rbg"),
            layout: &self.rhs_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gram_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ynorm_buf.as_entire_binding(),
                },
            ],
        });
        let rhs_slot_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("c4_rsbg"),
            layout: &self.rhs_slot_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gram_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b_buf.as_entire_binding(),
                },
            ],
        });
        let (eig_pipe, eig_bg) =
            self.make_eig_pipeline_and_bg(n, &eig_params, &g_buf, &a_work_buf, &v_buf, &lam_buf);
        let slot_mmse_pipe = if n <= 32 {
            &self.slot_mmse_fast32_pipeline
        } else {
            &self.slot_mmse_pipeline
        };
        let slot_vamp_pipe = if n <= 32 {
            &self.slot_vamp_fast32_pipeline
        } else {
            &self.slot_vamp_pipeline
        };
        let slot_mmse_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("c4_smbg"),
            layout: &slot_mmse_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: slot_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: v_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_bits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_llrs_buf.as_entire_binding(),
                },
            ],
        });
        let slot_vamp_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("c4_svbg"),
            layout: &slot_vamp_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: slot_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: v_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_bits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_llrs_buf.as_entire_binding(),
                },
            ],
        });
        let vamp_ml_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("c4_vmlbg"),
            layout: &self.vamp_ml_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: det_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: g_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: v_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: lam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: ynorm_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_bits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: out_llrs_buf.as_entire_binding(),
                },
            ],
        });
        let (ep_pipe, ep_wg) = self.ep_pipeline_and_wg(n, num_symbols, syms_per_channel)?;
        let ep_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("c4_epbg"),
            layout: &ep_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ep_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: g_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_bits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_llrs_buf.as_entire_binding(),
                },
            ],
        });

        let dispatch_gram = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("c4-gram"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.gram_pipeline);
                pass.set_bind_group(0, &gram_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let dispatch_eig = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("c4-eig"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(eig_pipe);
                pass.set_bind_group(0, &eig_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let dispatch_slot_mmse = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("c4-slot-mmse"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.rhs_slot_pipeline);
                pass.set_bind_group(0, &rhs_slot_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);

                pass.set_pipeline(slot_mmse_pipe);
                pass.set_bind_group(0, &slot_mmse_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let dispatch_slot_vamp = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("c4-slot-vamp"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.rhs_slot_pipeline);
                pass.set_bind_group(0, &rhs_slot_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);

                pass.set_pipeline(slot_vamp_pipe);
                pass.set_bind_group(0, &slot_vamp_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let dispatch_vamp_ml = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("c4-vamp-ml"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.rhs_pipeline);
                pass.set_bind_group(0, &rhs_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);

                pass.set_pipeline(&self.vamp_ml_pipeline);
                pass.set_bind_group(0, &vamp_ml_bg, &[]);
                pass.dispatch_workgroups(num_symbols as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let dispatch_ep = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("c4-ep"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.rhs_slot_pipeline);
                pass.set_bind_group(0, &rhs_slot_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);

                pass.set_pipeline(&ep_pipe);
                pass.set_bind_group(0, &ep_bg, &[]);
                pass.dispatch_workgroups(ep_wg, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let time_pass = |f: &dyn Fn() -> Result<Duration>| -> Result<Duration> {
            if !warmup {
                return f();
            }
            for _ in 0..3 {
                let _ = f()?;
            }
            let mut samples = [Duration::ZERO; 5];
            for s in &mut samples {
                *s = f()?;
            }
            samples.sort_unstable();
            Ok(samples[2]) // median of 5 after 3 warmups (eliminates WDDM/PowerPlay jitter)
        };

        let gram_time = time_pass(&dispatch_gram)?;
        let eig_time = time_pass(&dispatch_eig)?;
        let eigen_pre = gram_time + eig_time;

        let read_pair = |pre: Duration, det: Duration| -> Result<GpuBatchOutput> {
            let tr = Instant::now();
            let bits_u32 = self.readback_vec::<u32>(&out_bits_buf, total_bits)?;
            let llrs = self.readback_vec::<f32>(&out_llrs_buf, total_bits)?;
            Ok(GpuBatchOutput {
                bits: bits_u32.into_iter().map(|b| (b & 1) as u8).collect(),
                llrs,
                precompute_time: pre,
                detect_time: det,
                readback_time: tr.elapsed(),
            })
        };

        let mmse_det = time_pass(&dispatch_slot_mmse)?;
        let mmse = read_pair(eigen_pre, mmse_det)?;

        let sv_det = time_pass(&dispatch_slot_vamp)?;
        let slot_vamp = read_pair(eigen_pre, sv_det)?;

        let vml_det = time_pass(&dispatch_vamp_ml)?;
        let vamp_ml = read_pair(eigen_pre, vml_det)?;

        let ep_det = time_pass(&dispatch_ep)?;
        let ep = read_pair(gram_time, ep_det)?;

        Ok(GpuCompare4Output {
            mmse,
            slot_vamp,
            vamp_ml,
            ep,
        })
    }

    /// Production single-detector call (no MMSE baseline overhead) used by the C ABI / Python API.
    #[allow(clippy::too_many_arguments)]
    pub fn detect_batch(
        &self,
        a_mats: &[f32],
        y_vecs: &[f32],
        m: usize,
        n: usize,
        num_channels: usize,
        syms_per_channel: usize,
        sigma_w2: f32,
        constellation: Constellation,
        subcube_k: u32,
        backend: SolverBackend,
    ) -> Result<GpuBatchOutput> {
        match backend {
            SolverBackend::SlotVamp => {
                let num_symbols = num_channels * syms_per_channel;
                ensure!(
                    (2..=64).contains(&n) && n.is_multiple_of(2),
                    "slot-vamp requires even n in 2..=64"
                );
                ensure!(
                    num_channels <= 65_535,
                    "batch exceeds 65,535 channel workgroups"
                );
                ensure!(a_mats.len() == num_channels * m * n);
                ensure!(y_vecs.len() == num_symbols * m);

                let bpr = constellation.bits_per_real();
                let total_bits = num_symbols * n * bpr;

                let a_buf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("sv_a"),
                        contents: bytemuck::cast_slice(a_mats),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                let y_buf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("sv_y"),
                        contents: bytemuck::cast_slice(y_vecs),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                let g_bytes = (num_channels * n * n * 4) as u64;
                let g_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sv_g"),
                    size: g_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let a_work_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sv_aw"),
                    size: if n <= 32 { 16 } else { g_bytes },
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let v_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sv_v"),
                    size: g_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let lam_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sv_lam"),
                    size: (num_channels * n * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let b_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sv_b"),
                    size: (num_symbols * n * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let out_bytes = (total_bits * 4) as u64;
                let out_bits_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sv_bits"),
                    size: out_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let out_llrs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("sv_llrs"),
                    size: out_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });

                let gram_params =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("sv_gp"),
                            contents: bytemuck::bytes_of(&GramParams {
                                m: m as u32,
                                n: n as u32,
                                num_channels: num_channels as u32,
                                num_symbols: num_symbols as u32,
                                syms_per_channel: syms_per_channel as u32,
                                _pad0: 0,
                                _pad1: 0,
                                _pad2: 0,
                            }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                let eig_params =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("sv_ep"),
                            contents: bytemuck::bytes_of(&EigParams {
                                n: n as u32,
                                num_channels: num_channels as u32,
                                max_sweeps: 10,
                                _pad0: 0,
                            }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                let slot_params =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("sv_sp"),
                            contents: bytemuck::bytes_of(&SlotParams {
                                m: m as u32,
                                n: n as u32,
                                num_channels: num_channels as u32,
                                syms_per_channel: syms_per_channel as u32,
                                constellation_id: constellation.gpu_id(),
                                max_iters: 24,
                                sigma_w2,
                                _pad0: 0,
                            }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });

                let gram_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sv_gbg"),
                    layout: &self.gram_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: gram_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: a_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: g_buf.as_entire_binding(),
                        },
                    ],
                });
                let (eig_pipe, eig_bg) = self.make_eig_pipeline_and_bg(
                    n,
                    &eig_params,
                    &g_buf,
                    &a_work_buf,
                    &v_buf,
                    &lam_buf,
                );
                let rhs_slot_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sv_rbg"),
                    layout: &self.rhs_slot_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: gram_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: a_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: y_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: b_buf.as_entire_binding(),
                        },
                    ],
                });
                let slot_vamp_pipe = if n <= 32 {
                    &self.slot_vamp_fast32_pipeline
                } else {
                    &self.slot_vamp_pipeline
                };
                let slot_vamp_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sv_vbg"),
                    layout: &slot_vamp_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: slot_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: v_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: lam_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: b_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: out_bits_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: out_llrs_buf.as_entire_binding(),
                        },
                    ],
                });

                let t0 = Instant::now();
                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("sv-all"),
                    });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&self.gram_pipeline);
                    pass.set_bind_group(0, &gram_bg, &[]);
                    pass.dispatch_workgroups(num_channels as u32, 1, 1);

                    pass.set_pipeline(eig_pipe);
                    pass.set_bind_group(0, &eig_bg, &[]);
                    pass.dispatch_workgroups(num_channels as u32, 1, 1);

                    pass.set_pipeline(&self.rhs_slot_pipeline);
                    pass.set_bind_group(0, &rhs_slot_bg, &[]);
                    pass.dispatch_workgroups(num_channels as u32, 1, 1);

                    pass.set_pipeline(slot_vamp_pipe);
                    pass.set_bind_group(0, &slot_vamp_bg, &[]);
                    pass.dispatch_workgroups(num_channels as u32, 1, 1);
                }
                self.queue.submit(Some(enc.finish()));
                self.sync()?;
                let compute_time = t0.elapsed();

                let tr = Instant::now();
                let (bits_u32, llrs) = self.readback_pair::<u32, f32>(
                    &out_bits_buf,
                    total_bits,
                    &out_llrs_buf,
                    total_bits,
                )?;
                Ok(GpuBatchOutput {
                    bits: bits_u32.into_iter().map(|b| (b & 1) as u8).collect(),
                    llrs,
                    precompute_time: Duration::ZERO,
                    detect_time: compute_time,
                    readback_time: tr.elapsed(),
                })
            }
            SolverBackend::Ep => {
                let num_symbols = num_channels * syms_per_channel;
                ensure!((2..=64).contains(&n), "ep requires n in 2..=64");
                ensure!(
                    num_symbols <= 65_535 && num_channels <= 65_535,
                    "batch exceeds 65,535 workgroups"
                );
                ensure!(a_mats.len() == num_channels * m * n);
                ensure!(y_vecs.len() == num_symbols * m);

                let bpr = constellation.bits_per_real();
                let total_bits = num_symbols * n * bpr;

                let a_buf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("ep_a"),
                        contents: bytemuck::cast_slice(a_mats),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                let y_buf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("ep_y"),
                        contents: bytemuck::cast_slice(y_vecs),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                let g_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ep_g"),
                    size: (num_channels * n * n * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let b_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ep_b"),
                    size: (num_symbols * n * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let out_bytes = (total_bits * 4) as u64;
                let out_bits_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ep_bits"),
                    size: out_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let out_llrs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ep_llrs"),
                    size: out_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });

                let gram_params =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("ep_gp"),
                            contents: bytemuck::bytes_of(&GramParams {
                                m: m as u32,
                                n: n as u32,
                                num_channels: num_channels as u32,
                                num_symbols: num_symbols as u32,
                                syms_per_channel: syms_per_channel as u32,
                                _pad0: 0,
                                _pad1: 0,
                                _pad2: 0,
                            }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                let ep_params = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("ep_pp"),
                        contents: bytemuck::bytes_of(&EpParams {
                            m: m as u32,
                            n: n as u32,
                            num_symbols: num_symbols as u32,
                            syms_per_channel: syms_per_channel as u32,
                            constellation_id: constellation.gpu_id(),
                            ep_iters: 10,
                            sigma_w2,
                            damping: 0.75,
                        }),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });

                let gram_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ep_gbg"),
                    layout: &self.gram_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: gram_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: a_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: g_buf.as_entire_binding(),
                        },
                    ],
                });
                let rhs_slot_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ep_rbg"),
                    layout: &self.rhs_slot_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: gram_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: a_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: y_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: b_buf.as_entire_binding(),
                        },
                    ],
                });
                let (ep_pipe, ep_wg) = self.ep_pipeline_and_wg(n, num_symbols, syms_per_channel)?;
                let ep_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ep_bg"),
                    layout: &ep_pipe.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ep_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: g_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: b_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: out_bits_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: out_llrs_buf.as_entire_binding(),
                        },
                    ],
                });

                let t0 = Instant::now();
                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("ep-all"),
                    });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&self.gram_pipeline);
                    pass.set_bind_group(0, &gram_bg, &[]);
                    pass.dispatch_workgroups(num_channels as u32, 1, 1);

                    pass.set_pipeline(&self.rhs_slot_pipeline);
                    pass.set_bind_group(0, &rhs_slot_bg, &[]);
                    pass.dispatch_workgroups(num_channels as u32, 1, 1);

                    pass.set_pipeline(&ep_pipe);
                    pass.set_bind_group(0, &ep_bg, &[]);
                    pass.dispatch_workgroups(ep_wg, 1, 1);
                }
                self.queue.submit(Some(enc.finish()));
                self.sync()?;
                let compute_time = t0.elapsed();

                let tr = Instant::now();
                let (bits_u32, llrs) = self.readback_pair::<u32, f32>(
                    &out_bits_buf,
                    total_bits,
                    &out_llrs_buf,
                    total_bits,
                )?;
                Ok(GpuBatchOutput {
                    bits: bits_u32.into_iter().map(|b| (b & 1) as u8).collect(),
                    llrs,
                    precompute_time: Duration::ZERO,
                    detect_time: compute_time,
                    readback_time: tr.elapsed(),
                })
            }
            SolverBackend::EigenVamp => {
                let (_, vamp) = self.run_batch_both(
                    a_mats,
                    y_vecs,
                    m,
                    n,
                    num_channels,
                    syms_per_channel,
                    sigma_w2,
                    constellation,
                    subcube_k,
                    false,
                )?;
                Ok(vamp)
            }
            SolverBackend::CgVamp => {
                let num_symbols = num_channels * syms_per_channel;
                ensure!((2..=256).contains(&n), "n must be in 2..=256");
                ensure!(
                    num_symbols <= 65_535 && num_channels <= 65_535,
                    "batch exceeds 65,535 workgroups"
                );
                ensure!(a_mats.len() == num_channels * m * n);
                ensure!(y_vecs.len() == num_symbols * m);

                let bpr = constellation.bits_per_real();
                let total_bits = num_symbols * n * bpr;

                let a_buf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("det_a"),
                        contents: bytemuck::cast_slice(a_mats),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                let y_buf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("det_y"),
                        contents: bytemuck::cast_slice(y_vecs),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                let g_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("det_g"),
                    size: (num_channels * n * n * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let lanczos_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("det_lanczos"),
                    size: (num_channels * 224 * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let b_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("det_b"),
                    size: (num_symbols * n * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let ynorm_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("det_ynorm"),
                    size: (num_symbols * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let out_bytes = (total_bits * 4) as u64;
                let vamp_bits_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("det_bits"),
                    size: out_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let vamp_llrs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("det_llrs"),
                    size: out_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });

                let gram_params =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("det_gp"),
                            contents: bytemuck::bytes_of(&GramParams {
                                m: m as u32,
                                n: n as u32,
                                num_channels: num_channels as u32,
                                num_symbols: num_symbols as u32,
                                syms_per_channel: syms_per_channel as u32,
                                _pad0: 0,
                                _pad1: 0,
                                _pad2: 0,
                            }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                let lanczos_params =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("det_lp"),
                            contents: bytemuck::bytes_of(&LanczosParams {
                                n: n as u32,
                                num_channels: num_channels as u32,
                                _pad0: 0,
                                _pad1: 0,
                            }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                let det_params =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("det_dp"),
                            contents: bytemuck::bytes_of(&DetectParams {
                                m: m as u32,
                                n: n as u32,
                                num_symbols: num_symbols as u32,
                                syms_per_channel: syms_per_channel as u32,
                                constellation_id: constellation.gpu_id(),
                                subcube_k: subcube_k.min(10),
                                sigma_w2,
                                _pad0: 0,
                            }),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });

                let gram_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("det_gbg"),
                    layout: &self.gram_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: gram_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: a_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: g_buf.as_entire_binding(),
                        },
                    ],
                });
                let rhs_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("det_rbg"),
                    layout: &self.rhs_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: gram_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: a_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: y_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: b_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: ynorm_buf.as_entire_binding(),
                        },
                    ],
                });
                let lanczos_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("det_lbg"),
                    layout: &self.lanczos_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: lanczos_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: g_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: lanczos_buf.as_entire_binding(),
                        },
                    ],
                });
                let cg_vamp_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("det_vbg"),
                    layout: &self.cg_vamp_ml_pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: det_params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: g_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: lanczos_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: b_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: ynorm_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: vamp_bits_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: vamp_llrs_buf.as_entire_binding(),
                        },
                    ],
                });

                let t0 = Instant::now();
                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("det-all"),
                    });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(&self.gram_pipeline);
                    pass.set_bind_group(0, &gram_bg, &[]);
                    pass.dispatch_workgroups(num_channels as u32, 1, 1);

                    pass.set_pipeline(&self.lanczos_pipeline);
                    pass.set_bind_group(0, &lanczos_bg, &[]);
                    pass.dispatch_workgroups(num_channels as u32, 1, 1);

                    pass.set_pipeline(&self.rhs_pipeline);
                    pass.set_bind_group(0, &rhs_bg, &[]);
                    pass.dispatch_workgroups(num_symbols as u32, 1, 1);

                    pass.set_pipeline(&self.cg_vamp_ml_pipeline);
                    pass.set_bind_group(0, &cg_vamp_bg, &[]);
                    pass.dispatch_workgroups(num_symbols as u32, 1, 1);
                }
                self.queue.submit(Some(enc.finish()));
                self.sync()?;
                let compute_time = t0.elapsed();

                let tr = Instant::now();
                let bits_u32 = self.readback_vec::<u32>(&vamp_bits_buf, total_bits)?;
                let llrs = self.readback_vec::<f32>(&vamp_llrs_buf, total_bits)?;
                let readback_time = tr.elapsed();

                Ok(GpuBatchOutput {
                    bits: bits_u32.into_iter().map(|b| (b & 1) as u8).collect(),
                    llrs,
                    precompute_time: Duration::ZERO,
                    detect_time: compute_time,
                    readback_time,
                })
            }
        }
    }

    /// Decode a batch of LDPC codewords on GPU using Normalized Min-Sum Belief Propagation.
    ///
    /// Automatically dispatches the compact fast640 All-LDS kernel (`N <= 640, E <= 2560`),
    /// All-LDS kernel (`N <= 1024, E <= 4608`), or arbitrary-length global scratch kernel
    /// (`N > 1024`, e.g. full 5G NR BG1/BG2), reusing cached GPU graph & staging buffers across calls.
    pub fn decode_ldpc_batch(
        &self,
        graph: &LdpcGraphCsr,
        in_llrs: &[f32],
        num_codewords: usize,
        max_iters: u32,
        norm_factor: f32,
        warmup: bool,
    ) -> Result<GpuLdpcOutput> {
        ensure!(num_codewords > 0 && num_codewords <= 65_535);
        ensure!(in_llrs.len() == num_codewords * graph.n);

        let total_bits = num_codewords * graph.n;
        let words_per_cw = graph.n.div_ceil(32);
        let total_bit_words = num_codewords * words_per_cw;
        let total_edges = num_codewords * graph.num_edges;
        let use_fast640 = graph.n <= 640 && graph.num_edges <= 2560;
        let use_lds = graph.n <= 1024 && graph.num_edges <= 4608;
        let g_key = (graph.n, graph.m, graph.num_edges, ldpc_graph_hash(graph));

        let mut cache = self
            .ldpc_cache
            .lock()
            .map_err(|_| anyhow::anyhow!("LDPC buffer cache lock poisoned"))?;

        if cache.graph_key != Some(g_key) {
            let (packed, off_ev, off_vp, off_ve) = graph.pack_u32();
            cache.graph_buf = Some(self.device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("ldpc_graph_cached"),
                    contents: bytemuck::cast_slice(&packed),
                    usage: wgpu::BufferUsages::STORAGE,
                },
            ));
            cache.graph_offsets = (off_ev, off_vp, off_ve);
            cache.graph_key = Some(g_key);
        }
        let (off_ev, off_vp, off_ve) = cache.graph_offsets;

        if cache.params_buf.is_none() {
            cache.params_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ldpc_params_cached"),
                size: std::mem::size_of::<LdpcParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if cache.llr_cap < total_bits {
            cache.llr_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ldpc_in_llrs_cached"),
                size: (total_bits * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            cache.llr_cap = total_bits;
        }
        if cache.bits_cap < total_bit_words {
            cache.out_bits_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ldpc_out_bits_cached"),
                size: (total_bit_words * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            cache.bits_staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ldpc_bits_staging_cached"),
                size: (total_bit_words * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            cache.bits_cap = total_bit_words;
        }
        if cache.conv_cap < num_codewords {
            cache.out_conv_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ldpc_out_conv_cached"),
                size: (num_codewords * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            cache.conv_staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ldpc_conv_staging_cached"),
                size: (num_codewords * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            cache.conv_cap = num_codewords;
        }
        if !use_lds {
            if cache.g_post_cap < total_bits {
                cache.g_post_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ldpc_g_post_cached"),
                    size: (total_bits * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }));
                cache.g_post_cap = total_bits;
            }
            if cache.g_c2v_cap < total_edges {
                cache.g_c2v_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("ldpc_g_c2v_cached"),
                    size: (total_edges * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }));
                cache.g_c2v_cap = total_edges;
            }
        }

        let params_buf = cache.params_buf.as_ref().expect("params");
        let graph_buf = cache.graph_buf.as_ref().expect("graph");
        let llr_buf = cache.llr_buf.as_ref().expect("llr");
        let out_bits_buf = cache.out_bits_buf.as_ref().expect("bits");
        let out_conv_buf = cache.out_conv_buf.as_ref().expect("conv");
        let bits_staging = cache.bits_staging.as_ref().expect("bits_staging");
        let conv_staging = cache.conv_staging.as_ref().expect("conv_staging");

        self.queue.write_buffer(
            params_buf,
            0,
            bytemuck::bytes_of(&LdpcParams {
                n: graph.n as u32,
                m: graph.m as u32,
                num_edges: graph.num_edges as u32,
                num_codewords: num_codewords as u32,
                max_iters,
                norm_factor,
                off_edge_var: off_ev,
                off_var_ptr: off_vp,
                off_var_edges: off_ve,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            }),
        );
        self.queue
            .write_buffer(llr_buf, 0, bytemuck::cast_slice(in_llrs));

        let (pipe, bg) = if use_fast640 {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ldpc_fast640_bg"),
                layout: &self.ldpc_fast640_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: graph_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: llr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out_bits_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out_conv_buf.as_entire_binding(),
                    },
                ],
            });
            (&self.ldpc_fast640_pipeline, bg)
        } else if use_lds {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ldpc_lds_bg"),
                layout: &self.ldpc_lds_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: graph_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: llr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out_bits_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out_conv_buf.as_entire_binding(),
                    },
                ],
            });
            (&self.ldpc_lds_pipeline, bg)
        } else {
            let g_post = cache.g_post_buf.as_ref().expect("g_post");
            let g_c2v = cache.g_c2v_buf.as_ref().expect("g_c2v");
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ldpc_global_bg"),
                layout: &self.ldpc_global_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: graph_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: llr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out_bits_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: out_conv_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: g_post.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: g_c2v.as_entire_binding(),
                    },
                ],
            });
            (&self.ldpc_global_pipeline, bg)
        };

        let bits_bytes = (total_bit_words * 4) as u64;
        let conv_bytes = (num_codewords * 4) as u64;

        let (compute_time, readback_time) = if warmup {
            let dispatch = || -> Result<Duration> {
                let t0 = Instant::now();
                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("ldpc-bp"),
                    });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(num_codewords as u32, 1, 1);
                }
                self.queue.submit(Some(enc.finish()));
                self.sync()?;
                Ok(t0.elapsed())
            };
            for _ in 0..3 {
                let _ = dispatch()?;
            }
            let mut s = [Duration::ZERO; 5];
            for slot in &mut s {
                *slot = dispatch()?;
            }
            s.sort_unstable();
            let tr = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ldpc-copy"),
                });
            enc.copy_buffer_to_buffer(out_bits_buf, 0, bits_staging, 0, bits_bytes);
            enc.copy_buffer_to_buffer(out_conv_buf, 0, conv_staging, 0, conv_bytes);
            self.queue.submit(Some(enc.finish()));
            (s[2], tr.elapsed())
        } else {
            // Single fused submit: compute + staging copies -> ONE GPU-CPU sync!
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ldpc-bp-fused"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(num_codewords as u32, 1, 1);
            }
            enc.copy_buffer_to_buffer(out_bits_buf, 0, bits_staging, 0, bits_bytes);
            enc.copy_buffer_to_buffer(out_conv_buf, 0, conv_staging, 0, conv_bytes);
            self.queue.submit(Some(enc.finish()));
            (t0.elapsed(), Duration::ZERO)
        };

        let tr_map = Instant::now();
        let b_slice = bits_staging.slice(..bits_bytes);
        let c_slice = conv_staging.slice(..conv_bytes);
        let (tx_b, rx_b) = std::sync::mpsc::channel();
        let (tx_c, rx_c) = std::sync::mpsc::channel();
        b_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx_b.send(res);
        });
        c_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx_c.send(res);
        });
        self.sync()?;
        rx_b.recv()
            .context("LDPC bits readback channel closed")?
            .context("LDPC bits map_async failed")?;
        rx_c.recv()
            .context("LDPC conv readback channel closed")?
            .context("LDPC conv map_async failed")?;

        let b_data = b_slice
            .get_mapped_range()
            .context("Failed to map LDPC bits")?;
        let bits = unpack_ldpc_bits(
            bytemuck::cast_slice::<u8, u32>(&b_data),
            num_codewords,
            graph.n,
        );
        drop(b_data);
        bits_staging.unmap();

        let c_data = c_slice
            .get_mapped_range()
            .context("Failed to map LDPC conv")?;
        let converged: Vec<bool> = bytemuck::cast_slice::<u8, u32>(&c_data)
            .iter()
            .map(|&c| c != 0)
            .collect();
        drop(c_data);
        conv_staging.unmap();

        let map_elapsed = tr_map.elapsed();
        let (final_compute, final_readback) = if warmup {
            (compute_time, readback_time + map_elapsed)
        } else {
            (compute_time + map_elapsed, Duration::ZERO)
        };

        Ok(GpuLdpcOutput {
            bits,
            converged,
            compute_time: final_compute,
            readback_time: final_readback,
            gpu_kernel_time: None,
        })
    }

    /// Native 3GPP TS 38.212 5G NR Layered Quasi-Cyclic LDPC decoder (BG1 & BG2, `f32` LLRs).
    ///
    /// Accepts compact rate-matched transmitted LLRs (`len == num_codewords * proto.n_tx`,
    /// `log(P(b=1)/P(b=0))`) directly with ZERO host `2*Z` / zero-filler expansion and returns
    /// unpacked decoded information bits (`len == num_codewords * proto.k`).
    pub fn decode_nr_ldpc_f32(
        &self,
        proto: &NrQcProto,
        tx_llrs: &[f32],
        num_codewords: usize,
        max_iters: u32,
        norm_factor: f32,
        warmup: bool,
    ) -> Result<GpuLdpcOutput> {
        ensure!(
            tx_llrs.len() == num_codewords * proto.n_tx,
            "Expected {} f32 LLRs, got {}",
            num_codewords * proto.n_tx,
            tx_llrs.len()
        );
        self.decode_nr_ldpc_raw(
            proto,
            bytemuck::cast_slice(tx_llrs),
            0,
            1.0,
            num_codewords,
            max_iters,
            norm_factor,
            warmup,
        )
    }

    /// Native 3GPP TS 38.212 5G NR Layered Quasi-Cyclic LDPC decoder (BG1 & BG2, 8-bit `i8` LLRs).
    ///
    /// Accepts compact 8-bit quantized rate-matched LLRs (`llr_f32 = i8 * llr_scale`, 4x less
    /// PCIe & VRAM bandwidth, matching srsRAN / AFF3CT fixed-point LLR convention) and returns
    /// unpacked decoded information bits (`len == num_codewords * proto.k`).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_nr_ldpc_i8(
        &self,
        proto: &NrQcProto,
        tx_llrs_i8: &[i8],
        llr_scale: f32,
        num_codewords: usize,
        max_iters: u32,
        norm_factor: f32,
        warmup: bool,
    ) -> Result<GpuLdpcOutput> {
        ensure!(
            tx_llrs_i8.len() == num_codewords * proto.n_tx,
            "Expected {} i8 LLRs, got {}",
            num_codewords * proto.n_tx,
            tx_llrs_i8.len()
        );
        self.decode_nr_ldpc_raw(
            proto,
            bytemuck::cast_slice(tx_llrs_i8),
            1,
            llr_scale,
            num_codewords,
            max_iters,
            norm_factor,
            warmup,
        )
    }

    /// Native 3GPP TS 38.212 5G NR Layered Quasi-Cyclic LDPC decoder (8-bit `i8` LLRs, packed bits).
    ///
    /// Returns 32-bit packed decoded information bits directly (`len == num_codewords * ceil(k/32)`)
    /// with zero CPU bit-unpacking (8x less host RAM bandwidth, matching 5G NR CRC-24A/B & cuPHY).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_nr_ldpc_i8_packed(
        &self,
        proto: &NrQcProto,
        tx_llrs_i8: &[i8],
        llr_scale: f32,
        num_codewords: usize,
        max_iters: u32,
        norm_factor: f32,
        warmup: bool,
    ) -> Result<GpuLdpcPackedOutput> {
        ensure!(
            tx_llrs_i8.len() == num_codewords * proto.n_tx,
            "Expected {} i8 LLRs, got {}",
            num_codewords * proto.n_tx,
            tx_llrs_i8.len()
        );
        self.decode_nr_ldpc_raw_packed(
            proto,
            bytemuck::cast_slice(tx_llrs_i8),
            1,
            llr_scale,
            num_codewords,
            max_iters,
            norm_factor,
            warmup,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_nr_ldpc_raw(
        &self,
        proto: &NrQcProto,
        raw_llr_bytes: &[u8],
        input_mode: u32,
        llr_scale: f32,
        num_codewords: usize,
        max_iters: u32,
        norm_factor: f32,
        warmup: bool,
    ) -> Result<GpuLdpcOutput> {
        let out = self.decode_nr_ldpc_raw_packed(
            proto,
            raw_llr_bytes,
            input_mode,
            llr_scale,
            num_codewords,
            max_iters,
            norm_factor,
            warmup,
        )?;
        let bits = unpack_ldpc_bits(&out.packed_bits, num_codewords, proto.k);
        Ok(GpuLdpcOutput {
            bits,
            converged: out.converged,
            compute_time: out.compute_time,
            readback_time: out.readback_time,
            gpu_kernel_time: out.gpu_kernel_time,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_nr_ldpc_raw_packed(
        &self,
        proto: &NrQcProto,
        raw_llr_bytes: &[u8],
        input_mode: u32,
        llr_scale: f32,
        num_codewords: usize,
        max_iters: u32,
        norm_factor: f32,
        warmup: bool,
    ) -> Result<GpuLdpcPackedOutput> {
        ensure!(num_codewords > 0 && num_codewords <= 65_535);
        let core_elems = proto.n_core * proto.z;
        let words_per_cw = proto.k.div_ceil(32);
        let total_bit_words = num_codewords * words_per_cw;
        let aligned_llr_bytes = raw_llr_bytes.len().div_ceil(4) * 4;
        let is_i8 = input_mode != 0;

        static MODE_ENV: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        static SLOT_FAST_ENV: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        let mode_env = MODE_ENV
            .get_or_init(|| std::env::var("VAMP_LDPC_MODE").unwrap_or_default())
            .as_str();
        let slot_fast_env = SLOT_FAST_ENV
            .get_or_init(|| std::env::var("VAMP_LDPC_SLOT_FAST").unwrap_or_default())
            .as_str();
        let wg_needed = proto.z.next_multiple_of(32) as u32;
        let use_jit = self.info.has_shader_f16
            && wg_needed <= self.info.max_workgroup_size_x
            && mode_env != "generic";
        let use_slot_fastpath = use_jit
            && self.info.has_mappable_primary_buffers
            && !warmup
            && num_codewords <= 128
            && aligned_llr_bytes <= 4 * 1024 * 1024
            && slot_fast_env != "0";

        let mut cache = self
            .nr_qc_cache
            .lock()
            .map_err(|_| anyhow::anyhow!("NR QC-LDPC buffer cache lock poisoned"))?;

        if cache.params_buf.is_none() {
            cache.params_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_qc_params_cached"),
                size: std::mem::size_of::<NrQcParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            cache.last_params = None;
            cache.bg_key = None;
            cache.jit_bg_key = None;
            cache.slot_jit_bg_key = None;
        }

        // Fast zero-copy single-slot path (1..128 CBs on Vulkan/Metal with MAPPABLE_PRIMARY_BUFFERS):
        // Uses persistent host-mapped primary storage buffers (zero H2D/D2H CopyBufferToBuffer,
        // zero StagingBelt allocation, pre-mapped LLR input across consecutive slots, and spin-poll).
        if use_slot_fastpath {
            use std::sync::{
                Arc,
                atomic::{AtomicU8, Ordering},
            };

            let t0 = Instant::now();
            let max_lds_bytes = (self.info.max_workgroup_storage_kb as usize) * 1024;
            let can_par2_v2 = proto.z.is_multiple_of(2)
                && proto.z >= 384
                && (18..=32).contains(&proto.m_b_used)
                && ((proto.z / 2).next_multiple_of(32) as u32 * 2)
                    <= self.info.max_workgroup_size_x;
            let can_par2 = (wg_needed * 2) <= self.info.max_workgroup_size_x
                && (proto.m_b_used >= 12
                    || (proto.bg == crate::nr_ldpc::NrBaseGraph::Bg1 && proto.m_b_used >= 4));
            let jit_mode = match mode_env {
                "pk1" => NrQcJitMode::Pk1,
                "pk1p2" if can_par2 => NrQcJitMode::Pk1Par2,
                "pk1p2" => NrQcJitMode::Pk1,
                "pk1v2"
                    if proto.z.is_multiple_of(2)
                        && proto.z >= 64
                        && ((proto.z / 2).next_multiple_of(32) as u32 * 2)
                            <= self.info.max_workgroup_size_x =>
                {
                    NrQcJitMode::Pk1Par2Vec2
                }
                "pk1v2" => NrQcJitMode::Pk1,
                "pk2" => NrQcJitMode::Pk2,
                _ => {
                    if num_codewords <= 64 {
                        if can_par2_v2 {
                            NrQcJitMode::Pk1Par2Vec2
                        } else if can_par2 {
                            NrQcJitMode::Pk1Par2
                        } else {
                            NrQcJitMode::Pk1
                        }
                    } else {
                        NrQcJitMode::Pk2
                    }
                }
            };
            let jit_key = NrQcJitKey {
                bg: proto.bg,
                k: proto.k,
                n_tx: proto.n_tx,
                z: proto.z,
                mode: jit_mode,
                is_i8,
                use_subgroups: self.info.has_subgroups,
            };
            if let std::collections::hash_map::Entry::Vacant(e) = cache.jit_pipelines.entry(jit_key)
            {
                let prog = generate_nr_qc_wgsl(
                    proto,
                    jit_mode,
                    is_i8,
                    self.info.has_subgroups,
                    max_lds_bytes,
                );
                let label = format!(
                    "nr_qc_jit_{:?}_z{}_k{}_n{}_{:?}_{}",
                    proto.bg,
                    proto.z,
                    proto.k,
                    proto.n_tx,
                    jit_mode,
                    if is_i8 { "i8" } else { "f32" }
                );
                let module = pollster::block_on(compile_wgsl(&self.device, &label, &prog.wgsl))?;
                let pipe = self
                    .device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(&label),
                        layout: None,
                        module: &module,
                        entry_point: Some(prog.entry_point),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    });
                e.insert((pipe, prog));
            }
            let (cw_per_wg, n_spill_cols) = {
                let (_, prog) = cache.jit_pipelines.get(&jit_key).expect("jit prog");
                (prog.cw_per_wg as usize, prog.n_spill_cols)
            };
            let workgroups = num_codewords.div_ceil(cw_per_wg) as u32;
            let elem_bytes = if cw_per_wg == 2 { 4usize } else { 2usize };
            let spill_bytes = if n_spill_cols > 0 {
                (workgroups as usize) * n_spill_cols * proto.z * elem_bytes
            } else {
                0
            };
            if spill_bytes > cache.spill_byte_cap {
                cache.spill_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("nr_qc_jit_spill_cached"),
                    size: spill_bytes as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }));
                cache.spill_byte_cap = spill_bytes;
                cache.jit_bg_key = None;
                cache.slot_jit_bg_key = None;
            }

            if cache.slot_llr_cap < aligned_llr_bytes {
                let new_cap = aligned_llr_bytes.max(1024 * 1024);
                cache.slot_llr_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("nr_qc_slot_llr_primary"),
                    size: new_cap as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_WRITE,
                    mapped_at_creation: true,
                }));
                cache.slot_llr_cap = new_cap;
                cache.slot_llr_mapped = true;
                cache.slot_llr_mapped_len = new_cap;
                cache.slot_jit_bg_key = None;
            }
            if cache.slot_bits_cap < total_bit_words || cache.slot_conv_cap < num_codewords {
                let new_bits_cap = total_bit_words.max(cache.slot_bits_cap).max(32 * 1024);
                let new_conv_cap = num_codewords.max(cache.slot_conv_cap).max(128);
                let align =
                    (self.device.limits().min_storage_buffer_offset_alignment as usize).max(256);
                let bits_offset = (new_conv_cap * 4).next_multiple_of(align);
                let total_out_bytes = bits_offset + new_bits_cap * 4;
                cache.slot_out_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("nr_qc_slot_out_primary"),
                    size: total_out_bytes as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }));
                cache.slot_bits_cap = new_bits_cap;
                cache.slot_conv_cap = new_conv_cap;
                cache.slot_bits_offset = bits_offset as u64;
                cache.slot_jit_bg_key = None;
            }

            let wanted_sbg = (
                jit_key,
                cache.slot_llr_cap,
                cache.slot_bits_cap,
                cache.slot_conv_cap,
                if n_spill_cols > 0 {
                    cache.spill_byte_cap
                } else {
                    0
                },
            );
            if cache.slot_jit_bg_key != Some(wanted_sbg) {
                let (pipe, _) = cache.jit_pipelines.get(&jit_key).expect("jit pipe");
                let params_buf = cache.params_buf.as_ref().expect("params");
                let llr_buf = cache.slot_llr_buf.as_ref().expect("slot_llr");
                let out_buf = cache.slot_out_buf.as_ref().expect("slot_out");
                let bits_region_size = std::num::NonZeroU64::new((cache.slot_bits_cap * 4) as u64);
                let conv_region_size = std::num::NonZeroU64::new((cache.slot_conv_cap * 4) as u64);
                let mut entries = vec![
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: llr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: out_buf,
                            offset: cache.slot_bits_offset,
                            size: bits_region_size,
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: out_buf,
                            offset: 0,
                            size: conv_region_size,
                        }),
                    },
                ];
                if n_spill_cols > 0 {
                    let spill_buf = cache.spill_buf.as_ref().expect("spill");
                    entries.push(wgpu::BindGroupEntry {
                        binding: 4,
                        resource: spill_buf.as_entire_binding(),
                    });
                }
                cache.slot_jit_bind_group =
                    Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("nr_qc_slot_jit_bg_cached"),
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &entries,
                    }));
                cache.slot_jit_bg_key = Some(wanted_sbg);
            }

            let params_val = NrQcParams {
                z: proto.z as u32,
                k: proto.k as u32,
                k_ldpc: proto.k_ldpc as u32,
                n_tx: proto.n_tx as u32,
                n_core: proto.n_core as u32,
                m_b: proto.m_b_used as u32,
                num_codewords: num_codewords as u32,
                max_iters,
                norm_factor,
                llr_scale,
                input_mode,
                words_per_cw: words_per_cw as u32,
                off_col_ptr: proto.off_col_ptr,
                off_col_edges: proto.off_col_edges,
                _pad0: 0,
                _pad1: 0,
            };
            let params_bytes: [u8; std::mem::size_of::<NrQcParams>()] = bytemuck::cast(params_val);
            if cache.last_params != Some(params_bytes) {
                let params_buf = cache.params_buf.as_ref().expect("params");
                self.queue.write_buffer(params_buf, 0, &params_bytes);
                cache.last_params = Some(params_bytes);
            }

            // Ensure primary LLR buffer is mapped for at least `aligned_llr_bytes`.
            if cache.slot_llr_mapped && cache.slot_llr_mapped_len < aligned_llr_bytes {
                cache.slot_llr_mapped = false;
                cache.slot_llr_mapped_len = 0;
                cache.slot_llr_buf.as_ref().expect("slot_llr").unmap();
            }
            if !cache.slot_llr_mapped {
                let slot_llr = cache.slot_llr_buf.as_ref().expect("slot_llr");
                let done_u = Arc::new(AtomicU8::new(0));
                let err_u = Arc::new(AtomicU8::new(0));
                let d_cl = Arc::clone(&done_u);
                let e_cl = Arc::clone(&err_u);
                slot_llr.slice(..aligned_llr_bytes as u64).map_async(
                    wgpu::MapMode::Write,
                    move |res| {
                        if res.is_err() {
                            e_cl.store(1, Ordering::Release);
                        }
                        d_cl.fetch_add(1, Ordering::AcqRel);
                    },
                );
                self.poll_until_ready(&done_u, 1)?;
                ensure!(
                    err_u.load(Ordering::Acquire) == 0,
                    "Slot LLR primary map_async(Write) failed"
                );
                cache.slot_llr_mapped = true;
                cache.slot_llr_mapped_len = aligned_llr_bytes;
            }

            {
                let slot_llr = cache.slot_llr_buf.as_ref().expect("slot_llr");
                let mut view = slot_llr
                    .slice(..aligned_llr_bytes as u64)
                    .get_mapped_range_mut()
                    .context("Failed to map slot LLR primary buffer")?;
                view.slice(..raw_llr_bytes.len())
                    .copy_from_slice(raw_llr_bytes);
                if aligned_llr_bytes > raw_llr_bytes.len() {
                    view.slice(raw_llr_bytes.len()..aligned_llr_bytes).fill(0);
                }
            }
            cache.slot_llr_mapped = false;
            cache.slot_llr_mapped_len = 0;
            cache.slot_llr_buf.as_ref().expect("slot_llr").unmap();

            let (pipe, _) = cache.jit_pipelines.get(&jit_key).expect("jit pipe");
            let bg = cache.slot_jit_bind_group.as_ref().expect("slot_bg");
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));

            // Single compact MAP_READ (conv at offset 0, bits right after at slot_bits_offset)
            // + immediate re-map of LLR input for the next slot.
            let bits_off = cache.slot_bits_offset as usize;
            let bits_bytes = total_bit_words * 4;
            let conv_bytes = num_codewords * 4;
            let out_map_end = (bits_off + bits_bytes) as u64;
            let (packed_bits, converged) = {
                let slot_out = cache.slot_out_buf.as_ref().expect("slot_out");
                let slot_llr = cache.slot_llr_buf.as_ref().expect("slot_llr");
                let out_slice = slot_out.slice(..out_map_end);

                let done = Arc::new(AtomicU8::new(0));
                let failed = Arc::new(AtomicU8::new(0));
                let (d1, f1) = (Arc::clone(&done), Arc::clone(&failed));
                out_slice.map_async(wgpu::MapMode::Read, move |res| {
                    if res.is_err() {
                        f1.fetch_or(1, Ordering::AcqRel);
                    }
                    d1.fetch_add(1, Ordering::AcqRel);
                });
                let (d2, f2) = (Arc::clone(&done), Arc::clone(&failed));
                slot_llr.slice(..aligned_llr_bytes as u64).map_async(
                    wgpu::MapMode::Write,
                    move |res| {
                        if res.is_err() {
                            f2.fetch_or(2, Ordering::AcqRel);
                        }
                        d2.fetch_add(1, Ordering::AcqRel);
                    },
                );

                self.poll_until_ready(&done, 2)?;
                let err_bits = failed.load(Ordering::Acquire);
                if err_bits != 0 {
                    if (err_bits & 1) == 0 {
                        slot_out.unmap();
                    }
                    if (err_bits & 2) == 0 {
                        slot_llr.unmap();
                    }
                    anyhow::bail!("Slot primary buffer map_async failed (mask {err_bits})");
                }

                let (packed_bits, converged) = {
                    let data = out_slice
                        .get_mapped_range()
                        .context("Failed to map slot output buffer")?;
                    let converged = bytemuck::cast_slice::<u8, u32>(&data[..conv_bytes])
                        .iter()
                        .map(|&c| c != 0)
                        .collect();
                    let packed_bits =
                        bytemuck::cast_slice::<u8, u32>(&data[bits_off..bits_off + bits_bytes])
                            .to_vec();
                    (packed_bits, converged)
                };
                slot_out.unmap();
                (packed_bits, converged)
            };
            cache.slot_llr_mapped = true;
            cache.slot_llr_mapped_len = aligned_llr_bytes;

            return Ok(GpuLdpcPackedOutput {
                packed_bits,
                words_per_cw,
                converged,
                compute_time: t0.elapsed(),
                readback_time: Duration::ZERO,
                gpu_kernel_time: None,
            });
        }

        if cache.llr_byte_cap < aligned_llr_bytes {
            cache.llr_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_qc_in_llrs_cached"),
                size: aligned_llr_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            cache.llr_upload_staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_qc_in_llrs_upload_staging"),
                size: aligned_llr_bytes as u64,
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            cache.llr_byte_cap = aligned_llr_bytes;
            cache.bg_key = None;
            cache.jit_bg_key = None;
        }
        if cache.bits_cap < total_bit_words {
            cache.out_bits_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_qc_out_bits_cached"),
                size: (total_bit_words * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            cache.bits_staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_qc_bits_staging_cached"),
                size: (total_bit_words * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            cache.bits_cap = total_bit_words;
            cache.bg_key = None;
            cache.jit_bg_key = None;
        }
        if cache.conv_cap < num_codewords {
            cache.out_conv_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_qc_out_conv_cached"),
                size: (num_codewords * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            cache.conv_staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_qc_conv_staging_cached"),
                size: (num_codewords * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            cache.conv_cap = num_codewords;
            cache.bg_key = None;
            cache.jit_bg_key = None;
        }

        let workgroups: u32;
        if use_jit {
            let max_lds_bytes = (self.info.max_workgroup_storage_kb as usize) * 1024;
            let can_par2_v2 = proto.z.is_multiple_of(2)
                && proto.z >= 384
                && (18..=32).contains(&proto.m_b_used)
                && ((proto.z / 2).next_multiple_of(32) as u32 * 2)
                    <= self.info.max_workgroup_size_x;
            let can_par2 = (wg_needed * 2) <= self.info.max_workgroup_size_x
                && (proto.m_b_used >= 12
                    || (proto.bg == crate::nr_ldpc::NrBaseGraph::Bg1 && proto.m_b_used >= 4));
            let jit_mode = match mode_env {
                "pk1" => NrQcJitMode::Pk1,
                "pk1p2" if can_par2 => NrQcJitMode::Pk1Par2,
                "pk1p2" => NrQcJitMode::Pk1,
                "pk1v2"
                    if proto.z.is_multiple_of(2)
                        && proto.z >= 64
                        && ((proto.z / 2).next_multiple_of(32) as u32 * 2)
                            <= self.info.max_workgroup_size_x =>
                {
                    NrQcJitMode::Pk1Par2Vec2
                }
                "pk1v2" => NrQcJitMode::Pk1,
                "pk2" => NrQcJitMode::Pk2,
                _ => {
                    if num_codewords <= 64 {
                        if can_par2_v2 {
                            NrQcJitMode::Pk1Par2Vec2
                        } else if can_par2 {
                            NrQcJitMode::Pk1Par2
                        } else {
                            NrQcJitMode::Pk1
                        }
                    } else {
                        NrQcJitMode::Pk2
                    }
                }
            };
            let jit_key = NrQcJitKey {
                bg: proto.bg,
                k: proto.k,
                n_tx: proto.n_tx,
                z: proto.z,
                mode: jit_mode,
                is_i8,
                use_subgroups: self.info.has_subgroups,
            };
            if let std::collections::hash_map::Entry::Vacant(e) = cache.jit_pipelines.entry(jit_key)
            {
                let prog = generate_nr_qc_wgsl(
                    proto,
                    jit_mode,
                    is_i8,
                    self.info.has_subgroups,
                    max_lds_bytes,
                );
                let label = format!(
                    "nr_qc_jit_{:?}_z{}_k{}_n{}_{:?}_{}",
                    proto.bg,
                    proto.z,
                    proto.k,
                    proto.n_tx,
                    jit_mode,
                    if is_i8 { "i8" } else { "f32" }
                );
                let module = pollster::block_on(compile_wgsl(&self.device, &label, &prog.wgsl))?;
                let pipe = self
                    .device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(&label),
                        layout: None,
                        module: &module,
                        entry_point: Some(prog.entry_point),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    });
                e.insert((pipe, prog));
            }
            let (cw_per_wg, n_spill_cols) = {
                let (_, prog) = cache.jit_pipelines.get(&jit_key).expect("jit prog");
                (prog.cw_per_wg as usize, prog.n_spill_cols)
            };
            workgroups = num_codewords.div_ceil(cw_per_wg) as u32;
            let elem_bytes = if cw_per_wg == 2 { 4usize } else { 2usize };
            let spill_bytes = if n_spill_cols > 0 {
                (workgroups as usize) * n_spill_cols * proto.z * elem_bytes
            } else {
                0
            };
            if spill_bytes > cache.spill_byte_cap {
                cache.spill_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("nr_qc_jit_spill_cached"),
                    size: spill_bytes as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }));
                cache.spill_byte_cap = spill_bytes;
                cache.jit_bg_key = None;
            }
            let wanted_jbg = (
                jit_key,
                cache.llr_byte_cap,
                cache.bits_cap,
                cache.conv_cap,
                if n_spill_cols > 0 {
                    cache.spill_byte_cap
                } else {
                    0
                },
            );
            if cache.jit_bg_key != Some(wanted_jbg) {
                let (pipe, _) = cache.jit_pipelines.get(&jit_key).expect("jit pipe");
                let params_buf = cache.params_buf.as_ref().expect("params");
                let llr_buf = cache.llr_buf.as_ref().expect("llr");
                let out_bits_buf = cache.out_bits_buf.as_ref().expect("bits");
                let out_conv_buf = cache.out_conv_buf.as_ref().expect("conv");
                let mut entries = vec![
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: llr_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out_bits_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out_conv_buf.as_entire_binding(),
                    },
                ];
                if n_spill_cols > 0 {
                    let spill_buf = cache.spill_buf.as_ref().expect("spill");
                    entries.push(wgpu::BindGroupEntry {
                        binding: 4,
                        resource: spill_buf.as_entire_binding(),
                    });
                }
                cache.jit_bind_group =
                    Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("nr_qc_jit_bg_cached"),
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &entries,
                    }));
                cache.jit_bg_key = Some(wanted_jbg);
            }
        } else {
            let c2v_u32_per_cw = (4 + proto.m_b_used) * proto.z;
            let pipe_kind = if self.ldpc_qc_f16_z384_pipeline.is_some() {
                if core_elems <= 832 && proto.z <= 32 {
                    NrQcPipeKind::Pk2Z32
                } else if core_elems <= 2496 && proto.z <= 96 {
                    NrQcPipeKind::Pk2Z96
                } else if core_elems <= 4992 {
                    NrQcPipeKind::Pk2Z192
                } else if core_elems <= 6656 {
                    NrQcPipeKind::Pk2Z256
                } else if core_elems <= 9984 {
                    NrQcPipeKind::F16Z384
                } else {
                    anyhow::bail!("5G NR QC-LDPC config exceeds BG1 Z=384 limit");
                }
            } else if core_elems <= 832 && proto.z <= 32 {
                NrQcPipeKind::Z32
            } else if core_elems <= 3328 {
                NrQcPipeKind::Z128
            } else if core_elems <= 6656 {
                NrQcPipeKind::Z256
            } else {
                anyhow::bail!(
                    "5G NR QC-LDPC config (n_core={}, z={}) requires SHADER_F16 on this GPU",
                    proto.n_core,
                    proto.z
                );
            };
            let is_single_cw = matches!(pipe_kind, NrQcPipeKind::F16Z384);
            let is_pk2 = matches!(
                pipe_kind,
                NrQcPipeKind::Pk2Z32
                    | NrQcPipeKind::Pk2Z96
                    | NrQcPipeKind::Pk2Z192
                    | NrQcPipeKind::Pk2Z256
            );
            workgroups = if is_single_cw {
                num_codewords as u32
            } else {
                num_codewords.div_ceil(2) as u32
            };
            let c2v_bytes = if is_single_cw {
                num_codewords * c2v_u32_per_cw * 4
            } else if is_pk2 {
                num_codewords.div_ceil(2) * c2v_u32_per_cw * 8
            } else {
                num_codewords.div_ceil(2) * proto.m_b_used * proto.z * 16
            };
            let p_key = proto.cache_key();
            if cache.proto_key != Some(p_key) {
                cache.proto_buf = Some(self.device.create_buffer_init(
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("nr_qc_proto_cached"),
                        contents: bytemuck::cast_slice(&proto.proto_u32),
                        usage: wgpu::BufferUsages::STORAGE,
                    },
                ));
                cache.proto_key = Some(p_key);
                cache.bg_key = None;
            }
            if cache.c2v_byte_cap < c2v_bytes {
                cache.g_c2v_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("nr_qc_g_c2v_cached"),
                    size: c2v_bytes as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }));
                cache.c2v_byte_cap = c2v_bytes;
                cache.bg_key = None;
            }
            let pipe = match pipe_kind {
                NrQcPipeKind::Z32 => &self.ldpc_qc_z32_pipeline,
                NrQcPipeKind::Z128 => &self.ldpc_qc_z128_pipeline,
                NrQcPipeKind::Z256 => &self.ldpc_qc_z256_pipeline,
                NrQcPipeKind::Pk2Z32 => self.ldpc_qc_pk2_z32_pipeline.as_ref().expect("f16"),
                NrQcPipeKind::Pk2Z96 => self.ldpc_qc_pk2_z96_pipeline.as_ref().expect("f16"),
                NrQcPipeKind::Pk2Z192 => self.ldpc_qc_pk2_z192_pipeline.as_ref().expect("f16"),
                NrQcPipeKind::Pk2Z256 => self.ldpc_qc_pk2_z256_pipeline.as_ref().expect("f16"),
                NrQcPipeKind::F16Z384 => self.ldpc_qc_f16_z384_pipeline.as_ref().expect("f16"),
            };
            let wanted_bg = (
                pipe_kind,
                p_key,
                cache.llr_byte_cap,
                cache.bits_cap,
                cache.conv_cap,
                cache.c2v_byte_cap,
            );
            if cache.bg_key != Some(wanted_bg) {
                let params_buf = cache.params_buf.as_ref().expect("params");
                let proto_buf = cache.proto_buf.as_ref().expect("proto");
                let llr_buf = cache.llr_buf.as_ref().expect("llr");
                let out_bits_buf = cache.out_bits_buf.as_ref().expect("bits");
                let out_conv_buf = cache.out_conv_buf.as_ref().expect("conv");
                let g_c2v_buf = cache.g_c2v_buf.as_ref().expect("c2v");
                cache.bind_group =
                    Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("nr_qc_bg_cached"),
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: params_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: proto_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: llr_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: out_bits_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: out_conv_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: g_c2v_buf.as_entire_binding(),
                            },
                        ],
                    }));
                cache.bg_key = Some(wanted_bg);
            }
        }

        let params_val = NrQcParams {
            z: proto.z as u32,
            k: proto.k as u32,
            k_ldpc: proto.k_ldpc as u32,
            n_tx: proto.n_tx as u32,
            n_core: proto.n_core as u32,
            m_b: proto.m_b_used as u32,
            num_codewords: num_codewords as u32,
            max_iters,
            norm_factor,
            llr_scale,
            input_mode,
            words_per_cw: words_per_cw as u32,
            off_col_ptr: proto.off_col_ptr,
            off_col_edges: proto.off_col_edges,
            _pad0: 0,
            _pad1: 0,
        };
        let params_bytes: [u8; std::mem::size_of::<NrQcParams>()] = bytemuck::cast(params_val);
        if cache.last_params != Some(params_bytes) {
            let params_buf = cache.params_buf.as_ref().expect("params");
            self.queue.write_buffer(params_buf, 0, &params_bytes);
            cache.last_params = Some(params_bytes);
        }

        let pipe: &wgpu::ComputePipeline = if use_jit {
            let (jk, _, _, _, _) = cache.jit_bg_key.expect("jit_bg_key");
            &cache.jit_pipelines.get(&jk).expect("jit pipe").0
        } else {
            let (pk, _, _, _, _, _) = cache.bg_key.expect("bg_key");
            match pk {
                NrQcPipeKind::Z32 => &self.ldpc_qc_z32_pipeline,
                NrQcPipeKind::Z128 => &self.ldpc_qc_z128_pipeline,
                NrQcPipeKind::Z256 => &self.ldpc_qc_z256_pipeline,
                NrQcPipeKind::Pk2Z32 => self.ldpc_qc_pk2_z32_pipeline.as_ref().expect("f16"),
                NrQcPipeKind::Pk2Z96 => self.ldpc_qc_pk2_z96_pipeline.as_ref().expect("f16"),
                NrQcPipeKind::Pk2Z192 => self.ldpc_qc_pk2_z192_pipeline.as_ref().expect("f16"),
                NrQcPipeKind::Pk2Z256 => self.ldpc_qc_pk2_z256_pipeline.as_ref().expect("f16"),
                NrQcPipeKind::F16Z384 => self.ldpc_qc_f16_z384_pipeline.as_ref().expect("f16"),
            }
        };
        let bg = if use_jit {
            cache.jit_bind_group.as_ref().expect("jit_bind_group")
        } else {
            cache.bind_group.as_ref().expect("bind_group")
        };

        let llr_buf = cache.llr_buf.as_ref().expect("llr");
        let llr_upload = cache.llr_upload_staging.as_ref().expect("llr_upload");
        let out_bits_buf = cache.out_bits_buf.as_ref().expect("bits");
        let out_conv_buf = cache.out_conv_buf.as_ref().expect("conv");
        let bits_staging = cache.bits_staging.as_ref().expect("bits_staging");
        let conv_staging = cache.conv_staging.as_ref().expect("conv_staging");
        // Upload LLRs: for large payloads (> 8 MB), use persistent MAP_WRITE staging to avoid
        // wgpu's StagingBelt allocating/freeing huge temporary Vulkan buffers on every call.
        let use_persistent_upload = aligned_llr_bytes > 8 * 1024 * 1024;
        if use_persistent_upload {
            let up_slice = llr_upload.slice(..aligned_llr_bytes as u64);
            let (tx_u, rx_u) = std::sync::mpsc::channel();
            up_slice.map_async(wgpu::MapMode::Write, move |res| {
                let _ = tx_u.send(res);
            });
            self.sync()?;
            rx_u.recv()
                .context("NR QC-LDPC upload map channel closed")?
                .context("NR QC-LDPC upload map_async failed")?;
            {
                let mut view = up_slice
                    .get_mapped_range_mut()
                    .context("Failed to map NR QC-LDPC upload buffer")?;
                view.slice(..raw_llr_bytes.len())
                    .copy_from_slice(raw_llr_bytes);
                if aligned_llr_bytes > raw_llr_bytes.len() {
                    view.slice(raw_llr_bytes.len()..aligned_llr_bytes).fill(0);
                }
            }
            llr_upload.unmap();
        } else {
            let main_len = (raw_llr_bytes.len() / 4) * 4;
            if main_len > 0 {
                self.queue
                    .write_buffer(llr_buf, 0, &raw_llr_bytes[..main_len]);
            }
            if main_len < raw_llr_bytes.len() {
                let mut tail = [0u8; 4];
                let rem = raw_llr_bytes.len() - main_len;
                tail[..rem].copy_from_slice(&raw_llr_bytes[main_len..]);
                self.queue.write_buffer(llr_buf, main_len as u64, &tail);
            }
        }

        let bits_bytes = (total_bit_words * 4) as u64;
        let conv_bytes = (num_codewords * 4) as u64;

        let (compute_time, readback_time, gpu_kernel_time) = if warmup {
            if use_persistent_upload {
                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("nr-qc-upload"),
                    });
                enc.copy_buffer_to_buffer(llr_upload, 0, llr_buf, 0, aligned_llr_bytes as u64);
                self.queue.submit(Some(enc.finish()));
            }
            self.sync()?;
            let dispatch = |record_ts: bool| -> Result<(Duration, Option<Duration>)> {
                let use_ts = record_ts && self.timestamp_query_set.is_some();
                let t0 = Instant::now();
                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("nr-qc-ldpc"),
                    });
                {
                    let ts_writes = if use_ts {
                        self.timestamp_query_set.as_ref().map(|qs| {
                            wgpu::ComputePassTimestampWrites {
                                query_set: qs,
                                beginning_of_pass_write_index: Some(0),
                                end_of_pass_write_index: Some(1),
                            }
                        })
                    } else {
                        None
                    };
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("nr-qc-ldpc-pass"),
                        timestamp_writes: ts_writes,
                    });
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(workgroups, 1, 1);
                }
                if use_ts {
                    let qs = self.timestamp_query_set.as_ref().expect("qs");
                    let rbuf = self.timestamp_resolve_buf.as_ref().expect("rbuf");
                    let sbuf = self.timestamp_staging_buf.as_ref().expect("sbuf");
                    enc.resolve_query_set(qs, 0..2, rbuf, 0);
                    enc.copy_buffer_to_buffer(rbuf, 0, sbuf, 0, 16);
                }
                self.queue.submit(Some(enc.finish()));
                self.sync()?;
                let wall_dt = t0.elapsed();
                let gpu_dt = if use_ts {
                    let sbuf = self.timestamp_staging_buf.as_ref().expect("sbuf");
                    let sl = sbuf.slice(..16);
                    let (tx_t, rx_t) = std::sync::mpsc::channel();
                    sl.map_async(wgpu::MapMode::Read, move |res| {
                        let _ = tx_t.send(res);
                    });
                    self.sync()?;
                    rx_t.recv()
                        .context("GPU timestamp channel closed")?
                        .context("GPU timestamp map_async failed")?;
                    let dt = {
                        let data = sl
                            .get_mapped_range()
                            .context("Failed to map GPU timestamp buffer")?;
                        let ts = bytemuck::cast_slice::<u8, u64>(&data);
                        let ticks = ts[1].saturating_sub(ts[0]);
                        Duration::from_secs_f64(
                            (ticks as f64) * (self.timestamp_period_ns as f64) * 1e-9,
                        )
                    };
                    sbuf.unmap();
                    Some(dt)
                } else {
                    None
                };
                Ok((wall_dt, gpu_dt))
            };
            for _ in 0..3 {
                let _ = dispatch(false)?;
            }
            let mut s_wall = [Duration::ZERO; 5];
            let mut s_gpu = Vec::with_capacity(5);
            for slot in &mut s_wall {
                let (wdt, gdt) = dispatch(true)?;
                *slot = wdt;
                if let Some(g) = gdt {
                    s_gpu.push(g);
                }
            }
            s_wall.sort_unstable();
            s_gpu.sort_unstable();
            let med_gpu = if s_gpu.len() == 5 {
                Some(s_gpu[2])
            } else {
                None
            };
            let tr = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("nr-qc-copy"),
                });
            enc.copy_buffer_to_buffer(out_bits_buf, 0, bits_staging, 0, bits_bytes);
            enc.copy_buffer_to_buffer(out_conv_buf, 0, conv_staging, 0, conv_bytes);
            self.queue.submit(Some(enc.finish()));
            (s_wall[2], tr.elapsed(), med_gpu)
        } else {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("nr-qc-ldpc-fused"),
                });
            if use_persistent_upload {
                enc.copy_buffer_to_buffer(llr_upload, 0, llr_buf, 0, aligned_llr_bytes as u64);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            enc.copy_buffer_to_buffer(out_bits_buf, 0, bits_staging, 0, bits_bytes);
            enc.copy_buffer_to_buffer(out_conv_buf, 0, conv_staging, 0, conv_bytes);
            self.queue.submit(Some(enc.finish()));
            (t0.elapsed(), Duration::ZERO, None)
        };

        let tr_map = Instant::now();
        let b_slice = bits_staging.slice(..bits_bytes);
        let c_slice = conv_staging.slice(..conv_bytes);
        let (tx_b, rx_b) = std::sync::mpsc::channel();
        let (tx_c, rx_c) = std::sync::mpsc::channel();
        b_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx_b.send(res);
        });
        c_slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx_c.send(res);
        });
        self.sync()?;
        rx_b.recv()
            .context("NR QC-LDPC bits readback channel closed")?
            .context("NR QC-LDPC bits map_async failed")?;
        rx_c.recv()
            .context("NR QC-LDPC conv readback channel closed")?
            .context("NR QC-LDPC conv map_async failed")?;

        let b_data = b_slice
            .get_mapped_range()
            .context("Failed to map NR QC-LDPC bits")?;
        let packed_bits: Vec<u32> = bytemuck::cast_slice::<u8, u32>(&b_data).to_vec();
        drop(b_data);
        bits_staging.unmap();

        let c_data = c_slice
            .get_mapped_range()
            .context("Failed to map NR QC-LDPC conv")?;
        let converged: Vec<bool> = bytemuck::cast_slice::<u8, u32>(&c_data)
            .iter()
            .map(|&c| c != 0)
            .collect();
        drop(c_data);
        conv_staging.unmap();

        let map_elapsed = tr_map.elapsed();
        let (final_compute, final_readback) = if warmup {
            (compute_time, readback_time + map_elapsed)
        } else {
            (compute_time + map_elapsed, Duration::ZERO)
        };

        Ok(GpuLdpcPackedOutput {
            packed_bits,
            words_per_cw,
            converged,
            compute_time: final_compute,
            readback_time: final_readback,
            gpu_kernel_time,
        })
    }

    /// Run batched GPU 5G NR OFDM DMRS LS + Frequency-Domain Wiener/LMMSE Channel Estimation.
    #[allow(clippy::too_many_arguments)]
    pub fn estimate_ofdm_channel_batch(
        &self,
        y_pilots: &[f32],
        pilot_mat: &[f32],
        w_freq: &[f32],
        m_rx: usize,
        n_tx: usize,
        l_pilots: usize,
        n_pilots: usize,
        n_sc: usize,
        num_slots: usize,
        inv_pilot_energy: f32,
        real_scale: f32,
        warmup: bool,
    ) -> Result<GpuChestOutput> {
        let total_sp = num_slots * n_pilots;
        let total_sk = num_slots * n_sc;
        ensure!(total_sp <= 65_535 && total_sk <= 65_535);
        ensure!(y_pilots.len() == total_sp * m_rx * l_pilots * 2);
        ensure!(pilot_mat.len() == n_tx * l_pilots * 2);
        ensure!(w_freq.len() == n_sc * n_pilots * 2);

        let y_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ch_y_pilots"),
                contents: bytemuck::cast_slice(y_pilots),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let p_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ch_pilot_mat"),
                contents: bytemuck::cast_slice(pilot_mat),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let w_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ch_w_freq"),
                contents: bytemuck::cast_slice(w_freq),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let h_ls_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ch_h_ls"),
            size: (total_sp * m_rx * n_tx * 2 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let h_est_len = total_sk * m_rx * n_tx * 2;
        let h_est_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ch_h_est"),
            size: (h_est_len * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let a_est_len = total_sk * (2 * m_rx) * (2 * n_tx);
        let a_est_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ch_a_est"),
            size: (a_est_len * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let ch_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ch_params"),
                contents: bytemuck::bytes_of(&ChestParams {
                    m_rx: m_rx as u32,
                    n_tx: n_tx as u32,
                    l_pilots: l_pilots as u32,
                    n_pilots: n_pilots as u32,
                    n_sc: n_sc as u32,
                    num_slots: num_slots as u32,
                    inv_pilot_energy,
                    real_scale,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let ls_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ch_ls_bg"),
            layout: &self.chest_ls_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ch_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: p_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: h_ls_buf.as_entire_binding(),
                },
            ],
        });
        let interp_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ch_interp_bg"),
            layout: &self.chest_interp_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ch_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: h_ls_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: h_est_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: a_est_buf.as_entire_binding(),
                },
            ],
        });

        let dispatch = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ofdm-chest"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.chest_ls_pipeline);
                pass.set_bind_group(0, &ls_bg, &[]);
                pass.dispatch_workgroups(total_sp as u32, 1, 1);

                pass.set_pipeline(&self.chest_interp_pipeline);
                pass.set_bind_group(0, &interp_bg, &[]);
                pass.dispatch_workgroups(total_sk as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let compute_time = if warmup {
            for _ in 0..3 {
                let _ = dispatch()?;
            }
            let mut s = [Duration::ZERO; 5];
            for slot in &mut s {
                *slot = dispatch()?;
            }
            s.sort_unstable();
            s[2]
        } else {
            dispatch()?
        };

        let tr = Instant::now();
        let h_est_c = self.readback_vec::<f32>(&h_est_buf, h_est_len)?;
        let a_est_real = self.readback_vec::<f32>(&a_est_buf, a_est_len)?;
        let readback_time = tr.elapsed();

        Ok(GpuChestOutput {
            h_est_c,
            a_est_real,
            compute_time,
            readback_time,
        })
    }

    /// Fused end-to-end GPU-resident 5G OFDM PHY Receiver:
    ///   Stage 1: GPU DMRS LS + Frequency-Domain Wiener/LMMSE Channel Estimation (or perfect CSI override)
    ///   Stage 2: GPU Soft-Output MIMO Detection (Slot-MMSE / Slot-VAMP / Cholesky-EP)
    ///   Stage 3: GPU Wideband Frequency Deinterleave + Normalized Min-Sum LDPC BP Decoding
    ///
    /// Zero host/CPU round-trips between Stage 1, Stage 2, and Stage 3!
    #[allow(clippy::too_many_arguments)]
    pub fn run_phy_slot_rx(
        &self,
        y_pilots: &[f32],
        pilot_mat: &[f32],
        w_freq: &[f32],
        y_data_real: &[f32],
        graph: &LdpcGraphCsr,
        cfg: &PhySlotConfig,
        override_a_real: Option<&[f32]>,
    ) -> Result<GpuPhyRxOutput> {
        let m_real = 2 * cfg.m_rx;
        let n_real = 2 * cfg.n_tx;
        let num_channels = cfg.num_slots * cfg.n_sc;
        let num_symbols = num_channels * cfg.syms_per_slot;
        let bpr = cfg.constellation.bits_per_real();
        let bits_per_sym = n_real * bpr;
        let total_bits = num_symbols * bits_per_sym;
        let n_code = cfg.sc_per_cw * bits_per_sym;
        ensure!(cfg.n_sc.is_multiple_of(cfg.sc_per_cw));
        ensure!(
            graph.n == n_code,
            "LDPC graph N={} != sc_per_cw*bits_per_sym={}",
            graph.n,
            n_code
        );
        ensure!((2..=64).contains(&n_real) && n_real.is_multiple_of(2));
        ensure!(num_channels <= 65_535 && num_symbols <= 65_535);
        let num_codewords = total_bits / n_code;
        ensure!(num_codewords <= 65_535);

        let total_sp = cfg.num_slots * cfg.n_pilots;
        let h_est_len = num_channels * cfg.m_rx * cfg.n_tx * 2;
        let a_est_len = num_channels * m_real * n_real;

        let y_pilots_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("phy_yp"),
                contents: bytemuck::cast_slice(y_pilots),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let p_mat_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("phy_p"),
                contents: bytemuck::cast_slice(pilot_mat),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let w_freq_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("phy_w"),
                contents: bytemuck::cast_slice(w_freq),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let h_ls_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phy_hls"),
            size: (total_sp * cfg.m_rx * cfg.n_tx * 2 * 4).max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let h_est_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phy_hest"),
            size: (h_est_len * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let a_buf = if let Some(a_perfect) = override_a_real {
            ensure!(a_perfect.len() == a_est_len);
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("phy_a_perfect"),
                    contents: bytemuck::cast_slice(a_perfect),
                    usage: wgpu::BufferUsages::STORAGE,
                })
        } else {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("phy_a_est"),
                size: (a_est_len * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };

        let y_data_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("phy_ydata"),
                contents: bytemuck::cast_slice(y_data_real),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let g_bytes = (num_channels * n_real * n_real * 4) as u64;
        let g_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phy_g"),
            size: g_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let a_work_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phy_aw"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let v_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phy_v"),
            size: g_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let lam_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phy_lam"),
            size: (num_channels * n_real * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let b_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phy_b"),
            size: (num_symbols * n_real * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let mimo_bits_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phy_mbits"),
            size: (total_bits * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let mimo_llrs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phy_mllrs"),
            size: (total_bits * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let cw_llrs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phy_cwllrs"),
            size: (total_bits * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let (packed_graph, off_ev, off_vp, off_ve) = graph.pack_u32();
        let graph_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("phy_graph"),
                contents: bytemuck::cast_slice(&packed_graph),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let words_per_cw = n_code.div_ceil(32);
        let total_bit_words = num_codewords * words_per_cw;
        let dec_bits_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phy_dbits"),
            size: (total_bit_words * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let dec_conv_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phy_dconv"),
            size: (num_codewords * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Uniforms
        let ch_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("phy_chp"),
                contents: bytemuck::bytes_of(&ChestParams {
                    m_rx: cfg.m_rx as u32,
                    n_tx: cfg.n_tx as u32,
                    l_pilots: cfg.l_pilots as u32,
                    n_pilots: cfg.n_pilots as u32,
                    n_sc: cfg.n_sc as u32,
                    num_slots: cfg.num_slots as u32,
                    inv_pilot_energy: cfg.inv_pilot_energy,
                    real_scale: cfg.real_scale,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let gram_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("phy_gp"),
                contents: bytemuck::bytes_of(&GramParams {
                    m: m_real as u32,
                    n: n_real as u32,
                    num_channels: num_channels as u32,
                    num_symbols: num_symbols as u32,
                    syms_per_channel: cfg.syms_per_slot as u32,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let eig_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("phy_ep"),
                contents: bytemuck::bytes_of(&EigParams {
                    n: n_real as u32,
                    num_channels: num_channels as u32,
                    max_sweeps: 10,
                    _pad0: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let slot_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("phy_sp"),
                contents: bytemuck::bytes_of(&SlotParams {
                    m: m_real as u32,
                    n: n_real as u32,
                    num_channels: num_channels as u32,
                    syms_per_channel: cfg.syms_per_slot as u32,
                    constellation_id: cfg.constellation.gpu_id(),
                    max_iters: 24,
                    sigma_w2: cfg.sigma_w2,
                    _pad0: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let ep_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("phy_epp"),
                contents: bytemuck::bytes_of(&EpParams {
                    m: m_real as u32,
                    n: n_real as u32,
                    num_symbols: num_symbols as u32,
                    syms_per_channel: cfg.syms_per_slot as u32,
                    constellation_id: cfg.constellation.gpu_id(),
                    ep_iters: 10,
                    sigma_w2: cfg.sigma_w2,
                    damping: 0.75,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let deint_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("phy_dp"),
                contents: bytemuck::bytes_of(&DeinterleaveParams {
                    num_slots: cfg.num_slots as u32,
                    n_sc: cfg.n_sc as u32,
                    syms_per_slot: cfg.syms_per_slot as u32,
                    bits_per_sym: bits_per_sym as u32,
                    sc_per_cw: cfg.sc_per_cw as u32,
                    total_bits: total_bits as u32,
                    _pad0: 0,
                    _pad1: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let ldpc_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("phy_lp"),
                contents: bytemuck::bytes_of(&LdpcParams {
                    n: graph.n as u32,
                    m: graph.m as u32,
                    num_edges: graph.num_edges as u32,
                    num_codewords: num_codewords as u32,
                    max_iters: cfg.ldpc_iters,
                    norm_factor: cfg.ldpc_norm,
                    off_edge_var: off_ev,
                    off_var_ptr: off_vp,
                    off_var_edges: off_ve,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        // Bind groups
        let ls_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("phy_lsbg"),
            layout: &self.chest_ls_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ch_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: y_pilots_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: p_mat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: h_ls_buf.as_entire_binding(),
                },
            ],
        });
        let interp_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("phy_ibg"),
            layout: &self.chest_interp_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ch_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: w_freq_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: h_ls_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: h_est_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: a_buf.as_entire_binding(),
                },
            ],
        });
        let gram_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("phy_gbg"),
            layout: &self.gram_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gram_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: g_buf.as_entire_binding(),
                },
            ],
        });
        let rhs_slot_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("phy_rbg"),
            layout: &self.rhs_slot_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gram_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: y_data_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b_buf.as_entire_binding(),
                },
            ],
        });
        let (eig_pipe, eig_bg) = self.make_eig_pipeline_and_bg(
            n_real,
            &eig_params,
            &g_buf,
            &a_work_buf,
            &v_buf,
            &lam_buf,
        );
        let slot_mmse_pipe = if n_real <= 32 {
            &self.slot_mmse_fast32_pipeline
        } else {
            &self.slot_mmse_pipeline
        };
        let slot_vamp_pipe = if n_real <= 32 {
            &self.slot_vamp_fast32_pipeline
        } else {
            &self.slot_vamp_pipeline
        };
        let (ep_pipe, ep_wg) = self.ep_pipeline_and_wg(n_real, num_symbols, cfg.syms_per_slot)?;
        let slot_det_pipe = match cfg.detector {
            PhyDetectorKind::SlotMmse => slot_mmse_pipe,
            PhyDetectorKind::SlotVamp => slot_vamp_pipe,
            PhyDetectorKind::Ep => &ep_pipe,
        };
        let slot_det_bg = if cfg.detector == PhyDetectorKind::Ep {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("phy_epbg"),
                layout: &ep_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ep_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: g_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: b_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: mimo_bits_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: mimo_llrs_buf.as_entire_binding(),
                    },
                ],
            })
        } else {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("phy_sdetbg"),
                layout: &slot_det_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: slot_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: v_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: lam_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: b_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: mimo_bits_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: mimo_llrs_buf.as_entire_binding(),
                    },
                ],
            })
        };
        let deint_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("phy_deintbg"),
            layout: &self.deinterleave_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: deint_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mimo_llrs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cw_llrs_buf.as_entire_binding(),
                },
            ],
        });

        let use_fast640_ldpc = graph.n <= 640 && graph.num_edges <= 2560;
        let use_lds_ldpc = graph.n <= 1024 && graph.num_edges <= 4608;
        let (ldpc_pipe, ldpc_bg, _gp_keep, _gc_keep) = if use_fast640_ldpc {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("phy_ldpc_fast640"),
                layout: &self.ldpc_fast640_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ldpc_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: graph_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: cw_llrs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: dec_bits_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: dec_conv_buf.as_entire_binding(),
                    },
                ],
            });
            (&self.ldpc_fast640_pipeline, bg, None, None)
        } else if use_lds_ldpc {
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("phy_ldpc_lds"),
                layout: &self.ldpc_lds_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ldpc_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: graph_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: cw_llrs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: dec_bits_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: dec_conv_buf.as_entire_binding(),
                    },
                ],
            });
            (&self.ldpc_lds_pipeline, bg, None, None)
        } else {
            let g_post = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("phy_gpost"),
                size: (total_bits * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let g_c2v = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("phy_gc2v"),
                size: (num_codewords * graph.num_edges * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("phy_ldpc_glob"),
                layout: &self.ldpc_global_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ldpc_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: graph_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: cw_llrs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: dec_bits_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: dec_conv_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: g_post.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: g_c2v.as_entire_binding(),
                    },
                ],
            });
            (&self.ldpc_global_pipeline, bg, Some(g_post), Some(g_c2v))
        };

        let run_chest = || -> Result<Duration> {
            if override_a_real.is_some() {
                return Ok(Duration::ZERO);
            }
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("phy-chest"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.chest_ls_pipeline);
                pass.set_bind_group(0, &ls_bg, &[]);
                pass.dispatch_workgroups(total_sp as u32, 1, 1);

                pass.set_pipeline(&self.chest_interp_pipeline);
                pass.set_bind_group(0, &interp_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let run_mimo = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("phy-mimo"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.gram_pipeline);
                pass.set_bind_group(0, &gram_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);

                if cfg.detector != PhyDetectorKind::Ep {
                    pass.set_pipeline(eig_pipe);
                    pass.set_bind_group(0, &eig_bg, &[]);
                    pass.dispatch_workgroups(num_channels as u32, 1, 1);
                }

                pass.set_pipeline(&self.rhs_slot_pipeline);
                pass.set_bind_group(0, &rhs_slot_bg, &[]);
                pass.dispatch_workgroups(num_channels as u32, 1, 1);

                pass.set_pipeline(slot_det_pipe);
                pass.set_bind_group(0, &slot_det_bg, &[]);
                let wg = if cfg.detector == PhyDetectorKind::Ep {
                    ep_wg
                } else {
                    num_channels as u32
                };
                pass.dispatch_workgroups(wg, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let run_ldpc = || -> Result<Duration> {
            let t0 = Instant::now();
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("phy-ldpc"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.deinterleave_pipeline);
                pass.set_bind_group(0, &deint_bg, &[]);
                pass.dispatch_workgroups((total_bits as u32).div_ceil(128), 1, 1);

                pass.set_pipeline(ldpc_pipe);
                pass.set_bind_group(0, &ldpc_bg, &[]);
                pass.dispatch_workgroups(num_codewords as u32, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
            self.sync()?;
            Ok(t0.elapsed())
        };

        let time_stage = |f: &dyn Fn() -> Result<Duration>| -> Result<Duration> {
            if !cfg.warmup {
                return f();
            }
            for _ in 0..3 {
                let _ = f()?;
            }
            let mut samples = [Duration::ZERO; 5];
            for s in &mut samples {
                *s = f()?;
            }
            samples.sort_unstable();
            Ok(samples[2])
        };

        let chest_time = time_stage(&run_chest)?;
        let mimo_time = time_stage(&run_mimo)?;
        let ldpc_time = time_stage(&run_ldpc)?;

        let tr = Instant::now();
        let (dec_bits_packed, dec_conv_u32) = self.readback_pair::<u32, u32>(
            &dec_bits_buf,
            total_bit_words,
            &dec_conv_buf,
            num_codewords,
        )?;
        let cw_llrs = self.readback_vec::<f32>(&cw_llrs_buf, total_bits)?;
        let h_est_c = if override_a_real.is_none() {
            self.readback_vec::<f32>(&h_est_buf, h_est_len)?
        } else {
            Vec::new()
        };
        let readback_time = tr.elapsed();

        Ok(GpuPhyRxOutput {
            decoded_bits: unpack_ldpc_bits(&dec_bits_packed, num_codewords, n_code),
            converged: dec_conv_u32.into_iter().map(|c| c != 0).collect(),
            h_est_c,
            cw_llrs,
            chest_time,
            mimo_time,
            ldpc_time,
            readback_time,
        })
    }

    /// Fused 1-submit GPU 3GPP TS 38.212 HARQ slot decode:
    /// `Bit De-Interleave (Qm) -> Circular-Buffer RV0-RV3 HARQ Combine (persistent VRAM per PID)
    ///  -> JIT Layered QC-LDPC -> Inline GPU CRC-24A/B/16 & optional OAI MSB-first packing`.
    pub fn decode_nr_ldpc_harq_slot(
        &self,
        in_f_i16: &[i16],
        cfg: &NrHarqSlotConfig,
    ) -> Result<GpuHarqSlotOutput> {
        let c_cbs = cfg.num_cbs;
        anyhow::ensure!(c_cbs > 0, "num_cbs must be > 0");
        anyhow::ensure!(
            cfg.first_r_e2 <= c_cbs,
            "first_r_e2 ({}) exceeds num_cbs ({})",
            cfg.first_r_e2,
            c_cbs
        );
        let q_m = cfg.q_m.max(1);
        let expected_e = cfg.first_r_e2 * cfg.e1 + (c_cbs - cfg.first_r_e2) * cfg.e2;
        anyhow::ensure!(
            in_f_i16.len() == expected_e,
            "in_f_i16 length {} does not match expected TB LLR count {}",
            in_f_i16.len(),
            expected_e
        );
        anyhow::ensure!(
            (cfg.first_r_e2 == 0 || cfg.e1.is_multiple_of(q_m))
                && (cfg.first_r_e2 == c_cbs || cfg.e2.is_multiple_of(q_m)),
            "E1/E2 must be multiples of modulation order Q_m={q_m}"
        );

        let geo = crate::nr_harq::NrHarqGeometry::try_new(
            cfg.bg,
            cfg.z,
            cfg.k_prime,
            c_cbs,
            cfg.rv_idx,
            cfg.tbs_lbrm,
        )
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid 3GPP TS 38.212 HARQ geometry (bg={:?}, z={}, k_prime={}, C={}, rv={}, lbrm={})",
                cfg.bg,
                cfg.z,
                cfg.k_prime,
                c_cbs,
                cfg.rv_idx,
                cfg.tbs_lbrm
            )
        })?;

        let max_e = if cfg.first_r_e2 == 0 {
            cfg.e2
        } else if cfg.first_r_e2 == c_cbs {
            cfg.e1
        } else {
            cfg.e1.max(cfg.e2)
        };
        let active_raw = if cfg.clear_harq && (cfg.rv_idx & 3) == 0 {
            max_e.min(geo.eff_len).max(cfg.k_prime)
        } else {
            geo.eff_len
        };
        let max_possible_ntx = geo.n_mother - geo.f_len;
        let n_tx_ldpc = active_raw.next_multiple_of(4).min(max_possible_ntx);
        anyhow::ensure!(
            n_tx_ldpc.is_multiple_of(4) && n_tx_ldpc >= cfg.k_prime,
            "HARQ n_tx_ldpc={n_tx_ldpc} must be a multiple of 4 and >= k_prime={}",
            cfg.k_prime
        );

        let proto =
            crate::nr_ldpc::NrQcProto::try_new_with_z(cfg.bg, cfg.z, cfg.k_prime, n_tx_ldpc)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Failed to construct NrQcProto(bg={:?}, z={}, k_prime={}, n_tx={})",
                        cfg.bg,
                        cfg.z,
                        cfg.k_prime,
                        n_tx_ldpc
                    )
                })?;

        let harq_stride_u32 = geo.eff_len.div_ceil(2);
        let harq_bytes = c_cbs * harq_stride_u32 * 4;
        let n_tx_ldpc_u32 = n_tx_ldpc / 4;
        let total_words_per_cb = geo.eff_len.div_ceil(4).max(n_tx_ldpc_u32);
        let ldpc_llr_bytes = c_cbs * n_tx_ldpc;
        let words_per_cb = cfg.k_prime.div_ceil(32);
        let total_bit_words = c_cbs * words_per_cb;
        let oai_bytes_per_cb = if cfg.oai_msb_bytes { geo.k_full / 8 } else { 0 };
        let oai_words_per_cb = if cfg.oai_msb_bytes {
            oai_bytes_per_cb.div_ceil(4)
        } else {
            0
        };
        let oai_total_words = (c_cbs * oai_words_per_cb).max(1);

        let t0 = Instant::now();
        let mut cache = self.nr_qc_cache.lock().unwrap();
        let mut hcache = self.harq_cache.lock().unwrap();

        // Ensure persistent VRAM HARQ buffer for harq_pid
        let need_new_harq = match hcache.harq_pool.get(&cfg.harq_pid) {
            Some((_, cap)) => *cap < harq_bytes,
            None => true,
        };
        if need_new_harq {
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_harq_pid_buf"),
                size: harq_bytes.max(4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            hcache.harq_pool.insert(cfg.harq_pid, (buf, harq_bytes));
        }

        // Ensure input f buffer (packed i16 -> 4-byte aligned)
        let in_f_bytes = (in_f_i16.len() * 2).next_multiple_of(4).max(4);
        if hcache.in_f_byte_cap < in_f_bytes {
            hcache.in_f_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_harq_in_f_buf"),
                size: in_f_bytes as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            hcache.in_f_byte_cap = in_f_bytes;
        }
        if hcache.dematch_params_buf.is_none() {
            hcache.dematch_params_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_harq_dematch_params"),
                size: std::mem::size_of::<HarqDematchParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if hcache.crc_params_buf.is_none() {
            hcache.crc_params_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_crc_params"),
                size: std::mem::size_of::<CrcParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if hcache.crc_pass_cap < c_cbs {
            hcache.crc_pass_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_crc_pass_buf"),
                size: (c_cbs * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            hcache.crc_pass_staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_crc_pass_staging"),
                size: (c_cbs * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            hcache.crc_pass_cap = c_cbs;
        }
        if hcache.oai_out_word_cap < oai_total_words {
            hcache.oai_out_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_oai_out_buf"),
                size: (oai_total_words * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            hcache.oai_out_staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_oai_out_staging"),
                size: (oai_total_words * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            hcache.oai_out_word_cap = oai_total_words;
        }

        // Ensure shared NR QC-LDPC cache buffers
        if cache.params_buf.is_none() {
            cache.params_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_qc_params_cached"),
                size: std::mem::size_of::<NrQcParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if cache.llr_byte_cap < ldpc_llr_bytes {
            cache.llr_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_qc_in_llrs_cached"),
                size: ldpc_llr_bytes.max(4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            cache.llr_upload_staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_qc_in_llrs_upload_staging"),
                size: ldpc_llr_bytes.max(4) as u64,
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            cache.llr_byte_cap = ldpc_llr_bytes;
            cache.bg_key = None;
            cache.jit_bg_key = None;
        }
        if cache.bits_cap < total_bit_words {
            cache.out_bits_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_qc_out_bits_cached"),
                size: (total_bit_words * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            cache.bits_staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_qc_bits_staging_cached"),
                size: (total_bit_words * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            cache.bits_cap = total_bit_words;
            cache.bg_key = None;
            cache.jit_bg_key = None;
        }
        if cache.conv_cap < c_cbs {
            cache.out_conv_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_qc_out_conv_cached"),
                size: (c_cbs * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            cache.conv_staging = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nr_qc_conv_staging_cached"),
                size: (c_cbs * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            cache.conv_cap = c_cbs;
            cache.bg_key = None;
            cache.jit_bg_key = None;
        }

        // Select / JIT-compile the 5G NR QC-LDPC pipeline (reusing nr_qc_cache!)
        let core_elems = proto.n_core * proto.z;
        let wg_needed = (proto.z.next_multiple_of(32) as u32).max(32);
        let use_jit = self.info.has_shader_f16
            && wg_needed <= self.info.max_workgroup_size_x
            && proto.z <= 384;
        let ldpc_workgroups: u32;
        if use_jit {
            let max_lds_bytes = (self.info.max_workgroup_storage_kb as usize) * 1024;
            let can_par2_v2 = proto.z.is_multiple_of(2)
                && proto.z >= 384
                && (18..=32).contains(&proto.m_b_used)
                && ((proto.z / 2).next_multiple_of(32) as u32 * 2)
                    <= self.info.max_workgroup_size_x;
            let can_par2 = (wg_needed * 2) <= self.info.max_workgroup_size_x
                && (proto.m_b_used >= 12
                    || (proto.bg == crate::nr_ldpc::NrBaseGraph::Bg1 && proto.m_b_used >= 4));
            let jit_mode = if c_cbs <= 64 {
                if can_par2_v2 {
                    NrQcJitMode::Pk1Par2Vec2
                } else if can_par2 {
                    NrQcJitMode::Pk1Par2
                } else {
                    NrQcJitMode::Pk1
                }
            } else {
                NrQcJitMode::Pk2
            };
            let jit_key = NrQcJitKey {
                bg: proto.bg,
                k: proto.k,
                n_tx: proto.n_tx,
                z: proto.z,
                mode: jit_mode,
                is_i8: true,
                use_subgroups: self.info.has_subgroups,
            };
            if let std::collections::hash_map::Entry::Vacant(e) = cache.jit_pipelines.entry(jit_key)
            {
                let prog = generate_nr_qc_wgsl(
                    &proto,
                    jit_mode,
                    true,
                    self.info.has_subgroups,
                    max_lds_bytes,
                );
                let label = format!(
                    "nr_qc_harq_jit_{:?}_z{}_k{}_n{}_{:?}",
                    proto.bg, proto.z, proto.k, proto.n_tx, jit_mode
                );
                let module = pollster::block_on(compile_wgsl(&self.device, &label, &prog.wgsl))?;
                let pipe = self
                    .device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(&label),
                        layout: None,
                        module: &module,
                        entry_point: Some(prog.entry_point),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    });
                e.insert((pipe, prog));
            }
            let (cw_per_wg, n_spill_cols) = {
                let (_, prog) = cache.jit_pipelines.get(&jit_key).expect("jit prog");
                (prog.cw_per_wg as usize, prog.n_spill_cols)
            };
            ldpc_workgroups = c_cbs.div_ceil(cw_per_wg) as u32;
            let elem_bytes = if cw_per_wg == 2 { 4usize } else { 2usize };
            let spill_bytes = if n_spill_cols > 0 {
                (ldpc_workgroups as usize) * n_spill_cols * proto.z * elem_bytes
            } else {
                0
            };
            if spill_bytes > cache.spill_byte_cap {
                cache.spill_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("nr_qc_jit_spill_cached"),
                    size: spill_bytes as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }));
                cache.spill_byte_cap = spill_bytes;
                cache.jit_bg_key = None;
            }
            let wanted_jbg = (
                jit_key,
                cache.llr_byte_cap,
                cache.bits_cap,
                cache.conv_cap,
                if n_spill_cols > 0 {
                    cache.spill_byte_cap
                } else {
                    0
                },
            );
            if cache.jit_bg_key != Some(wanted_jbg) {
                let (pipe, _) = cache.jit_pipelines.get(&jit_key).expect("jit pipe");
                let mut entries = vec![
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: cache.params_buf.as_ref().unwrap().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cache.llr_buf.as_ref().unwrap().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: cache.out_bits_buf.as_ref().unwrap().as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: cache.out_conv_buf.as_ref().unwrap().as_entire_binding(),
                    },
                ];
                if n_spill_cols > 0 {
                    entries.push(wgpu::BindGroupEntry {
                        binding: 4,
                        resource: cache.spill_buf.as_ref().unwrap().as_entire_binding(),
                    });
                }
                cache.jit_bind_group =
                    Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("nr_qc_jit_bg_cached"),
                        layout: &pipe.get_bind_group_layout(0),
                        entries: &entries,
                    }));
                cache.jit_bg_key = Some(wanted_jbg);
            }
        } else {
            let c2v_u32_per_cw = (4 + proto.m_b_used) * proto.z;
            let pipe_kind = if self.ldpc_qc_f16_z384_pipeline.is_some() {
                if core_elems <= 832 && proto.z <= 32 {
                    NrQcPipeKind::Pk2Z32
                } else if core_elems <= 2496 && proto.z <= 96 {
                    NrQcPipeKind::Pk2Z96
                } else if core_elems <= 4992 {
                    NrQcPipeKind::Pk2Z192
                } else if core_elems <= 6656 {
                    NrQcPipeKind::Pk2Z256
                } else {
                    NrQcPipeKind::F16Z384
                }
            } else if core_elems <= 832 && proto.z <= 32 {
                NrQcPipeKind::Z32
            } else if core_elems <= 3328 {
                NrQcPipeKind::Z128
            } else {
                NrQcPipeKind::Z256
            };
            let is_single_cw = matches!(pipe_kind, NrQcPipeKind::F16Z384);
            let is_pk2 = matches!(
                pipe_kind,
                NrQcPipeKind::Pk2Z32
                    | NrQcPipeKind::Pk2Z96
                    | NrQcPipeKind::Pk2Z192
                    | NrQcPipeKind::Pk2Z256
            );
            ldpc_workgroups = if is_single_cw {
                c_cbs as u32
            } else {
                c_cbs.div_ceil(2) as u32
            };
            let c2v_bytes = if is_single_cw {
                c_cbs * c2v_u32_per_cw * 4
            } else if is_pk2 {
                c_cbs.div_ceil(2) * c2v_u32_per_cw * 8
            } else {
                c_cbs.div_ceil(2) * proto.m_b_used * proto.z * 16
            };
            let p_key = proto.cache_key();
            if cache.proto_key != Some(p_key) {
                cache.proto_buf = Some(self.device.create_buffer_init(
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("nr_qc_proto_cached"),
                        contents: bytemuck::cast_slice(&proto.proto_u32),
                        usage: wgpu::BufferUsages::STORAGE,
                    },
                ));
                cache.proto_key = Some(p_key);
                cache.bg_key = None;
            }
            if cache.c2v_byte_cap < c2v_bytes {
                cache.g_c2v_buf = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("nr_qc_g_c2v_cached"),
                    size: c2v_bytes.max(4) as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }));
                cache.c2v_byte_cap = c2v_bytes;
                cache.bg_key = None;
            }
            let wanted_bg = (
                pipe_kind,
                p_key,
                cache.llr_byte_cap,
                cache.bits_cap,
                cache.conv_cap,
                cache.c2v_byte_cap,
            );
            if cache.bg_key != Some(wanted_bg) {
                let p = match pipe_kind {
                    NrQcPipeKind::Z32 => &self.ldpc_qc_z32_pipeline,
                    NrQcPipeKind::Z128 => &self.ldpc_qc_z128_pipeline,
                    NrQcPipeKind::Z256 => &self.ldpc_qc_z256_pipeline,
                    NrQcPipeKind::Pk2Z32 => self.ldpc_qc_pk2_z32_pipeline.as_ref().unwrap(),
                    NrQcPipeKind::Pk2Z96 => self.ldpc_qc_pk2_z96_pipeline.as_ref().unwrap(),
                    NrQcPipeKind::Pk2Z192 => self.ldpc_qc_pk2_z192_pipeline.as_ref().unwrap(),
                    NrQcPipeKind::Pk2Z256 => self.ldpc_qc_pk2_z256_pipeline.as_ref().unwrap(),
                    NrQcPipeKind::F16Z384 => self.ldpc_qc_f16_z384_pipeline.as_ref().unwrap(),
                };
                cache.bind_group =
                    Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("nr_qc_bg_cached"),
                        layout: &p.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: cache.params_buf.as_ref().unwrap().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: cache.proto_buf.as_ref().unwrap().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: cache.llr_buf.as_ref().unwrap().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: cache.out_bits_buf.as_ref().unwrap().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: cache.out_conv_buf.as_ref().unwrap().as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: cache.g_c2v_buf.as_ref().unwrap().as_entire_binding(),
                            },
                        ],
                    }));
                cache.bg_key = Some(wanted_bg);
            }
        }

        // Upload input i16 LLRs (padded to 4-byte multiple) and uniform parameters
        let in_f_buf = hcache.in_f_buf.as_ref().unwrap();
        let raw_f_bytes: &[u8] = bytemuck::cast_slice(in_f_i16);
        let aligned_main = (raw_f_bytes.len() / 4) * 4;
        if aligned_main > 0 {
            self.queue
                .write_buffer(in_f_buf, 0, &raw_f_bytes[..aligned_main]);
        }
        if aligned_main < raw_f_bytes.len() {
            let mut tail = [0u8; 4];
            let rem = raw_f_bytes.len() - aligned_main;
            tail[..rem].copy_from_slice(&raw_f_bytes[aligned_main..]);
            self.queue
                .write_buffer(in_f_buf, aligned_main as u64, &tail);
        }

        let dematch_params = HarqDematchParams {
            num_cbs: c_cbs as u32,
            first_r_e2: cfg.first_r_e2 as u32,
            e1: cfg.e1 as u32,
            e2: cfg.e2 as u32,
            q_m: q_m as u32,
            eff_len: geo.eff_len as u32,
            u_k0: geo.u_k0 as u32,
            clear_harq: u32::from(cfg.clear_harq),
            harq_stride_u32: harq_stride_u32 as u32,
            n_tx_ldpc_u32: n_tx_ldpc_u32 as u32,
            harq_cb_base: 0,
            total_words_per_cb: total_words_per_cb as u32,
            sign_scale: cfg.sign_scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        self.queue.write_buffer(
            hcache.dematch_params_buf.as_ref().unwrap(),
            0,
            bytemuck::bytes_of(&dematch_params),
        );

        let qc_params = NrQcParams {
            z: proto.z as u32,
            k: proto.k as u32,
            k_ldpc: proto.k_ldpc as u32,
            n_tx: proto.n_tx as u32,
            n_core: proto.n_core as u32,
            m_b: proto.m_b_used as u32,
            num_codewords: c_cbs as u32,
            max_iters: cfg.max_iters,
            norm_factor: cfg.norm_factor,
            llr_scale: cfg.llr_scale,
            input_mode: 1, // packed i8
            words_per_cw: words_per_cb as u32,
            off_col_ptr: proto.off_col_ptr,
            off_col_edges: proto.off_col_edges,
            _pad0: 0,
            _pad1: 0,
        };
        let qc_bytes: [u8; std::mem::size_of::<NrQcParams>()] = bytemuck::cast(qc_params);
        if cache.last_params != Some(qc_bytes) {
            self.queue
                .write_buffer(cache.params_buf.as_ref().unwrap(), 0, &qc_bytes);
            cache.last_params = Some(qc_bytes);
        }

        let crc_params = CrcParams {
            num_cbs: c_cbs as u32,
            k_prime: cfg.k_prime as u32,
            words_per_cb: words_per_cb as u32,
            crc_type: cfg.crc_kind as u32,
            oai_words_per_cb: oai_words_per_cb as u32,
            zero_failed_cb: u32::from(cfg.zero_failed_cb),
            _pad0: 0,
            _pad1: 0,
        };
        self.queue.write_buffer(
            hcache.crc_params_buf.as_ref().unwrap(),
            0,
            bytemuck::bytes_of(&crc_params),
        );

        let harq_buf = &hcache.harq_pool.get(&cfg.harq_pid).unwrap().0;
        let dematch_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nr_harq_dematch_bg"),
            layout: &self.nr_harq_dematch_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: hcache
                        .dematch_params_buf
                        .as_ref()
                        .unwrap()
                        .as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: in_f_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: harq_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cache.llr_buf.as_ref().unwrap().as_entire_binding(),
                },
            ],
        });
        let crc_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nr_crc_bg"),
            layout: &self.nr_crc_check_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: hcache.crc_params_buf.as_ref().unwrap().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: cache.out_bits_buf.as_ref().unwrap().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cache.out_conv_buf.as_ref().unwrap().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: hcache.crc_pass_buf.as_ref().unwrap().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: hcache.oai_out_buf.as_ref().unwrap().as_entire_binding(),
                },
            ],
        });

        let ldpc_pipe: &wgpu::ComputePipeline = if use_jit {
            let (jk, _, _, _, _) = cache.jit_bg_key.expect("jit_bg_key");
            &cache.jit_pipelines.get(&jk).expect("jit pipe").0
        } else {
            let (pk, _, _, _, _, _) = cache.bg_key.expect("bg_key");
            match pk {
                NrQcPipeKind::Z32 => &self.ldpc_qc_z32_pipeline,
                NrQcPipeKind::Z128 => &self.ldpc_qc_z128_pipeline,
                NrQcPipeKind::Z256 => &self.ldpc_qc_z256_pipeline,
                NrQcPipeKind::Pk2Z32 => self.ldpc_qc_pk2_z32_pipeline.as_ref().unwrap(),
                NrQcPipeKind::Pk2Z96 => self.ldpc_qc_pk2_z96_pipeline.as_ref().unwrap(),
                NrQcPipeKind::Pk2Z192 => self.ldpc_qc_pk2_z192_pipeline.as_ref().unwrap(),
                NrQcPipeKind::Pk2Z256 => self.ldpc_qc_pk2_z256_pipeline.as_ref().unwrap(),
                NrQcPipeKind::F16Z384 => self.ldpc_qc_f16_z384_pipeline.as_ref().unwrap(),
            }
        };
        let ldpc_bg = if use_jit {
            cache.jit_bind_group.as_ref().unwrap()
        } else {
            cache.bind_group.as_ref().unwrap()
        };

        // Single CommandEncoder: Dematch+HARQ -> JIT QC-LDPC -> GPU CRC-24A/B/16 -> Copy to Staging!
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nr-harq-slot"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.nr_harq_dematch_pipeline);
            pass.set_bind_group(0, &dematch_bg, &[]);
            pass.dispatch_workgroups((total_words_per_cb as u32).div_ceil(128), c_cbs as u32, 1);

            pass.set_pipeline(ldpc_pipe);
            pass.set_bind_group(0, ldpc_bg, &[]);
            pass.dispatch_workgroups(ldpc_workgroups, 1, 1);

            pass.set_pipeline(&self.nr_crc_check_pipeline);
            pass.set_bind_group(0, &crc_bg, &[]);
            pass.dispatch_workgroups((c_cbs as u32).div_ceil(64), 1, 1);
        }

        let pass_bytes = (c_cbs * 4) as u64;
        let pass_staging = hcache.crc_pass_staging.as_ref().unwrap();
        enc.copy_buffer_to_buffer(
            hcache.crc_pass_buf.as_ref().unwrap(),
            0,
            pass_staging,
            0,
            pass_bytes,
        );
        let data_bytes = if cfg.oai_msb_bytes {
            (c_cbs * oai_words_per_cb * 4) as u64
        } else {
            (total_bit_words * 4) as u64
        };
        if cfg.oai_msb_bytes {
            enc.copy_buffer_to_buffer(
                hcache.oai_out_buf.as_ref().unwrap(),
                0,
                hcache.oai_out_staging.as_ref().unwrap(),
                0,
                data_bytes,
            );
        } else {
            enc.copy_buffer_to_buffer(
                cache.out_bits_buf.as_ref().unwrap(),
                0,
                cache.bits_staging.as_ref().unwrap(),
                0,
                data_bytes,
            );
        }
        self.queue.submit(Some(enc.finish()));

        // Map both readback staging buffers with tight low-latency spin-poll
        let done = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(0));
        let pass_slice = pass_staging.slice(..pass_bytes);
        {
            let d = std::sync::Arc::clone(&done);
            pass_slice.map_async(wgpu::MapMode::Read, move |_| {
                d.fetch_add(1, std::sync::atomic::Ordering::Release);
            });
        }
        let data_staging = if cfg.oai_msb_bytes {
            hcache.oai_out_staging.as_ref().unwrap()
        } else {
            cache.bits_staging.as_ref().unwrap()
        };
        let data_slice = data_staging.slice(..data_bytes);
        {
            let d = std::sync::Arc::clone(&done);
            data_slice.map_async(wgpu::MapMode::Read, move |_| {
                d.fetch_add(1, std::sync::atomic::Ordering::Release);
            });
        }
        self.poll_until_ready(&done, 2)?;

        let crc_pass: Vec<bool> = {
            let v = pass_slice
                .get_mapped_range()
                .context("Failed to map HARQ CRC pass buffer")?;
            bytemuck::cast_slice::<u8, u32>(&v)
                .iter()
                .map(|&p| p != 0)
                .collect()
        };
        pass_staging.unmap();

        let (packed_bits_lsb32, oai_bytes) = if cfg.oai_msb_bytes {
            let v = data_slice
                .get_mapped_range()
                .context("Failed to map OAI output buffer")?;
            let raw_u8: &[u8] = &v;
            let mut out = vec![0u8; c_cbs * oai_bytes_per_cb];
            for cb in 0..c_cbs {
                let src_off = cb * oai_words_per_cb * 4;
                let dst_off = cb * oai_bytes_per_cb;
                out[dst_off..dst_off + oai_bytes_per_cb]
                    .copy_from_slice(&raw_u8[src_off..src_off + oai_bytes_per_cb]);
            }
            drop(v);
            data_staging.unmap();
            (Vec::new(), out)
        } else {
            let v = data_slice
                .get_mapped_range()
                .context("Failed to map HARQ decoded bits buffer")?;
            let words = bytemuck::cast_slice::<u8, u32>(&v).to_vec();
            drop(v);
            data_staging.unmap();
            (words, Vec::new())
        };

        Ok(GpuHarqSlotOutput {
            packed_bits_lsb32,
            oai_bytes,
            crc_pass,
            words_per_cb,
            oai_bytes_per_cb,
            compute_time: t0.elapsed(),
        })
    }
}
