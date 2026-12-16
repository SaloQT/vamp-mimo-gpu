//! C ABI (`cdylib`) exports for calling the cross-vendor GPU MIMO engine from
//! Python (`ctypes`/NumPy), NVIDIA Sionna, GNU Radio, MATLAB, C, or C++.
//!
//! All `unsafe` FFI pointer conversions are isolated to this module.

#![allow(unsafe_code)]

use std::ffi::c_char;
use std::slice;

use crate::constellation::Constellation;
use crate::gpu::{GpuMimoEngine, PhyDetectorKind, PhySlotConfig, SolverBackend};
use crate::ldpc::LdpcGraphCsr;
use crate::nr_ldpc::{NrBaseGraph, NrQcProto};

/// Opaque handle holding the compiled GPU pipelines and device queue.
pub struct VampMimoHandle {
    engine: GpuMimoEngine,
}

fn constellation_from_id(id: u32) -> Option<Constellation> {
    match id {
        0 => Some(Constellation::Bpsk),
        1 => Some(Constellation::Qpsk),
        2 => Some(Constellation::Qam16),
        3 => Some(Constellation::Qam64),
        4 => Some(Constellation::Qam256),
        _ => None,
    }
}

fn backend_from_id(id: u32) -> Option<SolverBackend> {
    match id {
        0 => Some(SolverBackend::CgVamp),
        1 => Some(SolverBackend::EigenVamp),
        2 => Some(SolverBackend::SlotVamp),
        3 => Some(SolverBackend::Ep),
        _ => None,
    }
}

fn phy_detector_from_id(id: u32) -> Option<PhyDetectorKind> {
    match id {
        0 => Some(PhyDetectorKind::SlotMmse),
        1 => Some(PhyDetectorKind::SlotVamp),
        2 => Some(PhyDetectorKind::Ep),
        _ => None,
    }
}

fn nr_bg_from_id(id: u32) -> Option<NrBaseGraph> {
    match id {
        0 => Some(NrBaseGraph::Auto),
        1 => Some(NrBaseGraph::Bg1),
        2 => Some(NrBaseGraph::Bg2),
        _ => None,
    }
}

fn validate_ldpc_graph(
    n: usize,
    m: usize,
    num_edges: usize,
    check_ptr: &[u32],
    edge_var: &[u32],
    var_ptr: &[u32],
    var_edges: &[u32],
) -> Option<LdpcGraphCsr> {
    if n == 0 || m == 0 || num_edges == 0 {
        return None;
    }
    if check_ptr.len() != m + 1
        || edge_var.len() != num_edges
        || var_ptr.len() != n + 1
        || var_edges.len() != num_edges
    {
        return None;
    }
    if check_ptr[m] as usize != num_edges || var_ptr[n] as usize != num_edges {
        return None;
    }
    if edge_var.iter().any(|&v| (v as usize) >= n)
        || var_edges.iter().any(|&e| (e as usize) >= num_edges)
    {
        return None;
    }
    Some(LdpcGraphCsr {
        n,
        m,
        num_edges,
        check_ptr: check_ptr.to_vec(),
        edge_var: edge_var.to_vec(),
        var_ptr: var_ptr.to_vec(),
        var_edges: var_edges.to_vec(),
    })
}

/// Initialize the GPU MIMO engine. Returns NULL if no compatible GPU is found.
#[unsafe(no_mangle)]
pub extern "C" fn vamp_mimo_create() -> *mut VampMimoHandle {
    match GpuMimoEngine::new() {
        Ok(engine) => Box::into_raw(Box::new(VampMimoHandle { engine })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Destroy a handle created by `vamp_mimo_create`. Safe to call with NULL.
///
/// # Safety
/// `handle` must be either NULL or a pointer previously returned by `vamp_mimo_create`
/// that has not already been destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vamp_mimo_destroy(handle: *mut VampMimoHandle) {
    if !handle.is_null() {
        // SAFETY: `handle` was created by `Box::into_raw` in `vamp_mimo_create`.
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

/// Write a NUL-terminated `"<GPU Name> (<Backend>)"` string into `out_buf`.
/// Returns number of bytes written (excluding NUL), or 0 on error.
///
/// # Safety
/// `handle` must be a valid pointer from `vamp_mimo_create`, and `out_buf` must
/// point to at least `buf_len` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vamp_mimo_device_name(
    handle: *const VampMimoHandle,
    out_buf: *mut c_char,
    buf_len: usize,
) -> usize {
    if handle.is_null() || out_buf.is_null() || buf_len == 0 {
        return 0;
    }
    // SAFETY: Caller guarantees `handle` is valid and `out_buf` has `buf_len` bytes.
    let h = unsafe { &*handle };
    let desc = format!("{} ({})", h.engine.info.name, h.engine.info.backend);
    let bytes = desc.as_bytes();
    let copy_len = bytes.len().min(buf_len - 1);
    // SAFETY: Non-overlapping copy within `buf_len` bounds.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), out_buf, copy_len);
        *out_buf.add(copy_len) = 0;
    }
    copy_len
}

/// Run batched GPU MIMO detection on real-equivalent channels `a_mats` and
/// received vectors `y_vecs`.
///
/// Arguments:
/// - `a_mats`: `[num_channels * m_real * n_real]` f32 row-major
/// - `y_vecs`: `[num_channels * syms_per_channel * m_real]` f32 row-major
/// - `constellation_id`: 0=BPSK, 1=QPSK, 2=16QAM, 3=64QAM, 4=256QAM
/// - `backend_id`: 0=CgVamp (N<=256), 1=EigenVamp (even N<=128), 2=SlotVamp (14-sym GEMM, even N<=64), 3=Ep (Cholesky EP, N<=64)
/// - `out_bits`: `[num_symbols * n_real * bits_per_real]` u8 (0 or 1)
/// - `out_llrs`: `[num_symbols * n_real * bits_per_real]` f32 (`log(P(b=1)/P(b=0))`)
/// - `out_compute_ms`: optional pointer receiving pure GPU compute milliseconds
///
/// Returns: 0 on success, -1 invalid pointer/args, -2 invalid enum id, -3 GPU error.
///
/// # Safety
/// `handle` must be a valid pointer from `vamp_mimo_create`, and each input/output
/// buffer pointer must be valid for the exact element count determined by the
/// dimensions and constellation parameters.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vamp_mimo_detect_batch(
    handle: *const VampMimoHandle,
    a_mats: *const f32,
    y_vecs: *const f32,
    m_real: u32,
    n_real: u32,
    num_channels: u32,
    syms_per_channel: u32,
    sigma_w2: f32,
    constellation_id: u32,
    subcube_k: u32,
    backend_id: u32,
    out_bits: *mut u8,
    out_llrs: *mut f32,
    out_compute_ms: *mut f64,
) -> i32 {
    if handle.is_null()
        || a_mats.is_null()
        || y_vecs.is_null()
        || out_bits.is_null()
        || out_llrs.is_null()
    {
        return -1;
    }
    let Some(constellation) = constellation_from_id(constellation_id) else {
        return -2;
    };
    let Some(backend) = backend_from_id(backend_id) else {
        return -2;
    };

    let m = m_real as usize;
    let n = n_real as usize;
    let n_ch = num_channels as usize;
    let spc = syms_per_channel as usize;
    let n_sym = n_ch.saturating_mul(spc);
    let total_bits = n_sym
        .saturating_mul(n)
        .saturating_mul(constellation.bits_per_real());
    if m == 0 || n == 0 || n_ch == 0 || spc == 0 {
        return -1;
    }

    // SAFETY: Caller guarantees buffer sizes match the dimensions above.
    let (h, a_slice, y_slice, bits_out, llrs_out) = unsafe {
        (
            &*handle,
            slice::from_raw_parts(a_mats, n_ch * m * n),
            slice::from_raw_parts(y_vecs, n_sym * m),
            slice::from_raw_parts_mut(out_bits, total_bits),
            slice::from_raw_parts_mut(out_llrs, total_bits),
        )
    };

    match h.engine.detect_batch(
        a_slice,
        y_slice,
        m,
        n,
        n_ch,
        spc,
        sigma_w2,
        constellation,
        subcube_k,
        backend,
    ) {
        Ok(res) => {
            bits_out.copy_from_slice(&res.bits);
            llrs_out.copy_from_slice(&res.llrs);
            if !out_compute_ms.is_null() {
                let ms = (res.precompute_time + res.detect_time).as_secs_f64() * 1e3;
                // SAFETY: Non-null caller pointer.
                unsafe {
                    *out_compute_ms = ms;
                }
            }
            0
        }
        Err(_) => -3,
    }
}

/// Run batched GPU Normalized Min-Sum LDPC Belief-Propagation decoding.
///
/// Automatically routes to the All-LDS zero-VRAM-traffic kernel (`N <= 1024, E <= 4608`)
/// or the arbitrary-length global scratch kernel (`N > 1024`, e.g. full 5G NR BG1/BG2).
///
/// Returns 0 on success, -1 invalid pointer/args, -3 GPU error.
///
/// # Safety
/// `handle` must be a valid pointer from `vamp_mimo_create`, and each input/output
/// buffer pointer must be valid for the exact element count determined by the graph
/// and `num_codewords`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vamp_mimo_decode_ldpc_batch(
    handle: *const VampMimoHandle,
    check_ptr: *const u32,
    edge_var: *const u32,
    var_ptr: *const u32,
    var_edges: *const u32,
    n: u32,
    m: u32,
    num_edges: u32,
    in_llrs: *const f32,
    num_codewords: u32,
    max_iters: u32,
    norm_factor: f32,
    out_bits: *mut u8,
    out_converged: *mut u8,
    out_compute_ms: *mut f64,
) -> i32 {
    if handle.is_null()
        || check_ptr.is_null()
        || edge_var.is_null()
        || var_ptr.is_null()
        || var_edges.is_null()
        || in_llrs.is_null()
        || out_bits.is_null()
    {
        return -1;
    }
    let n_u = n as usize;
    let m_u = m as usize;
    let e_u = num_edges as usize;
    let ncw = num_codewords as usize;
    if n_u == 0 || m_u == 0 || e_u == 0 || ncw == 0 {
        return -1;
    }
    let total_bits = ncw.saturating_mul(n_u);

    // SAFETY: Caller guarantees buffer sizes match `(n, m, num_edges, num_codewords)`.
    let (h, cp, ev, vp, ve, llrs, bits_out) = unsafe {
        (
            &*handle,
            slice::from_raw_parts(check_ptr, m_u + 1),
            slice::from_raw_parts(edge_var, e_u),
            slice::from_raw_parts(var_ptr, n_u + 1),
            slice::from_raw_parts(var_edges, e_u),
            slice::from_raw_parts(in_llrs, total_bits),
            slice::from_raw_parts_mut(out_bits, total_bits),
        )
    };
    let Some(graph) = validate_ldpc_graph(n_u, m_u, e_u, cp, ev, vp, ve) else {
        return -1;
    };

    match h
        .engine
        .decode_ldpc_batch(&graph, llrs, ncw, max_iters, norm_factor, false)
    {
        Ok(res) => {
            bits_out.copy_from_slice(&res.bits);
            if !out_converged.is_null() {
                // SAFETY: Caller guarantees `out_converged` has `num_codewords` bytes.
                let conv_out = unsafe { slice::from_raw_parts_mut(out_converged, ncw) };
                for (dst, &ok) in conv_out.iter_mut().zip(res.converged.iter()) {
                    *dst = u8::from(ok);
                }
            }
            if !out_compute_ms.is_null() {
                // SAFETY: Non-null caller pointer.
                unsafe {
                    *out_compute_ms = res.compute_time.as_secs_f64() * 1e3;
                }
            }
            0
        }
        Err(_) => -3,
    }
}

/// Run batched native 3GPP TS 38.212 5G NR Layered Quasi-Cyclic LDPC decoding (`f32` LLRs).
///
/// Accepts compact rate-matched `in_llrs` (`[num_codewords * n_tx]`, `log(P(b=1)/P(b=0))`)
/// directly with zero host `2*Z` / zero-filler expansion and writes decoded information bits
/// (`[num_codewords * k]` bytes `0`/`1`) into `out_info_bits`.
///
/// `bg_id`: `0 = auto (TS 38.212 Sec 5.2.2)`, `1 = BG1`, `2 = BG2`.
///
/// # Safety
/// `handle` must be a valid pointer from `vamp_mimo_create`, and each input/output buffer pointer
/// must be valid for the exact element count determined by `(k, n_tx, num_codewords)`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vamp_mimo_decode_nr_ldpc_f32(
    handle: *const VampMimoHandle,
    bg_id: u32,
    k: u32,
    n_tx: u32,
    in_llrs: *const f32,
    num_codewords: u32,
    max_iters: u32,
    norm_factor: f32,
    out_info_bits: *mut u8,
    out_converged: *mut u8,
    out_compute_ms: *mut f64,
) -> i32 {
    if handle.is_null() || in_llrs.is_null() || out_info_bits.is_null() {
        return -1;
    }
    let Some(bg) = nr_bg_from_id(bg_id) else {
        return -1;
    };
    let ncw = num_codewords as usize;
    if ncw == 0 {
        return -1;
    }
    let Some(proto) = NrQcProto::try_new(k as usize, n_tx as usize, bg) else {
        return -1;
    };
    let total_in = ncw.saturating_mul(proto.n_tx);
    let total_out = ncw.saturating_mul(proto.k);

    // SAFETY: Caller guarantees buffer sizes match `(k, n_tx, num_codewords)`.
    let (h, llrs, bits_out) = unsafe {
        (
            &*handle,
            slice::from_raw_parts(in_llrs, total_in),
            slice::from_raw_parts_mut(out_info_bits, total_out),
        )
    };

    match h
        .engine
        .decode_nr_ldpc_f32(&proto, llrs, ncw, max_iters, norm_factor, false)
    {
        Ok(res) => {
            bits_out.copy_from_slice(&res.bits);
            if !out_converged.is_null() {
                // SAFETY: Caller guarantees `out_converged` has `num_codewords` bytes.
                let conv_out = unsafe { slice::from_raw_parts_mut(out_converged, ncw) };
                for (dst, &ok) in conv_out.iter_mut().zip(res.converged.iter()) {
                    *dst = u8::from(ok);
                }
            }
            if !out_compute_ms.is_null() {
                // SAFETY: Non-null caller pointer.
                unsafe {
                    *out_compute_ms = res.compute_time.as_secs_f64() * 1e3;
                }
            }
            0
        }
        Err(_) => -3,
    }
}

/// Run batched native 3GPP TS 38.212 5G NR Layered Quasi-Cyclic LDPC decoding (`i8` quantized LLRs).
///
/// Accepts compact 8-bit quantized rate-matched `in_llrs_i8` (`[num_codewords * n_tx]`, where
/// `llr_f32 = i8 * llr_scale`, 4x less PCIe & VRAM bandwidth) and writes decoded information bits
/// (`[num_codewords * k]` bytes `0`/`1`) into `out_info_bits`.
///
/// # Safety
/// `handle` must be a valid pointer from `vamp_mimo_create`, and each input/output buffer pointer
/// must be valid for the exact element count determined by `(k, n_tx, num_codewords)`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vamp_mimo_decode_nr_ldpc_i8(
    handle: *const VampMimoHandle,
    bg_id: u32,
    k: u32,
    n_tx: u32,
    in_llrs_i8: *const i8,
    llr_scale: f32,
    num_codewords: u32,
    max_iters: u32,
    norm_factor: f32,
    out_info_bits: *mut u8,
    out_converged: *mut u8,
    out_compute_ms: *mut f64,
) -> i32 {
    if handle.is_null() || in_llrs_i8.is_null() || out_info_bits.is_null() {
        return -1;
    }
    let Some(bg) = nr_bg_from_id(bg_id) else {
        return -1;
    };
    let ncw = num_codewords as usize;
    if ncw == 0 || !llr_scale.is_finite() || llr_scale <= 0.0 {
        return -1;
    }
    let Some(proto) = NrQcProto::try_new(k as usize, n_tx as usize, bg) else {
        return -1;
    };
    let total_in = ncw.saturating_mul(proto.n_tx);
    let total_out = ncw.saturating_mul(proto.k);

    // SAFETY: Caller guarantees buffer sizes match `(k, n_tx, num_codewords)`.
    let (h, llrs, bits_out) = unsafe {
        (
            &*handle,
            slice::from_raw_parts(in_llrs_i8, total_in),
            slice::from_raw_parts_mut(out_info_bits, total_out),
        )
    };

    match h
        .engine
        .decode_nr_ldpc_i8(&proto, llrs, llr_scale, ncw, max_iters, norm_factor, false)
    {
        Ok(res) => {
            bits_out.copy_from_slice(&res.bits);
            if !out_converged.is_null() {
                // SAFETY: Caller guarantees `out_converged` has `num_codewords` bytes.
                let conv_out = unsafe { slice::from_raw_parts_mut(out_converged, ncw) };
                for (dst, &ok) in conv_out.iter_mut().zip(res.converged.iter()) {
                    *dst = u8::from(ok);
                }
            }
            if !out_compute_ms.is_null() {
                // SAFETY: Non-null caller pointer.
                unsafe {
                    *out_compute_ms = res.compute_time.as_secs_f64() * 1e3;
                }
            }
            0
        }
        Err(_) => -3,
    }
}

/// Run batched native 3GPP TS 38.212 5G NR Layered Quasi-Cyclic LDPC decoding (`i8` LLRs,
/// 32-bit packed output bits, zero CPU bit-unpacking).
///
/// Writes `[num_codewords * ceil(k / 32)]` little-endian `u32` words directly into `out_packed_words`
/// (8x less host RAM traffic, matching 5G NR CRC-24A/B & cuPHY conventions).
///
/// # Safety
/// `handle` must be a valid pointer from `vamp_mimo_create`, and each input/output buffer pointer
/// must be valid for the exact element count determined by `(k, n_tx, num_codewords)`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vamp_mimo_decode_nr_ldpc_i8_packed(
    handle: *const VampMimoHandle,
    bg_id: u32,
    k: u32,
    n_tx: u32,
    in_llrs_i8: *const i8,
    llr_scale: f32,
    num_codewords: u32,
    max_iters: u32,
    norm_factor: f32,
    out_packed_words: *mut u32,
    out_converged: *mut u8,
    out_compute_ms: *mut f64,
) -> i32 {
    if handle.is_null() || in_llrs_i8.is_null() || out_packed_words.is_null() {
        return -1;
    }
    let Some(bg) = nr_bg_from_id(bg_id) else {
        return -1;
    };
    let ncw = num_codewords as usize;
    if ncw == 0 || !llr_scale.is_finite() || llr_scale <= 0.0 {
        return -1;
    }
    let Some(proto) = NrQcProto::try_new(k as usize, n_tx as usize, bg) else {
        return -1;
    };
    let words_per_cw = proto.k.div_ceil(32);
    let total_in = ncw.saturating_mul(proto.n_tx);
    let total_out = ncw.saturating_mul(words_per_cw);

    // SAFETY: Caller guarantees buffer sizes match `(k, n_tx, num_codewords)`.
    let (h, llrs, words_out) = unsafe {
        (
            &*handle,
            slice::from_raw_parts(in_llrs_i8, total_in),
            slice::from_raw_parts_mut(out_packed_words, total_out),
        )
    };

    match h.engine.decode_nr_ldpc_i8_packed(
        &proto,
        llrs,
        llr_scale,
        ncw,
        max_iters,
        norm_factor,
        false,
    ) {
        Ok(res) => {
            words_out.copy_from_slice(&res.packed_bits);
            if !out_converged.is_null() {
                // SAFETY: Caller guarantees `out_converged` has `num_codewords` bytes.
                let conv_out = unsafe { slice::from_raw_parts_mut(out_converged, ncw) };
                for (dst, &ok) in conv_out.iter_mut().zip(res.converged.iter()) {
                    *dst = u8::from(ok);
                }
            }
            if !out_compute_ms.is_null() {
                // SAFETY: Non-null caller pointer.
                unsafe {
                    *out_compute_ms = res.compute_time.as_secs_f64() * 1e3;
                }
            }
            0
        }
        Err(_) => -3,
    }
}

/// Fused 1-submit GPU 3GPP TS 38.212 HARQ slot decoder:
/// `Bit De-Interleave (Q_m) -> Circular-Buffer RV0-RV3 HARQ Soft Combining -> JIT Layered QC-LDPC
///  -> Inline GPU CRC-24A/B/16 -> LSB32 or OAI MSB-first byte output`.
///
/// `flags`: bit 0 = `VAMP_HARQ_OUT_OAI_MSB8`, bit 1 = `VAMP_HARQ_ZERO_FAILED_CB`.
/// Returns 0 on success, -1 invalid pointer/args, -3 GPU error.
///
/// # Safety
/// `handle` must be a valid pointer from `vamp_mimo_create`, `in_f_i16` must contain
/// `first_r_e2 * e1 + (num_cbs - first_r_e2) * e2` elements, and `out_bytes_or_u32` must hold
/// `num_cbs * (K / 8)` bytes (when `OAI_MSB8` is set) or `num_cbs * ceil(k_prime / 32)` `u32`s.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vamp_mimo_decode_nr_ldpc_harq_slot(
    handle: *const VampMimoHandle,
    bg_id: u32,
    z: u32,
    k_prime: u32,
    num_cbs: u32,
    first_r_e2: u32,
    e1: u32,
    e2: u32,
    q_m: u32,
    rv_index: u32,
    tbs_lbrm: u32,
    harq_pid: u32,
    clear_harq: u32,
    in_f_i16: *const i16,
    sign_scale: f32,
    llr_scale: f32,
    max_iters: u32,
    norm_factor: f32,
    crc_type: u32,
    flags: u32,
    out_bytes_or_u32: *mut std::ffi::c_void,
    out_crc_pass: *mut u8,
    out_passed_cbs: *mut u32,
    out_compute_ms: *mut f64,
) -> i32 {
    if handle.is_null() || in_f_i16.is_null() || out_bytes_or_u32.is_null() {
        return -1;
    }
    let bg = match bg_id {
        1 => NrBaseGraph::Bg1,
        2 => NrBaseGraph::Bg2,
        _ => return -1,
    };
    let Some(crc_kind) = crate::nr_harq::NrCrcKind::from_u32(crc_type) else {
        return -1;
    };
    let c_cbs = num_cbs as usize;
    let r_e2 = first_r_e2 as usize;
    if c_cbs == 0
        || r_e2 > c_cbs
        || !sign_scale.is_finite()
        || sign_scale == 0.0
        || !llr_scale.is_finite()
        || llr_scale <= 0.0
    {
        return -1;
    }
    let total_in = r_e2
        .saturating_mul(e1 as usize)
        .saturating_add((c_cbs - r_e2).saturating_mul(e2 as usize));
    if total_in == 0 {
        return -1;
    }
    let oai_msb_bytes = (flags & 1) != 0;
    let zero_failed_cb = (flags & 2) != 0;

    let cfg = crate::gpu::NrHarqSlotConfig {
        bg,
        z: z as usize,
        k_prime: k_prime as usize,
        num_cbs: c_cbs,
        first_r_e2: r_e2,
        e1: e1 as usize,
        e2: e2 as usize,
        q_m: q_m as usize,
        rv_idx: (rv_index & 3) as u8,
        tbs_lbrm: tbs_lbrm as usize,
        harq_pid: harq_pid as usize,
        clear_harq: clear_harq != 0,
        sign_scale,
        llr_scale,
        max_iters,
        norm_factor,
        crc_kind,
        oai_msb_bytes,
        zero_failed_cb,
    };

    // SAFETY: Caller guarantees handle and in_f_i16 length match `(num_cbs, first_r_e2, e1, e2)`.
    let (h, in_llrs) = unsafe { (&*handle, slice::from_raw_parts(in_f_i16, total_in)) };

    match h.engine.decode_nr_ldpc_harq_slot(in_llrs, &cfg) {
        Ok(res) => {
            if oai_msb_bytes {
                // SAFETY: Caller guarantees `out_bytes_or_u32` holds `num_cbs * (K / 8)` bytes.
                let dst = unsafe {
                    slice::from_raw_parts_mut(out_bytes_or_u32 as *mut u8, res.oai_bytes.len())
                };
                dst.copy_from_slice(&res.oai_bytes);
            } else {
                // SAFETY: Caller guarantees `out_bytes_or_u32` holds `num_cbs * words_per_cb` u32s.
                let dst = unsafe {
                    slice::from_raw_parts_mut(
                        out_bytes_or_u32 as *mut u32,
                        res.packed_bits_lsb32.len(),
                    )
                };
                dst.copy_from_slice(&res.packed_bits_lsb32);
            }
            let mut passed_cnt = 0u32;
            if !out_crc_pass.is_null() {
                // SAFETY: Caller guarantees `out_crc_pass` has `num_cbs` bytes.
                let pass_out = unsafe { slice::from_raw_parts_mut(out_crc_pass, c_cbs) };
                for (dst, &ok) in pass_out.iter_mut().zip(res.crc_pass.iter()) {
                    *dst = u8::from(ok);
                    if ok {
                        passed_cnt += 1;
                    }
                }
            } else {
                for &ok in &res.crc_pass {
                    if ok {
                        passed_cnt += 1;
                    }
                }
            }
            if !out_passed_cbs.is_null() {
                // SAFETY: Non-null caller pointer.
                unsafe {
                    *out_passed_cbs = passed_cnt;
                }
            }
            if !out_compute_ms.is_null() {
                // SAFETY: Non-null caller pointer.
                unsafe {
                    *out_compute_ms = res.compute_time.as_secs_f64() * 1e3;
                }
            }
            0
        }
        Err(_) => -3,
    }
}

/// Run batched GPU OFDM DMRS pilot-aided channel estimation (LS + Wiener/LMMSE or Linear interpolation).
///
/// All complex buffers use interleaved `[re, im]` `f32` layout (binary-compatible with `np.complex64`).
/// `out_h_est_c` and `out_a_est_real` may individually be NULL if not needed.
///
/// Returns 0 on success, -1 invalid pointer/args, -3 GPU error.
///
/// # Safety
/// `handle` must be a valid pointer from `vamp_mimo_create`, and each non-null buffer
/// pointer must match the exact dimensions provided.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vamp_mimo_estimate_channel_ofdm(
    handle: *const VampMimoHandle,
    y_pilots: *const f32,
    pilot_mat: *const f32,
    w_freq: *const f32,
    m_rx: u32,
    n_tx: u32,
    l_pilots: u32,
    n_pilots: u32,
    n_sc: u32,
    num_slots: u32,
    inv_pilot_energy: f32,
    real_scale: f32,
    out_h_est_c: *mut f32,
    out_a_est_real: *mut f32,
    out_compute_ms: *mut f64,
) -> i32 {
    if handle.is_null() || y_pilots.is_null() || pilot_mat.is_null() || w_freq.is_null() {
        return -1;
    }
    let mr = m_rx as usize;
    let nt = n_tx as usize;
    let lp = l_pilots as usize;
    let np_cnt = n_pilots as usize;
    let nsc = n_sc as usize;
    let nsl = num_slots as usize;
    if mr == 0 || nt == 0 || lp == 0 || np_cnt == 0 || nsc == 0 || nsl == 0 {
        return -1;
    }
    let yp_len = nsl * np_cnt * mr * lp * 2;
    let p_len = nt * lp * 2;
    let w_len = nsc * np_cnt * 2;
    let h_len = nsl * nsc * mr * nt * 2;
    let a_len = nsl * nsc * (2 * mr) * (2 * nt);

    // SAFETY: Caller guarantees buffer sizes match the dimensions above.
    let (h, yp, pm, wf) = unsafe {
        (
            &*handle,
            slice::from_raw_parts(y_pilots, yp_len),
            slice::from_raw_parts(pilot_mat, p_len),
            slice::from_raw_parts(w_freq, w_len),
        )
    };

    match h.engine.estimate_ofdm_channel_batch(
        yp,
        pm,
        wf,
        mr,
        nt,
        lp,
        np_cnt,
        nsc,
        nsl,
        inv_pilot_energy,
        real_scale,
        false,
    ) {
        Ok(res) => {
            if !out_h_est_c.is_null() {
                // SAFETY: Caller guarantees `out_h_est_c` holds `h_len` floats.
                let dst = unsafe { slice::from_raw_parts_mut(out_h_est_c, h_len) };
                dst.copy_from_slice(&res.h_est_c);
            }
            if !out_a_est_real.is_null() {
                // SAFETY: Caller guarantees `out_a_est_real` holds `a_len` floats.
                let dst = unsafe { slice::from_raw_parts_mut(out_a_est_real, a_len) };
                dst.copy_from_slice(&res.a_est_real);
            }
            if !out_compute_ms.is_null() {
                // SAFETY: Non-null caller pointer.
                unsafe {
                    *out_compute_ms = res.compute_time.as_secs_f64() * 1e3;
                }
            }
            0
        }
        Err(_) => -3,
    }
}

/// Fused end-to-end GPU-resident 5G OFDM PHY receiver:
///   DMRS LS + Wiener/LMMSE ChEst -> Soft-Output MIMO (Slot-MMSE / Slot-VAMP / Cholesky-EP) ->
///   Wideband Frequency Deinterleave -> Normalized Min-Sum LDPC BP Decoding.
///
/// Zero host/CPU round-trips between stages!
/// `override_a_real`, `out_converged`, `out_h_est_c`, `out_cw_llrs`, and `out_stage_ms` (`[3] f64`:
/// `[chest_ms, mimo_ms, ldpc_ms]`) may individually be NULL.
///
/// Returns 0 on success, -1 invalid pointer/args, -2 invalid enum id, -3 GPU error.
///
/// # Safety
/// `handle` must be a valid pointer from `vamp_mimo_create`, and each non-null buffer
/// pointer must match the exact dimensions provided.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vamp_mimo_phy_slot_rx(
    handle: *const VampMimoHandle,
    y_pilots: *const f32,
    pilot_mat: *const f32,
    w_freq: *const f32,
    y_data_real: *const f32,
    override_a_real: *const f32,
    check_ptr: *const u32,
    edge_var: *const u32,
    var_ptr: *const u32,
    var_edges: *const u32,
    n_code: u32,
    m_checks: u32,
    num_edges: u32,
    m_rx: u32,
    n_tx: u32,
    l_pilots: u32,
    n_pilots: u32,
    n_sc: u32,
    syms_per_slot: u32,
    num_slots: u32,
    sc_per_cw: u32,
    inv_pilot_energy: f32,
    real_scale: f32,
    sigma_w2: f32,
    constellation_id: u32,
    phy_detector_id: u32,
    ldpc_iters: u32,
    ldpc_norm: f32,
    out_decoded_bits: *mut u8,
    out_converged: *mut u8,
    out_h_est_c: *mut f32,
    out_cw_llrs: *mut f32,
    out_stage_ms: *mut f64,
) -> i32 {
    if handle.is_null()
        || y_pilots.is_null()
        || pilot_mat.is_null()
        || w_freq.is_null()
        || y_data_real.is_null()
        || check_ptr.is_null()
        || edge_var.is_null()
        || var_ptr.is_null()
        || var_edges.is_null()
        || out_decoded_bits.is_null()
    {
        return -1;
    }
    let Some(constellation) = constellation_from_id(constellation_id) else {
        return -2;
    };
    let Some(detector) = phy_detector_from_id(phy_detector_id) else {
        return -2;
    };

    let mr = m_rx as usize;
    let nt = n_tx as usize;
    let lp = l_pilots as usize;
    let np_cnt = n_pilots as usize;
    let nsc = n_sc as usize;
    let sps = syms_per_slot as usize;
    let nsl = num_slots as usize;
    let spcw = sc_per_cw as usize;
    let nc = n_code as usize;
    let mc = m_checks as usize;
    let ne = num_edges as usize;
    if mr == 0 || nt == 0 || lp == 0 || np_cnt == 0 || nsc == 0 || sps == 0 || nsl == 0 || spcw == 0
    {
        return -1;
    }
    let num_ch = nsl * nsc;
    let num_sym = num_ch * sps;
    let m_real = 2 * mr;
    let n_real = 2 * nt;
    let total_bits = num_sym * n_real * constellation.bits_per_real();
    if nc == 0 || !total_bits.is_multiple_of(nc) {
        return -1;
    }
    let num_cw = total_bits / nc;

    let yp_len = nsl * np_cnt * mr * lp * 2;
    let p_len = nt * lp * 2;
    let w_len = nsc * np_cnt * 2;
    let y_data_len = num_sym * m_real;
    let a_len = num_ch * m_real * n_real;
    let h_len = num_ch * mr * nt * 2;

    // SAFETY: Caller guarantees buffer sizes match the dimensions above.
    let (h, yp, pm, wf, yd, cp, ev, vp, ve, bits_out) = unsafe {
        (
            &*handle,
            slice::from_raw_parts(y_pilots, yp_len),
            slice::from_raw_parts(pilot_mat, p_len),
            slice::from_raw_parts(w_freq, w_len),
            slice::from_raw_parts(y_data_real, y_data_len),
            slice::from_raw_parts(check_ptr, mc + 1),
            slice::from_raw_parts(edge_var, ne),
            slice::from_raw_parts(var_ptr, nc + 1),
            slice::from_raw_parts(var_edges, ne),
            slice::from_raw_parts_mut(out_decoded_bits, total_bits),
        )
    };
    let Some(graph) = validate_ldpc_graph(nc, mc, ne, cp, ev, vp, ve) else {
        return -1;
    };
    let override_a = if override_a_real.is_null() {
        None
    } else {
        // SAFETY: Non-null caller pointer of length `a_len`.
        Some(unsafe { slice::from_raw_parts(override_a_real, a_len) })
    };

    let cfg = PhySlotConfig {
        m_rx: mr,
        n_tx: nt,
        l_pilots: lp,
        n_pilots: np_cnt,
        n_sc: nsc,
        syms_per_slot: sps,
        num_slots: nsl,
        sc_per_cw: spcw,
        inv_pilot_energy,
        real_scale,
        sigma_w2,
        constellation,
        detector,
        ldpc_iters,
        ldpc_norm,
        warmup: false,
    };

    match h
        .engine
        .run_phy_slot_rx(yp, pm, wf, yd, &graph, &cfg, override_a)
    {
        Ok(res) => {
            bits_out.copy_from_slice(&res.decoded_bits);
            if !out_converged.is_null() {
                // SAFETY: Caller guarantees `out_converged` has `num_cw` bytes.
                let dst = unsafe { slice::from_raw_parts_mut(out_converged, num_cw) };
                for (d, &ok) in dst.iter_mut().zip(res.converged.iter()) {
                    *d = u8::from(ok);
                }
            }
            if !out_h_est_c.is_null() {
                // SAFETY: Caller guarantees `out_h_est_c` has `h_len` floats.
                let dst = unsafe { slice::from_raw_parts_mut(out_h_est_c, h_len) };
                dst.copy_from_slice(&res.h_est_c);
            }
            if !out_cw_llrs.is_null() {
                // SAFETY: Caller guarantees `out_cw_llrs` has `total_bits` floats.
                let dst = unsafe { slice::from_raw_parts_mut(out_cw_llrs, total_bits) };
                dst.copy_from_slice(&res.cw_llrs);
            }
            if !out_stage_ms.is_null() {
                // SAFETY: Caller guarantees `out_stage_ms` has 3 doubles.
                let dst = unsafe { slice::from_raw_parts_mut(out_stage_ms, 3) };
                dst[0] = res.chest_time.as_secs_f64() * 1e3;
                dst[1] = res.mimo_time.as_secs_f64() * 1e3;
                dst[2] = res.ldpc_time.as_secs_f64() * 1e3;
            }
            0
        }
        Err(_) => -3,
    }
}
