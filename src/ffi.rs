//! C ABI (`cdylib`) exports for calling the cross-vendor GPU MIMO engine from
//! Python (`ctypes`/NumPy), NVIDIA Sionna, GNU Radio, MATLAB, C, or C++.
//!
//! All `unsafe` FFI pointer conversions are isolated to this module.

#![allow(unsafe_code)]

use std::ffi::c_char;
use std::slice;

use crate::constellation::Constellation;
use crate::gpu::{GpuMimoEngine, SolverBackend};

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
